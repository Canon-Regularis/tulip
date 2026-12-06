"""Loader for BIGOS (https://huggingface.co/datasets/amu-cai/pl-asr-bigos-v2)."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from tulip.core.exceptions import ConfigurationError, DataError
from tulip.core.types import DialectLabels, Sample
from tulip.data.loaders._base import DEFAULT_MANIFEST_NAMES, ManifestBackedLoader
from tulip.data.loaders._hub_audio import (
    CLIPS_DIR,
    clip_names_in_fields,
    clip_names_mentioned,
    extract_tar_clips,
    prune_unreferenced_clips,
)
from tulip.data.loaders._spread import spread_across_speakers
from tulip.data.loaders._stream import removing_on_failure, replace_manifest
from tulip.data.manifest import surrogate_speaker_id
from tulip.data.registry import DATASETS
from tulip.utils.logging import get_logger
from tulip.utils.optional import optional_import

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from types import ModuleType

_logger = get_logger(__name__)

#: Field names probed for a speaker identifier in Hub records.
_SPEAKER_FIELDS = ("speaker_id", "speakerid", "speaker", "client_id")

#: Field names probed for the transcription text in Hub records.
_TEXT_FIELDS = ("ref_orig", "ref", "transcription", "sentence", "text")

#: The maintained BIGOS release. The original ``michaljunczyk/pl-asr-bigos`` is
#: frozen at 1,900 recordings and ships a ``test`` split only, so its records
#: cannot be reached through this loader's ``train`` default at all.
DEFAULT_HF_DATASET = "amu-cai/pl-asr-bigos-v2"

#: Per-subset audio lives in release tarballs beside the transcript TSVs, and
#: clips are matched to transcript rows on this field.
_AUDIO_NAME_FIELD = "audiopath_bigos"

#: Private record key holding a row's position in its subset's transcript.
_ROW_KEY = "_tulip_row"


def _read_transcript(path: Path) -> Iterator[dict[str, str]]:
    """Yield the rows of one BIGOS transcript TSV as dicts.

    The release TSVs are tab separated and unquoted, so a quote mark in a
    transcript is read as text.

    Raises:
        DataError: if the file is not UTF-8 tab-separated text.
    """
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise DataError(f"bigos: {path.name} is not a readable transcript TSV: {exc}") from exc


def _clips_outside(manifest_path: Path, subsets: frozenset[str]) -> set[str] | None:
    """The clips the current manifest names for subsets this fetch leaves alone.

    A ``--subset`` fetch keeps the other subsets' rows, but only when the old
    manifest has exactly this fetch's columns; otherwise it drops them with a
    warning. Their audio must survive either way, so these names are read
    before the manifest is replaced. A manifest without a ``subset`` column
    protects every clip it names.

    Returns:
        The case-folded names, or ``None`` when the manifest cannot be read, in
        which case nothing should be removed.
    """
    if not manifest_path.is_file():
        return set()
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            has_subset = "subset" in (reader.fieldnames or ())
            fields = [
                str(value)
                for row in reader
                if not has_subset or row.get("subset") not in subsets
                for value in row.values()
                if value
            ]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        _logger.warning(
            "keeping every clip: could not read %s to see which are in use: %s",
            manifest_path,
            exc,
        )
        return None
    return clip_names_in_fields(fields)


def _first_field(record: dict[str, Any], fields: Sequence[str]) -> str:
    """The first of ``fields`` the record fills, stripped (``""`` if none)."""
    return next((str(record[field]).strip() for field in fields if record.get(field)), "")


def _speaker_of(record: dict[str, Any]) -> str:
    """The record's own speaker id, or ``""`` when the release has none."""
    return _first_field(record, _SPEAKER_FIELDS)


def _has_text(record: dict[str, Any]) -> bool:
    """Whether the record carries a transcription (test splits withhold them)."""
    return bool(_first_field(record, _TEXT_FIELDS))


def _has_text_and_clip(record: dict[str, Any]) -> bool:
    """Whether the record has a transcription and names its clip."""
    return _has_text(record) and bool(str(record.get(_AUDIO_NAME_FIELD) or "").strip())


def _as_subsets(value: str | Iterable[str] | None) -> frozenset[str] | None:
    """Normalise a subsets argument, treating a lone string as one subset.

    Without this, ``subsets="pwr-viu-unk"`` would become a set of characters
    and silently match nothing.

    Raises:
        ConfigurationError: if subsets are given but every name is blank. A
            blank ``--subset`` must not quietly become an unscoped fetch, which
            would replace the whole manifest.
    """
    if value is None:
        return None
    names = [value] if isinstance(value, str) else list(value)
    cleaned = frozenset(name.strip() for name in names if name.strip())
    if names and not cleaned:
        raise ConfigurationError("bigos: every subset name given is blank")
    return cleaned or None


@DATASETS.register("bigos")
class BigosLoader(ManifestBackedLoader):
    """BIGOS: aggregated Polish ASR benchmark (audio + transcriptions).

    Two acquisition modes:

    * **Local manifest** (default): assemble ``data/raw/bigos/manifest.csv``
      like any other corpus (see ``docs/datasets.md``).
    * **Hugging Face Hub** (``from_hub=True``): read the transcriptions
      straight from the Hub with ``huggingface_hub`` (extra ``hf``). Hub mode yields
      *text-only* samples; to also materialise the audio use
      ``tulip data download bigos --audio`` (see :meth:`download`), which
      writes the clips locally and records their paths so the speech models
      have a first-party real corpus.

    BIGOS carries no dialect labels (tier 4). It gathers read and spontaneous
    standard Polish from ASR corpora, so its samples default to
    ``family="standard"``, like NKJP and Spokes: at the family level they are
    negatives, and at the dialect level they drop out. A manifest that adds its
    own labels overrides the default.

    Args:
        manifest: Manifest name for local mode (default probe order).
        from_hub: Load transcriptions from the Hugging Face Hub instead of a
            local manifest.
        hf_dataset: Hub dataset id for hub mode (default
            :data:`DEFAULT_HF_DATASET`).
        hf_config: A source-corpus subset name, as the loading script's
            configurations call them (``"all"`` means every subset). Kept for
            configs written against the loading script; ``subsets`` is the
            general form and wins when both are given.
        revision: Hub branch, tag or commit to read (default: the main branch).
        split: Release split to read: ``"train"`` (default), ``"validation"``
            or ``"test"`` (the test split withholds its transcriptions).
        subsets: Restrict to these source corpora (e.g. ``("pwr-viu-unk",)``).
            The records stream in subset order, so this is what makes a
            partial audio fetch representative rather than just the first
            subset, and it bounds how many tarballs an audio fetch pulls.
        limit: Optional cap on the number of hub samples (useful for smoke
            experiments; ``None`` streams everything). Subsets are filled in
            name order, and within each the samples are picked across its
            speakers, so a small cap still spans many.
    """

    dataset_name: ClassVar[str] = "bigos"

    label_defaults: ClassVar[dict[str, str]] = {"family": "standard"}

    auto_downloadable: ClassVar[bool] = True

    #: ``download(audio=True)`` streams and materialises the clips (see the
    #: batch orchestrator in :func:`tulip.data.download.download_datasets`).
    supports_audio_fetch: ClassVar[bool] = True

    #: ``download(subsets=...)`` scopes a fetch to some source corpora (the
    #: CLI's ``--subset``), keeping the manifest rows of the others.
    supports_subset_filter: ClassVar[bool] = True

    acquisition: ClassVar[str] = (
        "automatic with a Hugging Face login (the dataset is gated): accept the "
        f"conditions at https://huggingface.co/datasets/{DEFAULT_HF_DATASET}, "
        "authenticate (`hf auth login` or HF_TOKEN), then `tulip data download "
        "bigos` streams the transcriptions into data/raw/bigos/manifest.csv "
        "(text-only; add --audio for the clips and --subset to fetch a few source "
        "corpora at a time; requires the `hf` extra)"
    )

    def __init__(
        self,
        manifest: str | None = None,
        *,
        from_hub: bool = False,
        hf_dataset: str = DEFAULT_HF_DATASET,
        hf_config: str | None = None,
        revision: str | None = None,
        split: str = "train",
        subsets: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> None:
        super().__init__(manifest)
        self._from_hub = from_hub
        self._hf_dataset = hf_dataset
        self._hf_config = hf_config
        self._revision = revision
        self._split = split
        self._subsets = _as_subsets(subsets)
        if self._subsets is None and hf_config not in (None, "all"):
            self._subsets = _as_subsets(hf_config)
        self._limit = limit

    def is_available(self, root: Path) -> bool:
        """Hub mode is always 'available'; local mode needs a manifest."""
        if self._from_hub:
            return True
        return super().is_available(root)

    def load(self, root: Path) -> Iterator[Sample]:
        """Yield samples from the local manifest or the Hugging Face Hub."""
        if not self._from_hub:
            yield from super().load(root)
            return
        yield from self._load_from_hub(limit=self._limit)

    def download(self, root: Path, **options: Any) -> None:
        """Materialise the Hub transcriptions as a local ``manifest.csv``.

        After this, the default (manifest) mode works fully offline. By default
        audio is not fetched (BIGOS audio is tens of GB); pass ``audio=True``
        (the CLI's ``--audio``) to also write each sample's clip under
        ``clips/`` and record its relative path in the manifest, which is what
        gives the speech models a first-party real corpus. Combine with
        ``limit`` to fetch a tractable slice.

        A fetch scoped to some subsets keeps the manifest rows of every other
        subset, so a corpus can be assembled a few subsets at a time. A fetch
        that fails or yields nothing leaves the existing manifest as it was.

        Args:
            root: Corpus directory (``data/raw/bigos``).
            **options: ``limit`` overrides the constructor's sample cap (picked
                across speakers, see :meth:`_records`);
                ``subsets`` overrides the constructor's source corpora for this
                fetch (the CLI's ``--subset``); ``audio`` also fetches the clips
                (verbatim from the release tarballs, so no audio extra is
                needed).

        Raises:
            ConfigurationError: on unknown options.
            DataError: if the Hub yields no samples, or a tarball cannot be
                fetched in audio mode.
            MissingDependencyError: without the ``hf`` extra installed.
        """
        limit = options.pop("limit", self._limit)
        audio = bool(options.pop("audio", False))
        requested = _as_subsets(options.pop("subsets", None))
        if options:
            raise ConfigurationError(
                f"bigos download got unknown option(s): {', '.join(sorted(options))}"
            )
        subsets = requested if requested is not None else self._subsets
        root.mkdir(parents=True, exist_ok=True)
        if audio:
            self._download_with_audio(root, limit=limit, subsets=subsets)
            return

        def build_row(record: dict[str, Any], index: int) -> tuple[list[Any], list[Path]] | None:
            sample = self._record_to_sample(record, index)
            if sample is None:
                return None
            row: list[Any] = [
                sample.id,
                sample.text,
                sample.speaker_id,
                str(sample.metadata.get("dataset", "")),
            ]
            return row, []

        manifest_path = root / "manifest.csv"
        count = self._write_manifest(
            manifest_path,
            self._records(subsets, limit, usable=_has_text),
            build_row,
            header=["id", "text", "speaker_id", "subset"],
            limit=None,  # _records has already applied it, across speakers
            subsets=subsets,
            empty_error=(
                "bigos download produced no samples; check the Hub dataset "
                f"({self._hf_dataset!r}, config={self._hf_config!r}, split={self._split!r})"
            ),
        )
        _logger.info("bigos download complete: %d samples -> %s", count, manifest_path)

    def _write_manifest(
        self,
        manifest_path: Path,
        records: Iterable[Any],
        build_row: Callable[[Any, int], tuple[Sequence[Any], Sequence[Path]] | None],
        *,
        header: list[str],
        limit: int | None,
        subsets: frozenset[str] | None,
        empty_error: str,
    ) -> int:
        """Write the manifest beside the current one, then swap it in.

        The current manifest is only replaced once the new one is complete,
        with the rows :meth:`_rows_to_retain` keeps already appended. So a fetch
        that fails or yields nothing leaves it exactly as it was, including the
        rows of subsets an earlier fetch assembled.

        Returns:
            The number of rows this fetch wrote, not counting retained rows.
        """
        retained = self._rows_to_retain(manifest_path, header, subsets)
        count = replace_manifest(
            manifest_path,
            records,
            build_row,
            header=header,
            limit=limit,
            source="bigos",
            empty_error=empty_error,
            trailing_rows=retained,
            progress_every=5000,
        )
        if retained:
            _logger.info("kept %d existing row(s) from subsets outside this fetch", len(retained))
        return count

    def _rows_to_retain(
        self, manifest_path: Path, header: list[str], subsets: frozenset[str] | None
    ) -> list[list[str]]:
        """Existing manifest rows this fetch must not delete.

        Audio ships as one tarball per source corpus, so a corpus is naturally
        assembled a few subsets at a time. Rewriting the whole manifest on every
        fetch would make each run silently discard the last one's work. A
        subset-scoped fetch therefore keeps the rows belonging to subsets it was
        not asked for; an unscoped fetch still replaces everything, which is what
        ``--force`` and a full re-fetch should do.

        Rows are kept only when the existing file has exactly this fetch's
        columns, so a text-only manifest and an audio one never merge into a
        ragged file. That case is logged as a warning, since the earlier rows
        are then dropped. Lines with the wrong number of fields are skipped.

        Raises:
            DataError: if the existing manifest cannot be read as CSV text.
        """
        if not subsets or not manifest_path.is_file():
            return []
        try:
            with manifest_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                existing = next(reader, None)
                if existing != header:
                    _logger.warning(
                        "replacing %s rather than merging, so its rows from other subsets "
                        "are dropped: its columns %s differ from this fetch's %s (a text-only "
                        "manifest and an audio one are never merged)",
                        manifest_path.name,
                        existing,
                        header,
                    )
                    return []
                subset_at = header.index("subset")
                return [
                    row
                    for row in reader
                    if len(row) == len(header) and row[subset_at] not in subsets
                ]
        except (UnicodeDecodeError, csv.Error) as exc:
            raise DataError(
                f"bigos: cannot read the existing {manifest_path} to keep its other "
                f"subsets: {exc}; "
                "fix or remove it, or fetch without --subset to replace it"
            ) from exc

    def _download_with_audio(
        self, root: Path, *, limit: int | None, subsets: frozenset[str] | None
    ) -> None:
        """Write the manifest and materialise its clips from the release tarballs.

        The transcript TSVs carry no audio. Each subset's clips are in a
        ``.tar.gz`` beside its transcripts, so the clips come from those,
        matched to transcript rows on :data:`_AUDIO_NAME_FIELD`.

        Records are collected first so each tarball is opened once and scanned
        once, and only the wanted members are extracted: the full release is
        about 28 GB, and a limited fetch should not pay for it.

        Once the new manifest is in place, clips an earlier fetch wrote that it
        no longer names are removed (see
        :func:`~tulip.data.loaders._hub_audio.prune_unreferenced_clips`). The
        rows a ``--subset`` fetch keeps still name their clips, so those stay.
        """
        hub = optional_import(
            "huggingface_hub", extra="hf", purpose="fetching BIGOS audio from the Hub"
        )

        wanted: dict[str, dict[str, Sample]] = defaultdict(dict)
        ordered: list[tuple[Sample, str, str]] = []
        records = self._records(subsets, limit, usable=_has_text_and_clip)
        for index, record in enumerate(records):
            sample = self._record_to_sample(record, index)
            if sample is None:
                continue
            clip_name = str(record.get(_AUDIO_NAME_FIELD) or "").strip()
            subset = str(record.get("dataset") or "")
            wanted[subset][clip_name] = sample
            ordered.append((sample, subset, clip_name))

        if not ordered:
            detail = (
                "no record has both a transcription and a clip name; BIGOS "
                "withholds references on its benchmark test splits, so use "
                "split='train' (or 'validation') for supervised material"
            )
            raise DataError(
                f"bigos audio download produced no samples ({self._hf_dataset!r}, "
                f"split={self._split!r}, subsets={sorted(subsets) if subsets else None}): "
                f"{detail}"
            )

        clips_dir = root / CLIPS_DIR
        clips_dir.mkdir(parents=True, exist_ok=True)

        def build_row(
            item: tuple[Sample, str, str], _index: int
        ) -> tuple[list[Any], list[Path]] | None:
            sample, subset, clip_name = item
            row: list[Any] = [
                sample.id,
                sample.text,
                sample.speaker_id,
                subset,
                f"{CLIPS_DIR}/{clip_name}",
            ]
            # Clip cleanup is owned by the block below, which knows which clips
            # are new to this run.
            return row, []

        # On any failure, from the first tarball to the manifest swap, only the
        # clips new to this run are removed: the earlier manifest stays in place,
        # so the clips it names must stay too. Once the new manifest is in, the
        # clips it no longer names (rows of a replaced subset, or of an
        # unscoped re-fetch) are pruned below.
        created: list[Path] = []
        manifest_path = root / "manifest.csv"
        protected = _clips_outside(manifest_path, subsets) if subsets else set()
        with removing_on_failure(created, source="bigos"):
            extracted = self._extract_clips(hub, wanted, clips_dir, created)
            missing = [name for _, _, name in ordered if name not in extracted]
            if missing:
                _logger.warning(
                    "%d clip(s) named in the transcripts were absent from the tarballs (e.g. %s)",
                    len(missing),
                    missing[0],
                )
            rows = [item for item in ordered if item[2] in extracted]
            if not rows:
                raise DataError(
                    f"bigos audio download extracted no clips: none of the {len(ordered)} "
                    f"clip(s) the transcripts name were in the tarballs (e.g. {missing[0]!r})"
                )
            count = self._write_manifest(
                manifest_path,
                rows,
                build_row,
                header=["id", "text", "speaker_id", "subset", "audio_path"],
                limit=None,
                subsets=subsets,
                empty_error="bigos audio download extracted no clips",
            )
        referenced = clip_names_mentioned(self._manifest_files(root))
        if referenced is not None and protected is not None:
            prune_unreferenced_clips(clips_dir, referenced | protected)
        _logger.info("bigos audio download complete: %d clip(s) -> %s", count, clips_dir)

    def _manifest_files(self, root: Path) -> list[Path]:
        """Every file in ``root`` that :meth:`load` could read as the manifest."""
        names = {*DEFAULT_MANIFEST_NAMES, *(name for name in [self._manifest] if name)}
        found = {root / name for name in names}
        found.update(
            path for pattern in ("*.csv", "*.tsv", "*.jsonl") for path in root.glob(pattern)
        )
        return sorted(found)

    def _extract_clips(
        self,
        hub: ModuleType,
        wanted: dict[str, dict[str, Sample]],
        clips_dir: Path,
        created: list[Path],
    ) -> set[str]:
        """Fetch each subset's tarball and extract the wanted clips from it.

        See :func:`~tulip.data.loaders._hub_audio.extract_tar_clips` for how
        ``created`` is filled.

        Returns:
            The names of the clips extracted.
        """
        extracted: set[str] = set()
        for subset, names in wanted.items():
            archive = f"data/{subset}/{self._split}.tar.gz"
            _logger.info("fetching %s (%d clip(s) wanted)", archive, len(names))
            local = self._hub_file(hub, archive)
            extracted |= extract_tar_clips(local, names.keys() - extracted, clips_dir, created)
            _logger.info("%s: %d clip(s) extracted so far", subset, len(extracted))
        return extracted

    def _load_from_hub(self, limit: int | None = None) -> Iterator[Sample]:
        """Stream text-only samples from the Hub."""
        records = self._records(self._subsets, limit, usable=_has_text)
        for index, record in enumerate(records):
            sample = self._record_to_sample(record, index)
            if sample is not None:
                yield sample

    def _records(
        self,
        subsets: frozenset[str] | None,
        limit: int | None,
        *,
        usable: Callable[[dict[str, Any]], bool],
    ) -> Iterator[dict[str, Any]]:
        """Yield up to ``limit`` usable records, spread across speakers.

        A release lists each speaker's recordings together, so the first rows
        of a subset come from one speaker. Subsets are filled in name order, and
        within each one the records are picked across its speakers (see
        :func:`~tulip.data.loaders._spread.spread_across_speakers`). Once the
        limit is reached no later subset is read, so a limited audio fetch needs
        no more tarballs than before. Without a limit every usable record is
        yielded, in release order. One subset's transcript is held in memory at a
        time (the largest is about 8 MB).

        Raises:
            DataError: if the repository cannot be read, a requested subset does
                not exist, or a transcript is not readable TSV text.
            MissingDependencyError: without the ``hf`` extra installed.
        """
        hub = optional_import(
            "huggingface_hub", extra="hf", purpose="loading BIGOS from the Hugging Face Hub"
        )
        remaining = limit
        for subset in self._hub_subsets(hub, subsets):
            # Checked before the next subset's transcript is fetched at all.
            if remaining is not None and remaining <= 0:
                break
            records = [r for r in self._subset_records(hub, subset) if usable(r)]
            if remaining is None:
                yield from records
                continue
            picked = spread_across_speakers(records, remaining, _speaker_of)
            yield from picked
            remaining -= len(picked)

    def _subset_records(self, hub: ModuleType, subset: str) -> Iterator[dict[str, Any]]:
        """Yield one subset's transcript records, each tagged with the subset.

        BIGOS is published as a loading script, which ``datasets>=4`` refuses to
        run, and the Hub makes no parquet conversion of a gated script dataset.
        But each source corpus ships its transcripts as a plain
        ``data/<subset>/<split>.tsv`` beside its audio tarball, which is all the
        loading script reads too. It is fetched with ``huggingface_hub``. Each
        record's ``dataset`` is set to the subset folder it came from, since
        that is what names its tarball.

        Raises:
            DataError: if the transcript cannot be fetched or is not readable
                TSV text.
        """
        transcript = f"data/{subset}/{self._split}.tsv"
        _logger.info("reading %s from %s", transcript, self._hf_dataset)
        for row, record in enumerate(_read_transcript(self._hub_file(hub, transcript))):
            record["dataset"] = subset
            record[_ROW_KEY] = str(row)
            yield record

    def _hub_subsets(self, hub: ModuleType, subsets: frozenset[str] | None) -> list[str]:
        """The subsets to read: those requested, checked against the repository."""
        try:
            files = hub.list_repo_files(
                self._hf_dataset, repo_type="dataset", revision=self._revision
            )
        except Exception as exc:  # hub raises many library-specific types
            raise self._hub_error(f"could not list the files of {self._hf_dataset!r}", exc) from exc
        suffix = f"/{self._split}.tsv"
        available = sorted(
            {
                name.split("/")[1]
                for name in files
                if name.startswith("data/") and name.endswith(suffix) and name.count("/") == 2
            }
        )
        if not available:
            raise DataError(
                f"bigos: {self._hf_dataset!r} has no data/<subset>/{self._split}.tsv "
                "transcripts; check the split, or whether the repository changed layout"
            )
        if not subsets:
            return available
        unknown = sorted(subsets - set(available))
        if unknown:
            raise DataError(
                f"bigos: no such subset(s) for split {self._split!r}: {', '.join(unknown)}. "
                f"Available: {', '.join(available)}"
            )
        return sorted(subsets)

    def _hub_file(self, hub: ModuleType, filename: str) -> Path:
        """Download one repository file into the Hub cache and return its path."""
        try:
            local = hub.hf_hub_download(
                self._hf_dataset, filename, repo_type="dataset", revision=self._revision
            )
        except Exception as exc:  # hub raises many library-specific types
            raise self._hub_error(f"could not fetch {filename!r}", exc) from exc
        return Path(local)

    def _hub_error(self, what: str, exc: Exception) -> DataError:
        """A DataError for a failed Hub call, with the login steps when gated."""
        message = f"bigos: {what}: {exc}"
        lowered = str(exc).lower()
        if any(
            marker in lowered for marker in ("gated", "restricted", "authenticat", "401", "403")
        ):
            message += (
                "; this dataset is gated on the Hugging Face Hub: "
                f"(1) sign in at https://huggingface.co/datasets/{self._hf_dataset} "
                "and accept the access conditions, (2) authenticate locally with "
                "`hf auth login` or by setting the HF_TOKEN environment variable, "
                "then (3) re-run `tulip data download bigos`"
            )
        return DataError(message)

    def _record_to_sample(self, record: dict[str, Any], index: int) -> Sample | None:
        """Convert one Hub record to a text-only Sample."""
        text = _first_field(record, _TEXT_FIELDS)
        if not text:
            return None
        speaker = _speaker_of(record)
        subset = str(record.get("dataset") or self._hf_config or "bigos")
        if not speaker:
            # Group by source subset: over-grouping is the safe direction for
            # speaker-disjoint splitting (see tulip.data.manifest).
            speaker = surrogate_speaker_id("bigos", subset)
        # The fallback is the row's place in its own subset's transcript, so it
        # stays the same whatever the limit or the other rows' filtering.
        audio_name = str(record.get("audioname") or record.get("id") or record.get(_ROW_KEY, index))
        metadata = {
            key: value
            for key, value in record.items()
            if key not in {"audio", _ROW_KEY, *_TEXT_FIELDS}
            and isinstance(value, (str, int, float))
        }
        return Sample(
            id=f"bigos-{subset}-{audio_name}",
            text=text,
            speaker_id=speaker,
            labels=DialectLabels(**self.label_defaults),
            source="bigos",
            metadata=metadata,
        )


__all__ = ["BigosLoader"]
