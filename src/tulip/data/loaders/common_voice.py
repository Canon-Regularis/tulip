"""Loader for Mozilla Common Voice, Polish (https://commonvoice.mozilla.org/)."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from tulip.core.exceptions import ConfigurationError, DataError
from tulip.core.interfaces import DatasetLoader
from tulip.core.types import DatasetInfo, DialectLabels, Sample
from tulip.data.catalog import get_dataset_info
from tulip.data.download import fetch_file
from tulip.data.loaders._hub_audio import (
    CLIPS_DIR,
    clip_names_mentioned,
    extract_tar_clips,
    prune_unreferenced_clips,
)
from tulip.data.loaders._spread import spread_across_speakers
from tulip.data.loaders._stream import removing_on_failure, replace_manifest
from tulip.data.registry import DATASETS
from tulip.labels.taxonomy import DialectFamily
from tulip.utils.logging import get_logger
from tulip.utils.optional import optional_import

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import ModuleType

_logger = get_logger(__name__)

#: Community mirror hosting the raw CC0 Common Voice release files. The
#: official ``mozilla-foundation`` Hub repo is a script-era dataset with no
#: loadable data files, and Mozilla's portal is email-gated, so this is the
#: only automatable channel; CC0 makes the mirroring licence-clean.
CV_MIRROR_REPO = "fsicoli/common_voice_17_0"

#: Commit of :data:`CV_MIRROR_REPO` every download reads (checked on
#: 2026-12-24). A commit is immutable on the Hub, unlike ``main``, so a mirror
#: that is edited later cannot silently change what a download returns. It
#: exists only in that repo, so another ``repo`` reads its own ``main`` unless
#: a ``revision`` is given.
CV_MIRROR_REVISION = "8262c16bf297c87a9cd88c51997c4758ed7a8ba2"

#: Locale fetched by default.
CV_LOCALE = "pl"

#: Columns every Common Voice release TSV is expected to carry.
_REQUIRED_COLUMNS = ("client_id", "path", "sentence")

#: Optional per-speaker metadata columns preserved in ``Sample.metadata``.
_METADATA_COLUMNS = ("age", "gender", "accents", "accent", "variant", "locale", "segment")


@DATASETS.register("common_voice_pl")
class CommonVoiceLoader(DatasetLoader):
    """Mozilla Common Voice (Polish): crowd-read speech with transcripts.

    Uses the official corpus download layout (no manifest assembly needed)::

        data/raw/common_voice_pl/
            validated.tsv         # or train/dev/test.tsv via the tsv param
            clips/<clip>.mp3

    ``client_id`` becomes ``speaker_id`` directly, which is exactly the
    grouping speaker-disjoint splitting needs. The corpus is read standard
    Polish, so samples default to ``family="standard"``; self-reported
    ``accents``/``variant`` values are preserved in ``Sample.metadata`` and
    can be promoted to dialect labels through ``accent_to_dialect``; the
    mapping is deliberately explicit because Common Voice accent strings are
    free-form and unreviewed.

    Args:
        tsv: Which release TSV to read (default ``"validated.tsv"``).
        accent_to_dialect: Optional mapping from a (case-insensitive,
            exact-match) accent string to a tulip dialect label; matching
            rows get that dialect instead of the standard-Polish default.
    """

    auto_downloadable: ClassVar[bool] = True

    #: ``download(audio=True)`` fetches and materialises the clips (see the
    #: batch orchestrator in :func:`tulip.data.download.download_datasets`).
    supports_audio_fetch: ClassVar[bool] = True

    acquisition: ClassVar[str] = (
        "automatic (text only by default): `tulip data download common_voice_pl` "
        "fetches validated.tsv from a community mirror of the CC0 release; add "
        "`--audio` (with `--limit`) to also fetch the clips from the mirror's audio "
        "shard (needs the `hf` extra; the Polish train shard is about 0.7 GB) "
        "(see docs/datasets.md)"
    )

    def __init__(
        self,
        tsv: str = "validated.tsv",
        *,
        accent_to_dialect: Mapping[str, str] | None = None,
    ) -> None:
        self._tsv = tsv
        self._accent_to_dialect = {
            key.strip().lower(): value for key, value in (accent_to_dialect or {}).items()
        }

    def download(self, root: Path, **options: Any) -> None:
        """Fetch the release TSV (text + accent metadata), optionally with audio.

        Text mode (default) sources the release TSV from a community mirror of
        the CC0 release (:data:`CV_MIRROR_REPO`): Mozilla's own portal is
        email/terms-gated and the official Hub repo is a script-era dataset
        that modern ``datasets`` cannot load, so the mirror is the only
        automatable channel. CC0 makes mirroring licence-clean; the downloaded
        header is validated so a drifted mirror fails loudly here rather than
        quietly at load time.

        Audio mode (``audio=True``, the CLI's ``--audio``) instead fetches one
        split's release TSV and its audio shard from the same mirror, writes the
        clips under ``clips/`` and the matching TSV rows alongside, so the
        standard :meth:`load` picks up both text and audio offline. This is the
        first-party real audio corpus the speech models need. It needs no
        ``datasets`` and no decode backend: see :meth:`_download_audio`.

        Args:
            root: Corpus directory (``data/raw/common_voice_pl``).
            **options: ``limit`` caps the number of rows/clips, picked across
                speakers so a small fetch still has many; ``locale``
                (default ``"pl"``), ``repo`` (mirror id) and ``revision``
                (the mirror commit: :data:`CV_MIRROR_REVISION` for the
                default mirror, ``main`` for any other ``repo``) apply to
                both modes; ``url`` overrides the TSV source and
                ``sha256`` makes the TSV's digest checked (text mode only);
                ``audio`` fetches the clips and ``split`` (default ``"train"``)
                picks the release split they come from (audio mode only).

        Raises:
            ConfigurationError: on unknown options.
            DataError: if the transfer fails, the file is not a Common Voice
                release TSV, or no clip could be extracted.
            MissingDependencyError: in audio mode without the ``hf`` extra.
        """
        limit = options.pop("limit", None)
        locale = options.pop("locale", CV_LOCALE)
        repo = options.pop("repo", CV_MIRROR_REPO)
        revision = options.pop("revision", None)
        if options.pop("audio", False):
            split = options.pop("split", "train")
            if options:
                raise ConfigurationError(
                    f"common_voice_pl audio download got unknown option(s): "
                    f"{', '.join(sorted(options))}"
                )
            self._download_audio(
                root,
                repo=repo,
                revision=revision or _default_revision(repo),
                locale=locale,
                split=split,
                limit=limit,
            )
            return
        url = options.pop("url", None)
        if url is None:  # the revision only matters when the mirror is read
            url = (
                f"https://huggingface.co/datasets/{repo}/resolve/"
                f"{revision or _default_revision(repo)}/transcript/{locale}/{self._tsv}"
            )
        sha256 = options.pop("sha256", None)
        if options:
            raise ConfigurationError(
                f"common_voice_pl download got unknown option(s): {', '.join(sorted(options))}"
            )
        destination = root / self._tsv
        fetch_file(
            url, destination, description=f"Common Voice {locale} {self._tsv}", sha256=sha256
        )
        try:
            self._validate_and_truncate(destination, limit)
        except BaseException:
            destination.unlink(missing_ok=True)  # never leave a bad TSV behind
            raise

    def _download_audio(
        self,
        root: Path,
        *,
        repo: str,
        revision: str,
        locale: str,
        split: str,
        limit: int | None,
    ) -> None:
        """Fetch a split's release TSV and the clips it names from the mirror.

        The mirror is a loading-script dataset, which ``datasets>=4`` refuses to
        run, but its release files are plain: ``transcript/<locale>/<split>.tsv``
        and one or more ``audio/<locale>/<split>/*.tar`` shards. Both are fetched
        with ``huggingface_hub``. A shard downloads whole even with ``limit``
        (the Polish train shard is about 0.7 GB, dev about 0.3 GB).

        The rows whose clip was found go to ``self._tsv`` with every column of
        the release TSV, so :meth:`load` reads the corpus offline, metadata
        included. The TSV is written beside the current one and swapped in once
        complete. On any failure every clip new to this run is removed and an
        earlier TSV is left as it was, so a partial fetch never masquerades as a
        present corpus and a failed re-fetch does not destroy a good one.

        Once the new TSV is in place, clips an earlier fetch wrote that neither
        it nor any other release TSV in ``root`` names any more are removed (see
        :func:`~tulip.data.loaders._hub_audio.prune_unreferenced_clips`). Clips
        unpacked into ``clips/`` by hand are never removed.
        """
        hub = optional_import(
            "huggingface_hub", extra="hf", purpose="fetching Common Voice audio from the Hub"
        )
        transcript = f"transcript/{locale}/{split}.tsv"
        header, rows = _rows_with_a_speaker(_fetch(hub, repo, revision, transcript))
        if not rows:
            raise DataError(f"common_voice_pl: {transcript} in {repo!r} has no rows with a speaker")
        shards = _audio_shards(hub, repo, revision, locale, split)
        rows = _pick_rows(rows, limit, len(shards))

        clips_dir = root / CLIPS_DIR
        clips_dir.mkdir(parents=True, exist_ok=True)
        wanted = {row["path"].strip() for row in rows}
        created: list[Path] = []
        with removing_on_failure(created, source="common_voice_pl"):
            found: set[str] = set()
            for shard in shards:
                if found >= wanted:
                    break
                _logger.info("fetching %s (%d clip(s) still wanted)", shard, len(wanted - found))
                found |= extract_tar_clips(
                    _fetch(hub, repo, revision, shard), wanted - found, clips_dir, created
                )
            kept = [row for row in rows if row["path"].strip() in found]
            if not kept:
                raise DataError(
                    f"common_voice_pl audio download extracted no clips: none of the "
                    f"{len(wanted)} clip(s) {transcript} names were in {shards}"
                )
            if len(kept) < len(rows):
                _logger.warning(
                    "%d clip(s) named in %s were absent from the audio shards",
                    len(rows) - len(kept),
                    transcript,
                )
            count = replace_manifest(
                root / self._tsv,
                kept,
                lambda row, _index: ([row.get(column) or "" for column in header], []),
                header=header,
                limit=None,
                source="common_voice_pl",
                empty_error="common_voice_pl audio download extracted no clips",
                delimiter="\t",
                quoted=False,  # release TSVs are never quoted; load() reads them that way
            )
        tsvs = {root / self._tsv, *root.glob("*.tsv")}
        prune_unreferenced_clips(clips_dir, clip_names_mentioned(sorted(tsvs)))
        _logger.info("common_voice_pl audio download complete: %d clips -> %s", count, clips_dir)

    def _validate_and_truncate(self, destination: Path, limit: int | None) -> None:
        """Fail loudly on non-CV content; apply the optional row cap.

        The cap keeps up to ``limit`` lines with a speaker, picked across
        speakers (see :func:`~tulip.data.loaders._spread.spread_across_speakers`),
        and writes them back byte for byte in their original order.
        """
        try:
            with destination.open("r", encoding="utf-8-sig", newline="") as handle:
                header = handle.readline()
                columns = header.rstrip("\r\n").split("\t")
                missing = [column for column in _REQUIRED_COLUMNS if column not in columns]
                if missing:
                    raise DataError(
                        f"downloaded file is not a Common Voice release TSV "
                        f"(missing column(s): {', '.join(missing)}); the mirror may have "
                        "changed layout; pass url=... to point at a good source"
                    )
                if limit is None:
                    return
                speaker_at = columns.index("client_id")
                lines = [line for line in handle if _field(line, speaker_at)]
        except UnicodeDecodeError as exc:
            raise DataError(
                f"downloaded file is not a UTF-8 Common Voice release TSV: {exc}"
            ) from exc
        picked = spread_across_speakers(lines, limit, lambda line: _field(line, speaker_at))
        destination.write_text("".join([header, *picked]), encoding="utf-8", newline="")

    @property
    def info(self) -> DatasetInfo:
        """Catalog metadata for Common Voice Polish."""
        return get_dataset_info("common_voice_pl")

    def is_available(self, root: Path) -> bool:
        """Whether the configured release TSV exists under ``root``."""
        return (root / self._tsv).is_file()

    def load(self, root: Path) -> Iterator[Sample]:
        """Yield samples from the official Common Voice TSV layout.

        Raises:
            DataError: if the TSV is missing or lacks the standard columns.
        """
        tsv_path = root / self._tsv
        if not tsv_path.is_file():
            raise DataError(
                f"common_voice_pl: {tsv_path} not found; download the Polish corpus "
                "from https://commonvoice.mozilla.org/ and extract it so the release "
                "TSVs and clips/ sit directly under this directory (see docs/datasets.md)"
            )
        with tsv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            # Release TSVs are never quoted, so a sentence that starts with a
            # quote mark must be read as it is, not as a quoted field.
            reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            fieldnames = set(reader.fieldnames or ())
            missing = [column for column in _REQUIRED_COLUMNS if column not in fieldnames]
            if missing:
                raise DataError(
                    f"common_voice_pl: {tsv_path} is missing expected column(s) "
                    f"{', '.join(missing)}; is this an official Common Voice release TSV?"
                )
            for line_number, row in enumerate(reader, start=2):
                sample = self._row_to_sample(row, root, tsv_path, line_number)
                if sample is not None:
                    yield sample

    def _row_to_sample(
        self,
        row: Mapping[str, str | None],
        root: Path,
        tsv_path: Path,
        line_number: int,
    ) -> Sample | None:
        """Convert one TSV row to a Sample (``None`` for unusable rows)."""
        sentence = (row.get("sentence") or "").strip()
        clip = (row.get("path") or "").strip()
        speaker = (row.get("client_id") or "").strip()
        if not sentence and not clip:
            _logger.debug("%s:%d: row has neither sentence nor clip", tsv_path, line_number)
            return None
        if not speaker:
            _logger.debug("%s:%d: skipping row without client_id", tsv_path, line_number)
            return None

        accent = (row.get("accents") or row.get("accent") or "").strip()
        dialect = self._accent_to_dialect.get(accent.lower()) if accent else None
        labels = (
            DialectLabels(dialect=dialect)
            if dialect
            else DialectLabels(family=DialectFamily.STANDARD.value)
        )

        metadata = {
            column: value.strip()
            for column in _METADATA_COLUMNS
            if (value := row.get(column)) and value.strip()
        }
        return Sample(
            id=f"common_voice_pl-{Path(clip).stem}" if clip else f"common_voice_pl-{line_number}",
            text=sentence or None,
            audio_path=(root / "clips" / clip) if clip else None,
            speaker_id=speaker,
            labels=labels,
            source="common_voice_pl",
            metadata=metadata,
        )


def _default_revision(repo: str) -> str:
    """The pinned commit for the default mirror, ``main`` for any other repo.

    The pinned commit belongs to :data:`CV_MIRROR_REPO` alone, so another
    mirror would not resolve it. Reading that mirror's ``main`` keeps it
    usable, with a warning that what it returns can change.
    """
    if repo == CV_MIRROR_REPO:
        return CV_MIRROR_REVISION
    _logger.warning(
        "common_voice_pl: reading %s at main, which can change; pass revision=<commit> to pin it",
        repo,
    )
    return "main"


def _fetch(hub: ModuleType, repo: str, revision: str, filename: str) -> Path:
    """Download one file of the mirror, at ``revision``, into the Hub cache."""
    try:
        return Path(hub.hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
    except Exception as exc:  # hub raises many library-specific types
        raise DataError(
            f"common_voice_pl: could not fetch {filename!r} from {repo!r}: {exc}"
        ) from exc


def _audio_shards(hub: ModuleType, repo: str, revision: str, locale: str, split: str) -> list[str]:
    """The mirror's tar shards for one locale and split, in shard-number order.

    The order is numeric, so ``pl_train_2.tar`` comes before ``pl_train_10.tar``,
    matching the transcript order the shards were cut in.
    """
    prefix = f"audio/{locale}/{split}/"
    try:
        files = hub.list_repo_files(repo, repo_type="dataset", revision=revision)
    except Exception as exc:  # hub raises many library-specific types
        raise DataError(f"common_voice_pl: could not list the files of {repo!r}: {exc}") from exc
    shards = sorted(
        (name for name in files if name.startswith(prefix) and name.endswith(".tar")),
        key=_shard_order,
    )
    if not shards:
        raise DataError(
            f"common_voice_pl: {repo!r} has no audio shards under {prefix!r}; "
            "check the locale and split, or whether the mirror changed layout"
        )
    return shards


def _rows_with_a_speaker(tsv: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a release TSV: its header, and every row with a speaker.

    Release TSVs are not quoted, so a quote inside a sentence is read as text.
    A row needs a ``client_id`` (speaker-disjoint splitting groups on it) and a
    clip ``path``.

    Raises:
        DataError: if the file lacks the standard release columns, or is not
            UTF-8 tab-separated text.
    """
    try:
        with tsv.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = list(reader.fieldnames or ())
            missing = [column for column in _REQUIRED_COLUMNS if column not in header]
            if missing:
                raise DataError(
                    f"common_voice_pl: {tsv.name} is not a Common Voice release TSV "
                    f"(missing column(s): {', '.join(missing)}); the mirror may have changed layout"
                )
            rows = [
                row
                for row in reader
                if (row.get("client_id") or "").strip() and (row.get("path") or "").strip()
            ]
    except (UnicodeDecodeError, csv.Error) as exc:
        raise DataError(
            f"common_voice_pl: {tsv.name} is not a readable release TSV: {exc}; "
            "the mirror may have changed layout"
        ) from exc
    return header, rows


def _client_id(row: dict[str, str]) -> str:
    return row["client_id"].strip()


def _pick_rows(
    rows: list[dict[str, str]], limit: int | None, shard_count: int
) -> list[dict[str, str]]:
    """Pick up to ``limit`` rows across speakers, from as few shards as possible.

    A release lists each speaker's clips together, so the rows are picked one
    speaker at a time (see
    :func:`~tulip.data.loaders._spread.spread_across_speakers`). The mirror
    cuts its shards in transcript order, so roughly the first ``k/n`` of the
    rows sit in the first ``k`` of ``n`` shards. Rows are picked from the
    smallest such leading share that holds enough of them, so a limited fetch
    downloads no more shards than it needs, as it did before rows were spread.
    """
    if limit is None:
        return rows
    for used in range(1, shard_count):
        window = rows[: math.ceil(len(rows) * used / shard_count)]
        if len(window) >= limit:
            return spread_across_speakers(window, limit, _client_id)
    return spread_across_speakers(rows, limit, _client_id)


def _shard_order(name: str) -> tuple[int, str]:
    """Sort key for shard files: the shard number, then the name."""
    match = re.search(r"(\d+)\.tar$", name)
    return (int(match.group(1)) if match else -1, name)


def _field(line: str, index: int) -> str:
    """One stripped field of a raw release-TSV line, or ``""`` if it is short."""
    fields = line.rstrip("\r\n").split("\t")
    return fields[index].strip() if index < len(fields) else ""


__all__ = ["CommonVoiceLoader"]
