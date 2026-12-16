"""Transcribe audio samples into text: the bridge to the transcribed-speech track.

The benchmark names three input modalities: written text, raw audio, and text
transcribed from speech. This module produces the third. It decodes each
sample's audio through the canonical shared loader, runs a Whisper model over
it, and returns a copy of the sample carrying the transcript as ``text``. The
copies keep their ``audio_path`` and their labels, so one corpus can then feed
both the audio track and the transcribed-speech track.

Transcription is expensive and model-dependent, so results go through a
content-addressed cache keyed by the audio bytes, the checkpoint, the pinned
revision (when there is one), and the language, mirroring the LLM baseline's
response cache. A cached corpus re-transcribes for free and offline. Without a
pinned revision the key cannot tell when the checkpoint's weights change
upstream, so pin one for transcripts that must stay reproducible.

The Whisper engine is injectable. Tests pass a fake callable; the default is
built lazily from the ``speech`` extra, so importing this module never
requires torch.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from tulip._serialize import write_sorted_json
from tulip.data._paths import ensure_directory
from tulip.utils.io import write_jsonl
from tulip.utils.logging import get_logger
from tulip.utils.optional import optional_import

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from tulip.core.types import Sample

__all__ = [
    "DEFAULT_CHECKPOINT",
    "REFERENCE_KEY",
    "TranscribeConfig",
    "TranscriptCache",
    "transcribe_samples",
    "write_transcribed_manifest",
]

_logger = get_logger(__name__)

#: Default ASR checkpoint; the same Whisper family the speech classifiers use.
DEFAULT_CHECKPOINT = "openai/whisper-small"

#: ``Sample.metadata`` key holding the human transcript a clip came with, kept
#: so the transcripts can be scored against it (see
#: :mod:`tulip.evaluation.transcription`).
REFERENCE_KEY = "reference_text"

#: Audio is decoded at this rate for the ASR model (Whisper expects 16 kHz).
_ASR_SAMPLE_RATE = 16_000


class TranscribeConfig(BaseModel):
    """Parameters for one transcription run.

    A module-owned schema, not an extension of the frozen ``ExperimentConfig``.

    Attributes:
        checkpoint: Hugging Face ASR checkpoint to load.
        revision: Hub revision (a commit SHA, branch, or tag) to load the
            checkpoint at; ``None`` takes the latest. Pin a commit SHA so a
            rerun transcribes with the same weights.
        language: Language token forced during decoding, so short or noisy
            clips are not misdetected as another language.
        cache_dir: Directory backing the transcript cache; ``None`` caches only
            in memory for the lifetime of the run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint: str = DEFAULT_CHECKPOINT
    revision: str | None = None
    language: str = "pl"
    cache_dir: Path | None = None


class TranscriptCache:
    """A content-addressed store of transcripts, keyed by audio and model.

    With a directory, entries persist as one small JSON file per key, so a
    second run over the same corpus is offline and free. Without one, entries
    live in memory only.
    """

    def __init__(self, directory: Path | str | None = None) -> None:
        self.directory = Path(directory) if directory is not None else None
        if self.directory is not None:
            self.directory = ensure_directory(self.directory, purpose="transcript cache")
        self._memory: dict[str, str] = {}

    @staticmethod
    def key(
        audio_bytes: bytes, *, checkpoint: str, language: str, revision: str | None = None
    ) -> str:
        """Content-address one clip under one model, revision, and language.

        Without a revision the key is what earlier releases wrote, so an
        existing cache stays valid; a pinned revision gets entries of its own.
        """
        digest = hashlib.sha256()
        digest.update(audio_bytes)
        digest.update(checkpoint.encode("utf-8"))
        digest.update(language.encode("utf-8"))
        if revision is not None:
            digest.update(b"\x00revision=" + revision.encode("utf-8"))
        return digest.hexdigest()

    def get(self, key: str) -> str | None:
        """Return the cached transcript for ``key``, or ``None``."""
        if key in self._memory:
            return self._memory[key]
        if self.directory is None:
            return None
        path = self.directory / f"{key}.json"
        if not path.is_file():
            return None
        import json

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _logger.debug("unreadable transcript cache entry %s; ignoring", path)
            return None
        text = payload.get("text") if isinstance(payload, dict) else None
        if isinstance(text, str):
            self._memory[key] = text
            return text
        return None

    def put(self, key: str, text: str) -> None:
        """Store a transcript under ``key``."""
        self._memory[key] = text
        if self.directory is not None:
            write_sorted_json(self.directory / f"{key}.json", {"text": text})


def transcribe_samples(
    samples: Iterable[Sample],
    config: TranscribeConfig | None = None,
    *,
    asr: Callable[[Path], str] | None = None,
) -> list[Sample]:
    """Return text-carrying copies of every sample that has audio.

    Each copy keeps its ``audio_path`` and labels, gains the transcript as
    ``text``, and records the checkpoint and language in ``metadata`` so a
    transcribed corpus stays auditable. The human transcript the sample came
    with is kept as ``metadata["reference_text"]``, so the transcripts can be
    scored against it. Samples without audio are skipped.

    Args:
        samples: The corpus to transcribe.
        config: Transcription parameters; defaults to :class:`TranscribeConfig`.
        asr: An ``audio path -> text`` callable to use instead of the default
            Whisper engine, which decodes through the canonical shared loader.

    Returns:
        The transcribed copies, in input order.

    Raises:
        MissingDependencyError: if the default engine is needed and the
            ``speech`` extra is not installed.
        DataError: if an audio file cannot be read.
    """
    config = config or TranscribeConfig()
    cache = TranscriptCache(config.cache_dir)
    engine = asr

    transcribed: list[Sample] = []
    skipped = 0
    for sample in samples:
        if sample.audio_path is None:
            skipped += 1
            continue
        audio_bytes = _read_audio_bytes(sample.audio_path)
        key = TranscriptCache.key(
            audio_bytes,
            checkpoint=config.checkpoint,
            language=config.language,
            revision=config.revision,
        )
        text = cache.get(key)
        if text is None:
            if engine is None:
                engine = _build_whisper_asr(config)
            text = engine(Path(sample.audio_path))
            cache.put(key, text)
        metadata = {
            **sample.metadata,
            "transcribed_by": config.checkpoint,
            "transcription_language": config.language,
        }
        if config.revision is not None:
            metadata["transcription_revision"] = config.revision
        reference = _reference_of(sample)
        if reference is not None:
            metadata[REFERENCE_KEY] = reference
        transcribed.append(sample.model_copy(update={"text": text, "metadata": metadata}))
    if skipped:
        _logger.info("transcribe: %d sample(s) without audio were skipped", skipped)
    return transcribed


def write_transcribed_manifest(samples: Sequence[Sample], root: Path | str) -> Path:
    """Persist transcribed samples as ``root/manifest.jsonl``.

    The manifest is written in the flat, one-object-per-line shape that
    :func:`tulip.data.manifest.read_manifest` consumes, so the transcribed
    corpus loads through the generic ``manifest`` loader and the text pipeline
    can train on it directly.

    The manifest reader resolves a relative ``audio_path`` against the
    manifest's own folder, so each one is written relative to ``root`` where
    that names the same file, for example ``../bigos/clips/x.wav``. The written
    corpus then loads from any working directory, and moves together with the
    corpus it points into. Otherwise, as for a clip on another Windows drive,
    the absolute path is written. A relative path on a sample is read against
    the current directory, as the reader that produced it was.

    Returns:
        The path to the written ``manifest.jsonl``.
    """
    folder = ensure_directory(Path(root), purpose="transcribed manifest").absolute()
    path = folder / "manifest.jsonl"
    written = write_jsonl(path, (_to_manifest_record(sample, folder) for sample in samples))
    _logger.info("wrote %d transcribed samples to %s", written, path)
    return path


def _relative_audio_path(audio_path: Path | str, folder: Path) -> str:
    """``audio_path`` as the manifest in ``folder`` must name it.

    The clip keeps its own name even when it is a symlink, as clips under
    DVC or git-annex are, since the name is what a split fingerprint reads.
    Only its folder is resolved.

    A ``..`` step means different things on different systems: Windows drops
    it from the text before following a junction, while POSIX climbs out of the
    real folder. So a relative path is tried from the folder as named and from
    the folder it really is, and one is written only if, joined to ``folder``
    as the reader will join it, it opens this very clip. Otherwise the absolute
    path is written, which the reader accepts as it is.
    """
    given = Path(audio_path).absolute()
    clip = given.parent.resolve() / given.name
    for start in (folder, folder.resolve()):
        try:
            relative = os.path.relpath(clip, start)
        except ValueError:
            continue  # on another Windows drive: there is no relative path
        if _same_file(folder / relative, clip):
            return Path(relative).as_posix()
    return clip.as_posix()


def _same_file(first: Path, second: Path) -> bool:
    """Whether both paths open the same file; ``False`` if either cannot."""
    try:
        return first.samefile(second)
    except OSError:
        return False


def _to_manifest_record(sample: Sample, folder: Path) -> dict[str, object]:
    """Flatten one transcribed :class:`Sample` into a read_manifest record.

    Args:
        sample: The transcribed sample.
        folder: The folder the manifest is written to, as the caller named it.
    """
    record: dict[str, object] = {
        "id": sample.id,
        "text": sample.text,
        "speaker_id": sample.speaker_id,
    }
    if sample.audio_path is not None:
        record["audio_path"] = _relative_audio_path(sample.audio_path, folder)
    for field in ("family", "dialect", "region", "village", "voivodeship"):
        value = getattr(sample.labels, field)
        if value is not None:
            record[field] = value
    for key in (
        "transcribed_by",
        "transcription_revision",
        "transcription_language",
        REFERENCE_KEY,
    ):
        if key in sample.metadata:
            record[key] = sample.metadata[key]
    return record


def _reference_of(sample: Sample) -> str | None:
    """The human transcript a clip came with, if it has one.

    A reference kept from an earlier transcription wins. Otherwise the
    sample's own text is the reference, unless that text is itself an ASR
    transcript: re-transcribing a transcribed corpus must keep the human text,
    not score one model against another.
    """
    kept = sample.metadata.get(REFERENCE_KEY)
    if isinstance(kept, str) and kept.strip():
        return kept
    if "transcribed_by" in sample.metadata:
        return None
    if sample.text is not None and sample.text.strip():
        return sample.text
    return None


def _read_audio_bytes(path: Path | str) -> bytes:
    """The raw clip bytes, for content addressing."""
    from tulip.core.exceptions import DataError

    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise DataError(f"cannot read audio file {path}: {exc}") from exc


def _build_whisper_asr(config: TranscribeConfig) -> Callable[[Path], str]:
    """Build the default Whisper engine lazily (``speech`` extra).

    Audio decodes through the canonical shared loader, generation is greedy,
    and the language is forced, so a run is deterministic for a checkpoint.
    """
    transformers = optional_import("transformers", extra="speech", purpose="Whisper transcription")
    from tulip.features.audio.loading import load_audio

    pipe = transformers.pipeline(
        "automatic-speech-recognition",
        model=config.checkpoint,
        revision=config.revision,
        generate_kwargs={
            "language": config.language,
            "task": "transcribe",
            "num_beams": 1,
            "do_sample": False,
        },
    )

    def asr(path: Path) -> str:
        signal = load_audio(path, sample_rate=_ASR_SAMPLE_RATE)
        result = pipe({"array": signal, "sampling_rate": _ASR_SAMPLE_RATE})
        return str(result["text"]).strip()

    return asr
