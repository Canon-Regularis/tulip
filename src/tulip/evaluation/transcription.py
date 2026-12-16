"""Word and character error rates for transcribed speech.

The transcribed-speech track trains on what an ASR model heard, not on what was
said. A standard-Polish model tends to normalise dialect words away, so results
on that track mean little until it is known how faithful the transcripts are.
This module measures that against the human reference each clip came with.

Both rates are edit distances over a reference length: WER over words, CER over
characters. Corpus totals sum the edits and the reference lengths across
samples, rather than averaging per-sample rates, so a long utterance weighs in
proportion to its length. Before scoring, both texts go through the same
normalisation and lose case and punctuation, which an ASR model and a
transcriber write differently and which are not word errors. Polish diacritics
are kept, since they are what tells many words apart.

What the normalisation does not do: numbers, abbreviations, and dates written
one way in the reference and another in the transcript (``tysiąc dziewięćset``
against ``1900``) still count as errors, so a corpus whose references spell out
numbers shows a higher WER than the mishearing alone would give.
"""

from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from tulip._serialize import save_report
from tulip.data.cleaning import TextCleaner
from tulip.data.transcribe import REFERENCE_KEY

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from tulip.core.types import Sample

__all__ = [
    "SampleErrors",
    "TranscriptionReport",
    "edit_distance",
    "normalise_for_scoring",
    "transcription_report",
]

#: Decimal places kept in a saved report, so re-runs are byte-identical.
_REPORT_DIGITS = 6

# Artifact removal stays off: its rules delete some parenthesised text, and a
# reference may hold words in parentheses that the speaker read aloud, which the
# transcript then has without them. Both sides must be treated alike.
_CLEANER = TextCleaner(lowercase=True, remove_artifacts=False)


def edit_distance(reference: Sequence[object], hypothesis: Sequence[object]) -> int:
    """Levenshtein distance: the fewest insertions, deletions, and substitutions.

    Args:
        reference: The reference tokens (words, or the characters of a string).
        hypothesis: The tokens to compare with it.

    Returns:
        The number of single-token edits that turn one into the other.
    """
    # A shared start or end costs nothing, and transcripts mostly agree, so
    # trimming it first leaves a much smaller table to fill.
    start = 0
    limit = min(len(reference), len(hypothesis))
    while start < limit and reference[start] == hypothesis[start]:
        start += 1
    end_ref, end_hyp = len(reference), len(hypothesis)
    while end_ref > start and end_hyp > start and reference[end_ref - 1] == hypothesis[end_hyp - 1]:
        end_ref -= 1
        end_hyp -= 1
    first, second = reference[start:end_ref], hypothesis[start:end_hyp]
    if len(first) < len(second):
        first, second = second, first
    if not second:
        return len(first)
    previous = list(range(len(second) + 1))
    for row, token in enumerate(first, start=1):
        current = [row]
        left = row
        for column, other in enumerate(second, start=1):
            diagonal = previous[column - 1] + (token != other)
            above = previous[column] + 1
            left = min(diagonal, above, left + 1)
            current.append(left)
        previous = current
    return previous[-1]


def normalise_for_scoring(text: str) -> str:
    """Prepare a transcript for scoring: cleaned, lower case, no punctuation.

    The text pipeline's :class:`~tulip.data.cleaning.TextCleaner` runs first,
    without artifact removal (Unicode NFC, quotes and dashes unified, lower
    case). Invisible format characters, such as a soft hyphen or a zero-width
    space, are dropped. Every punctuation character becomes a space, and runs of
    whitespace collapse to one. Symbols such as ``♪`` are kept as words, so a
    transcript that adds them is charged for it.
    """
    cleaned = _CLEANER.clean(text)
    kept = "".join(
        " " if category.startswith("P") else char
        for char in cleaned
        if (category := unicodedata.category(char)) != "Cf"
    )
    return " ".join(kept.split())


class SampleErrors(BaseModel):
    """The edits one transcript needs to match its reference.

    Attributes:
        id: The sample's id.
        words: Words in the normalised reference.
        word_errors: Word-level edits between reference and transcript.
        characters: Characters in the normalised reference, spaces included.
        character_errors: Character-level edits between reference and transcript.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    words: int
    word_errors: int
    characters: int
    character_errors: int


class TranscriptionReport(BaseModel):
    """How far a set of transcripts is from its human references.

    Attributes:
        checkpoint: The ASR checkpoint that produced the transcripts.
        revision: The Hub revision the checkpoint was pinned to, or ``None``
            when the run took the latest weights.
        language: The language decoding was forced to.
        scored: Samples that had a reference and were scored.
        unscored: Samples with no reference, left out of every total.
        words: Reference words across the scored samples.
        word_errors: Word edits across the scored samples.
        wer: ``word_errors / words``, or ``None`` when nothing was scored.
        characters: Reference characters across the scored samples.
        character_errors: Character edits across the scored samples.
        cer: ``character_errors / characters``, or ``None`` when nothing was
            scored.
        samples: Each scored sample's counts, sorted by id.
    """

    model_config = ConfigDict(frozen=True)

    checkpoint: str
    revision: str | None = None
    language: str
    scored: int
    unscored: int
    words: int
    word_errors: int
    wer: float | None
    characters: int
    character_errors: int
    cer: float | None
    samples: tuple[SampleErrors, ...]

    def save(self, path: Path | str) -> None:
        """Write the report as deterministic JSON."""
        save_report(self, path, digits=_REPORT_DIGITS)


def transcription_report(
    samples: Iterable[Sample], *, checkpoint: str, language: str, revision: str | None = None
) -> TranscriptionReport:
    """Score each sample's ``text`` against its reference transcript.

    The reference is ``metadata["reference_text"]``, which the ASR bridge keeps
    for every clip that came with one. A transcribed sample with no text, which
    is how an empty ASR output reads back from a manifest, is scored as an empty
    transcript: every reference word was missed. Samples without a reference, or
    whose reference is empty once normalised, are counted as unscored, as is an
    untranscribed sample with no text.

    Args:
        samples: Transcribed samples.
        checkpoint: The ASR checkpoint, recorded in the report.
        revision: The checkpoint's pinned Hub revision, recorded in the report.
        language: The decoding language, recorded in the report.

    Returns:
        The corpus totals and each scored sample's counts.
    """
    scored: list[SampleErrors] = []
    unscored = 0
    for sample in samples:
        reference = sample.metadata.get(REFERENCE_KEY)
        hypothesis = sample.text
        if hypothesis is None and "transcribed_by" in sample.metadata:
            hypothesis = ""
        errors = (
            _sample_errors(sample.id, reference, hypothesis)
            if isinstance(reference, str) and hypothesis is not None
            else None
        )
        if errors is None:
            unscored += 1
        else:
            scored.append(errors)
    scored.sort(key=lambda errors: errors.id)
    words = sum(errors.words for errors in scored)
    characters = sum(errors.characters for errors in scored)
    word_errors = sum(errors.word_errors for errors in scored)
    character_errors = sum(errors.character_errors for errors in scored)
    return TranscriptionReport(
        checkpoint=checkpoint,
        revision=revision,
        language=language,
        scored=len(scored),
        unscored=unscored,
        words=words,
        word_errors=word_errors,
        wer=word_errors / words if scored else None,
        characters=characters,
        character_errors=character_errors,
        cer=character_errors / characters if scored else None,
        samples=tuple(scored),
    )


def _sample_errors(sample_id: str, reference: str, hypothesis: str) -> SampleErrors | None:
    """Count one transcript's edits against its reference.

    Returns ``None`` when the reference is empty once normalised, such as one
    that is only punctuation: there is nothing to measure the transcript against.
    """
    reference = normalise_for_scoring(reference)
    if not reference:
        return None
    hypothesis = normalise_for_scoring(hypothesis)
    return SampleErrors(
        id=sample_id,
        words=len(reference.split()),
        word_errors=edit_distance(reference.split(), hypothesis.split()),
        characters=len(reference),
        character_errors=edit_distance(reference, hypothesis),
    )
