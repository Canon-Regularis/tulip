"""Tests for the transcription error rates (WER and CER)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tulip.core.types import Sample
from tulip.data.transcribe import REFERENCE_KEY
from tulip.evaluation import (
    TranscriptionReport,
    edit_distance,
    normalise_for_scoring,
    transcription_report,
)

if TYPE_CHECKING:
    from pathlib import Path


def _transcribed(sample_id: str, reference: str | None, transcript: str) -> Sample:
    metadata = {} if reference is None else {REFERENCE_KEY: reference}
    return Sample(id=sample_id, text=transcript, speaker_id="spk", metadata=metadata)


def _report(*samples: Sample) -> TranscriptionReport:
    return transcription_report(samples, checkpoint="whisper-test", language="pl")


class TestEditDistance:
    @pytest.mark.parametrize(
        ("reference", "hypothesis", "distance"),
        [
            ("kitten", "sitting", 3),
            ("", "", 0),
            ("", "abc", 3),
            ("abc", "", 3),
            ("pasą", "pasą", 0),
        ],
    )
    def test_known_cases(self, reference: str, hypothesis: str, distance: int) -> None:
        assert edit_distance(reference, hypothesis) == distance

    def test_works_on_word_sequences(self) -> None:
        assert edit_distance(["baca", "się", "pyto"], ["baca", "pyto"]) == 1

    @given(st.lists(st.integers(0, 3), max_size=8), st.lists(st.integers(0, 3), max_size=8))
    def test_is_a_bounded_symmetric_distance(self, first: list[int], second: list[int]) -> None:
        assert edit_distance(first, first) == 0
        assert edit_distance(first, second) == edit_distance(second, first)
        assert edit_distance(first, second) <= max(len(first), len(second))


class TestNormaliseForScoring:
    def test_case_and_punctuation_go_but_diacritics_stay(self) -> None:
        assert normalise_for_scoring("Baca się pyto, „kaj” owce pasą?!") == (
            "baca się pyto kaj owce pasą"
        )

    def test_whitespace_collapses(self) -> None:
        assert normalise_for_scoring("  jo   żech\tje  ") == "jo żech je"


class TestTranscriptionReport:
    def test_hand_computed_polish_pair(self) -> None:
        # się->sie, pyto->pyta and kaj->gdzie are three word substitutions.
        report = _report(
            _transcribed("a", "Baca się pyto, kaj owce pasą.", "baca sie pyta gdzie owce pasą")
        )

        assert (report.words, report.word_errors, report.wer) == (6, 3, 0.5)
        reference = "baca się pyto kaj owce pasą"
        assert report.characters == len(reference)
        assert report.character_errors == edit_distance(reference, "baca sie pyta gdzie owce pasą")

    def test_case_and_punctuation_cost_nothing(self) -> None:
        report = _report(_transcribed("a", "Baca się pyto.", "BACA SIĘ PYTO!!"))

        assert (report.wer, report.cer) == (0.0, 0.0)

    def test_a_dropped_diacritic_is_an_error(self) -> None:
        report = _report(_transcribed("a", "się", "sie"))

        assert (report.word_errors, report.character_errors) == (1, 1)

    def test_totals_weigh_each_clip_by_its_length(self) -> None:
        # One wrong word in a one-word clip, none in a nine-word clip: 1/10,
        # not the 0.5 a mean of per-clip rates would give.
        report = _report(
            _transcribed("short", "tak", "nie"),
            _transcribed(
                "long",
                "jo żech je z Katowic i godom po naszymu",
                "jo żech je z Katowic i godom po naszymu",
            ),
        )

        assert report.wer == pytest.approx(0.1)

    def test_samples_without_a_reference_are_left_out(self) -> None:
        report = _report(
            _transcribed("a", "tak", "tak"),
            _transcribed("b", None, "cokolwiek"),
            _transcribed("c", " ?! ", "cokolwiek"),  # empty once normalised
        )

        assert (report.scored, report.unscored) == (1, 2)
        assert [errors.id for errors in report.samples] == ["a"]

    def test_nothing_scored_means_no_rates(self) -> None:
        report = _report(_transcribed("a", None, "tak"))

        assert (report.wer, report.cer, report.scored) == (None, None, 0)

    def test_samples_are_listed_by_id(self) -> None:
        report = _report(_transcribed("b", "tak", "tak"), _transcribed("a", "nie", "nie"))

        assert [errors.id for errors in report.samples] == ["a", "b"]

    def test_saving_is_byte_stable(self, tmp_path: Path) -> None:
        samples = [
            _transcribed("b", "Baca się pyto.", "baca sie pyto"),
            _transcribed("a", "kaj owce pasą", "gdzie owce pasą"),
        ]
        first, second = tmp_path / "first.json", tmp_path / "second.json"

        _report(*samples).save(first)
        _report(*reversed(samples)).save(second)

        assert first.read_bytes() == second.read_bytes()


def _textbook_distance(first: list[int], second: list[int]) -> int:
    """The full Levenshtein table, with no shortcuts, to check the fast one against."""
    table = [[0] * (len(second) + 1) for _ in range(len(first) + 1)]
    for row in range(len(first) + 1):
        table[row][0] = row
    for column in range(len(second) + 1):
        table[0][column] = column
    for row in range(1, len(first) + 1):
        for column in range(1, len(second) + 1):
            table[row][column] = min(
                table[row - 1][column] + 1,
                table[row][column - 1] + 1,
                table[row - 1][column - 1] + (first[row - 1] != second[column - 1]),
            )
    return table[-1][-1]


@given(st.lists(st.integers(0, 3), max_size=12), st.lists(st.integers(0, 3), max_size=12))
def test_edit_distance_matches_the_textbook_table(first: list[int], second: list[int]) -> None:
    assert edit_distance(first, second) == _textbook_distance(first, second)


class TestReviewRegressions:
    def test_words_read_aloud_in_parentheses_are_not_errors(self) -> None:
        # The text cleaner's artifact rules would delete this parenthetical from
        # the reference only, charging a perfect transcript two insertions.
        report = _report(
            _transcribed(
                "a",
                "Jan Kiepura (śpiewak operowy) urodził się w Sosnowcu.",
                "Jan Kiepura śpiewak operowy urodził się w Sosnowcu",
            )
        )

        assert report.wer == 0.0

    def test_invisible_format_characters_are_dropped(self) -> None:
        assert normalise_for_scoring("roz\u00admowa\u200b") == "rozmowa"

    def test_an_empty_asr_output_scores_the_same_after_a_reload(self, tmp_path: Path) -> None:
        # Whisper can return nothing for a near-silent clip. The manifest reader
        # reads an empty text back as none, and that must still count as every
        # reference word missed, not drop out of the totals.
        from tulip.data.reading import read_samples
        from tulip.data.transcribe import transcribe_samples, write_transcribed_manifest

        clip = tmp_path / "quiet.wav"
        clip.write_bytes(b"RIFFquiet")
        source = Sample(id="q", text="ala ma kota", audio_path=clip, speaker_id="spk")
        transcribed = transcribe_samples([source], asr=lambda path: "")
        write_transcribed_manifest(transcribed, tmp_path / "asr")

        in_memory = _report(*transcribed)
        reloaded = _report(*read_samples(tmp_path / "asr"))

        assert (in_memory.scored, in_memory.wer) == (1, 1.0)
        assert reloaded == in_memory
