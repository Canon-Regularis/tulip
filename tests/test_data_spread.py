"""Tests for picking a limited corpus slice across speakers."""

from __future__ import annotations

from tulip.data.loaders._spread import spread_across_speakers

#: (speaker, clip) pairs grouped by speaker, the way release transcripts are.
GROUPED = [("a", 1), ("a", 2), ("a", 3), ("b", 4), ("b", 5), ("c", 6)]


def _speaker(item: tuple[str, int]) -> str:
    return item[0]


def test_each_speaker_gets_one_before_any_gets_two() -> None:
    assert spread_across_speakers(GROUPED, 3, _speaker) == [("a", 1), ("b", 4), ("c", 6)]


def test_later_rounds_take_each_speakers_next_item() -> None:
    picked = spread_across_speakers(GROUPED, 5, _speaker)
    assert picked == [("a", 1), ("a", 2), ("b", 4), ("b", 5), ("c", 6)]


def test_a_limit_below_the_speaker_count_takes_the_first_speakers() -> None:
    assert spread_across_speakers(GROUPED, 2, _speaker) == [("a", 1), ("b", 4)]


def test_picks_keep_their_original_order() -> None:
    interleaved = [("b", 1), ("a", 2), ("b", 3), ("c", 4), ("a", 5)]
    # b and a and c each give one, in the order they first appear; the result
    # still reads in input order.
    assert spread_across_speakers(interleaved, 3, _speaker) == [("b", 1), ("a", 2), ("c", 4)]


def test_no_limit_or_a_large_one_returns_everything() -> None:
    assert spread_across_speakers(GROUPED, None, _speaker) == GROUPED
    assert spread_across_speakers(GROUPED, 100, _speaker) == GROUPED


def test_one_speaker_is_the_first_n_items() -> None:
    items = [("a", i) for i in range(5)]
    assert spread_across_speakers(items, 3, _speaker) == items[:3]


def test_empty_input_and_a_zero_limit_give_nothing() -> None:
    assert spread_across_speakers([], 3, _speaker) == []
    assert spread_across_speakers(GROUPED, 0, _speaker) == []


def test_the_choice_is_the_same_every_time() -> None:
    runs = {tuple(spread_across_speakers(GROUPED, 4, _speaker)) for _ in range(5)}
    assert len(runs) == 1


def test_a_heavily_skewed_corpus_is_picked_quickly() -> None:
    # One speaker with many recordings among thousands with one each must not
    # make every round walk the whole speaker list.
    items = [("big", i) for i in range(20_000)] + [(f"s{i}", i) for i in range(20_000)]
    picked = spread_across_speakers(items, 30_000, _speaker)
    assert len(picked) == 30_000
    assert len({speaker for speaker, _ in picked}) == 20_001
