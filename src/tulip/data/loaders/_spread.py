"""Pick a limited slice of a corpus that spans as many speakers as it can.

Release transcripts list each speaker's recordings together, so taking the
first N rows of a limited fetch gives one or two speakers. A corpus like that
cannot be split speaker-disjointly, which every tulip experiment needs. This
picks rows one speaker at a time instead, so a small fetch is still usable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["spread_across_speakers"]

T = TypeVar("T")


def spread_across_speakers(
    items: Sequence[T], limit: int | None, speaker: Callable[[T], str]
) -> list[T]:
    """Pick up to ``limit`` items, one speaker at a time.

    Speakers are visited in the order they first appear. Each round takes every
    speaker's next item, until ``limit`` items are picked or none are left. So
    every speaker gets one item before any gets a second. The picked items come
    back in their original order, and the choice never varies between runs.

    Args:
        items: The candidate items, in release order.
        limit: How many to pick, or ``None`` for all of them.
        speaker: The speaker of an item. Items with the same value share a
            speaker; an empty string is a speaker like any other.

    Returns:
        The picked items, in the order they appear in ``items``.
    """
    if limit is None or limit >= len(items):
        return list(items)
    by_speaker: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        by_speaker.setdefault(speaker(item), []).append(index)
    queues = list(by_speaker.values())
    picked: list[int] = []
    depth = 0
    while len(picked) < limit:
        # Speakers with nothing left drop out, so a few speakers with many
        # recordings do not make every later round walk the whole list.
        queues = [queue for queue in queues if depth < len(queue)]
        for queue in queues:
            picked.append(queue[depth])
            if len(picked) == limit:
                break
        depth += 1
    return [items[index] for index in sorted(picked)]
