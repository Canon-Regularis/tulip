"""What in an analysis identifies a sample or a speaker, and how to spot it.

The per-sample predictions stay private, so a document that is committed may hold
only corpus-level numbers. Three modules share that rule: the error and fairness
reports leave these parts out of their aggregates, and the benchmark report
refuses to embed an analysis that still has them. The reports take the headers of
their tables from here, so the check reads the columns they write.
"""

from __future__ import annotations

import json
import re

__all__ = [
    "DISPARITY_HEADERS",
    "EXEMPLAR_HEADERS",
    "IDENTIFYING_DIMENSIONS",
    "NOT_NAMED",
    "SLICE_HEADERS",
    "identifying_content",
]

#: Slice dimensions whose group names identify a person, not a population.
IDENTIFYING_DIMENSIONS = frozenset({"speaker_id"})

#: Stands in a table for a group whose name was left out.
NOT_NAMED = "not named"

#: Headers of the table that lists single samples.
EXEMPLAR_HEADERS = ("Sample", "True", "Predicted", "Confidence")

_GROUP = "Value"
_WORST_GROUP = "Worst group"
_BEST_GROUP = "Best group"

#: Headers of the table with one row per group of each slice dimension.
SLICE_HEADERS = ("Dimension", _GROUP, "N", "Accuracy", "F1 (macro)")

#: Headers of the table with the best and worst group of each slice dimension.
DISPARITY_HEADERS = (
    "Dimension",
    _WORST_GROUP,
    "Worst acc",
    _BEST_GROUP,
    "Best acc",
    "Gap",
    "Ratio",
    "Sig",
)

#: Columns of those tables that name a group.
_GROUP_COLUMNS = frozenset({_GROUP, _WORST_GROUP, _BEST_GROUP})

#: A JSON key under which an analysis or a predictions dump names a sample or a
#: speaker, found even when other text surrounds the JSON or its end is missing.
_IDENTIFYING_KEY = re.compile(
    r'"(?:id|speaker_id|dimension|hardest_errors|least_confident)"\s*:', re.IGNORECASE
)

#: One cell of the line that separates a table's header from its rows.
_SEPARATOR = re.compile(r":?-+:?")

#: A cell that holds numbers, such as an interval or a p-value, a verdict, or nothing.
#: The escapes are the signs a writer may use: plus-minus, dashes, minus, and bounds.
_MEASUREMENT = re.compile(
    r"(?:\de[+-]?\d|p\s*[<=>]|[\d\s.,%()\[\]<>=~+\u00b1\u2013\u2014\u2212\u2264\u2265-])*"
    r"|yes|no|n/a",
    re.IGNORECASE,
)


def identifying_content(markdown: str) -> str | None:
    """Say where an analysis lists single samples or named speakers, if it does.

    This recognises what ``tulip analyze`` writes: its table of single samples, a
    table row that names a speaker, and its JSON output. It cannot tell that a
    name in hand-written prose belongs to a speaker.

    Args:
        markdown: The analysis, as Markdown or as the JSON given by mistake.

    Returns:
        What was found, as a phrase that names no sample and no speaker, or
        ``None`` when there is nothing.
    """
    if _is_json(markdown) or _IDENTIFYING_KEY.search(markdown):
        return "JSON instead of Markdown"
    header: list[str] = []
    previous: list[str] = []
    for number, line in enumerate(markdown.split("\n"), start=1):
        cells = _cells(line)
        if tuple(cells[: len(EXEMPLAR_HEADERS)]) == EXEMPLAR_HEADERS:
            return f"a table of single samples (line {number})"
        if not cells:
            header = []
        elif all(_SEPARATOR.fullmatch(cell) for cell in cells):
            # A header that a narrow console wrapped has lost columns, so it says nothing.
            header = previous if len(previous) == len(cells) else []
        elif not IDENTIFYING_DIMENSIONS.isdisjoint(cells) and _may_name_a_group(cells, header):
            return f"a table row that may name a speaker (line {number})"
        previous = cells
    return None


def _is_json(text: str) -> bool:
    """Whether the whole text is one JSON object or array."""
    stripped = text.lstrip("\ufeff").strip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        json.loads(stripped)
    except (ValueError, RecursionError):
        return False
    return True


def _cells(line: str) -> list[str]:
    """The cells of a table row; empty when the line is not one."""
    row = line.strip().lstrip("> ")
    if "|" not in row:
        return []
    return [cell.strip(" \t`*") for cell in row.removeprefix("|").removesuffix("|").split("|")]


def _may_name_a_group(cells: list[str], header: list[str]) -> bool:
    """Whether a row sliced by speaker shows more than numbers.

    A row that does not line up with a header, such as one copied without its
    table or holding a name with a ``|`` in it, passes only when it leaves out
    both the best and the worst group.
    """
    unnamed = [cell.startswith(NOT_NAMED) for cell in cells]
    if len(cells) != len(header):
        return sum(unnamed) < 2
    return any(
        column in _GROUP_COLUMNS or not _MEASUREMENT.fullmatch(cell)
        for column, cell, left_out in zip(header, cells, unnamed, strict=True)
        if cell not in IDENTIFYING_DIMENSIONS and not left_out
    )
