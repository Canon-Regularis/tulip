"""Tests for nest_markdown: embedding one markdown document under another's section."""

from __future__ import annotations

import pytest

from tulip._serialize import nest_markdown


def test_headings_shift_and_keep_their_relative_depths() -> None:
    assert nest_markdown("# A\n\n## B\n\ntext\n\n### C", 3) == "### A\n\n#### B\n\ntext\n\n##### C"


def test_a_document_without_headings_is_unchanged() -> None:
    assert nest_markdown("| a |\n| --- |\n| 1 |", 3) == "| a |\n| --- |\n| 1 |"


def test_depth_is_capped_at_six() -> None:
    assert nest_markdown("# A\n\n#### D", 4) == "#### A\n\n###### D"


@pytest.mark.parametrize(
    ("document", "kept"),
    [
        pytest.param("# A\n```\n# code\n```", "# code", id="backticks"),
        pytest.param("# A\n~~~\n# code\n~~~", "# code", id="tildes"),
        # A tilde line inside a backtick block does not close it.
        pytest.param("# A\n```\n~~~\n# code\n```", "# code", id="mixed-fences"),
        # A shorter fence inside a longer one does not close it.
        pytest.param("# A\n````\n```\n# code\n```\n````", "# code", id="longer-outer"),
    ],
)
def test_lines_in_fenced_code_are_never_headings(document: str, kept: str) -> None:
    assert f"\n{kept}\n" in nest_markdown(document, 3)


def test_headings_after_a_code_block_still_shift() -> None:
    nested = nest_markdown("# A\n```\n~~~\n```\n## B", 3)

    assert nested.endswith("\n#### B")


def test_an_inline_triple_backtick_span_is_not_a_fence() -> None:
    nested = nest_markdown("# A\n```x``` y\n## B", 3)

    assert nested.endswith("\n#### B")


def test_setext_headings_shift_like_hash_headings() -> None:
    nested = nest_markdown("Title\n=====\n\nPart\n----\n\nbody", 3)

    assert nested == "### Title\n\n#### Part\n\nbody"


def test_a_rule_after_a_blank_line_is_not_a_heading() -> None:
    nested = nest_markdown("# A\n\ntext\n\n---\n\nmore", 3)

    assert "\n---\n" in nested


def test_a_hash_without_a_space_is_a_heading_as_the_renderer_reads_it() -> None:
    # Python-Markdown renders "#1 priority" as an H1, so it must shift too.
    assert nest_markdown("# A\n\n#1 priority", 3) == "### A\n\n###1 priority"


def test_only_newlines_split_lines() -> None:
    # U+2028 inside a table cell must stay inside the cell.
    nested = nest_markdown("# T\n\n| a | b\u2028c |", 3)

    assert nested == "### T\n\n| a | b\u2028c |"
