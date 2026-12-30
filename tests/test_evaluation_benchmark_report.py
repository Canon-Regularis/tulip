"""Tests for the paper-style benchmark report assembler."""

from __future__ import annotations

from pathlib import Path

import pytest

from tulip.core.exceptions import DataError
from tulip.evaluation.benchmark_report import DEFAULT_TITLE, benchmark_report

_LEADERBOARD = (
    "| Experiment | Model | F1 (macro) |\n| :--- | ---: | ---: |\n| real | majority | 0.10 |\n"
)
_SIGNIFICANCE = "# Significance: real\n\nmajority vs logistic_regression: p = 0.01\n"
_SECTIONS = (
    "## Abstract",
    "## Label hierarchy",
    "## Dataset",
    "## Protocol",
    "## Results",
    "## Significance",
    "## Demographic and geographic bias",
    "## Limitations",
)


def _board(tmp_path: Path) -> Path:
    board = tmp_path / "board"
    board.mkdir()
    (board / "leaderboard.md").write_text(_LEADERBOARD, encoding="utf-8")
    (board / "significance-real.md").write_text(_SIGNIFICANCE, encoding="utf-8")
    return board


def test_all_sections_present_and_byte_stable(tmp_path: Path) -> None:
    board = _board(tmp_path)
    doc = benchmark_report(board)
    for heading in _SECTIONS:
        assert heading in doc, heading
    assert doc.startswith("# Computational Identification of Polish Dialect Variation")
    assert "majority" in doc and "p = 0.01" in doc  # embedded board + significance
    assert "Lesser Polish" in doc and "Podhale" in doc  # taxonomy hierarchy table
    assert doc == benchmark_report(board)  # byte-stable


def test_synthetic_caption(tmp_path: Path) -> None:
    doc = benchmark_report(_board(tmp_path), synthetic=True)
    assert "Synthetic fixture, not real dialect accuracy" in doc


def test_embedded_datasheet_h1_is_demoted(tmp_path: Path) -> None:
    datasheet_md = "# Datasheet: dialektarium\n\n## Composition\n\n12 instances."
    doc = benchmark_report(_board(tmp_path), datasheets=[datasheet_md])
    assert "### Datasheet: dialektarium" in doc  # demoted so the report keeps one H1
    assert "\n# Datasheet:" not in doc


def test_bias_section_embeds_or_points(tmp_path: Path) -> None:
    board = _board(tmp_path)
    with_bias = benchmark_report(board, bias_md="worst-vs-best gender gap: 0.20")
    assert "worst-vs-best gender gap: 0.20" in with_bias
    without = benchmark_report(board)
    assert "tulip analyze" in without and "--fairness" in without


def test_missing_leaderboard_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataError, match="no leaderboard"):
        benchmark_report(empty)


# ---------------------------------------------------------- one H1, nested sections


def _h1_lines(doc: str) -> list[str]:
    return [line for line in doc.splitlines() if line.startswith("# ")]


def test_the_report_has_exactly_one_h1(tmp_path: Path) -> None:
    board = _board(tmp_path)
    (board / "significance-second.md").write_text(_SIGNIFICANCE, encoding="utf-8")

    doc = benchmark_report(
        board,
        datasheets=["# Datasheet: a\n\n## Composition\n\nx"],
        bias_md="# Fairness - lr (test)\n\n## Gaps\n\ny",
    )

    assert _h1_lines(doc) == [f"# {DEFAULT_TITLE}"]


def test_each_significance_file_sits_under_its_experiment(tmp_path: Path) -> None:
    board = _board(tmp_path)
    (board / "significance-lexical.md").write_text(
        "# Significance: test (n=144)\n\n## Pairwise\n\nlexical rows", encoding="utf-8"
    )

    doc = benchmark_report(board)

    assert "### lexical\n\n#### Significance: test (n=144)\n\n##### Pairwise" in doc
    assert "### real\n\n#### Significance: real" in doc
    assert doc.index("### lexical") < doc.index("### real")  # sorted by file name


def test_two_datasheets_are_both_embedded_in_order(tmp_path: Path) -> None:
    first = "# Datasheet: dialektarium\n\n## Composition\n\n12 instances."
    second = "# Datasheet: dgp\n\n## Composition\n\n30 instances."

    doc = benchmark_report(_board(tmp_path), datasheets=[first, second])

    assert "### Datasheet: dialektarium\n\n#### Composition\n\n12 instances." in doc
    assert "### Datasheet: dgp\n\n#### Composition\n\n30 instances." in doc
    assert doc.index("Datasheet: dialektarium") < doc.index("Datasheet: dgp")
    assert "\n## Composition" not in doc  # never at the report's own section level


def test_the_bias_analysis_nests_under_its_section(tmp_path: Path) -> None:
    doc = benchmark_report(_board(tmp_path), bias_md="# Fairness - lr (test)\n\ngap 0.2")

    assert "## Demographic and geographic bias\n\n### Fairness - lr (test)" in doc


def test_a_hash_inside_a_code_block_is_not_a_heading(tmp_path: Path) -> None:
    datasheet = "# Datasheet: a\n\n```\n# not a heading\n```"

    doc = benchmark_report(_board(tmp_path), datasheets=[datasheet])

    assert "\n# not a heading\n" in doc


def test_blank_datasheets_leave_the_pointer(tmp_path: Path) -> None:
    doc = benchmark_report(_board(tmp_path), datasheets=["  \n"])

    assert "tulip card datasheet" in doc


def test_the_committed_benchmark_page_has_one_h1() -> None:
    page = Path(__file__).resolve().parents[1] / "docs" / "benchmark.md"

    assert len(_h1_lines(page.read_text(encoding="utf-8"))) == 1


def test_a_datasheet_with_a_conformance_report_keeps_one_title(tmp_path: Path) -> None:
    # The conformance report has its own H1; it must nest under its section
    # inside the datasheet, not surface beside the datasheet in the report.
    from tulip.core.types import DatasetInfo, DialectLabels, Sample
    from tulip.data.splitting import DatasetSplits
    from tulip.data.validation import ManifestReport
    from tulip.evaluation.datasheet import DatasheetSpec, datasheet

    sample = Sample(id="x", text="tekst", speaker_id="s", labels=DialectLabels(dialect="podhale"))
    info = DatasetInfo(name="dgp", description="d", url="https://x", tier=1, tasks=("text",))
    sheet = datasheet(
        info,
        DatasetSplits(train=[sample], validation=[], test=[]),
        DatasheetSpec(),
        conformance=ManifestReport(path="m.csv", n_rows=1, n_usable=1, counts={}, issues=()),
    )

    doc = benchmark_report(_board(tmp_path), datasheets=[sheet])

    titles = [
        line
        for line in doc.splitlines()
        if line.startswith("### ") and ("Datasheet" in line or "Manifest" in line)
    ]
    assert titles == ["### Datasheet: dgp"]
    assert "##### Manifest validation summary" in doc
