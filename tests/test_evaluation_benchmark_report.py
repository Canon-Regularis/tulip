"""Tests for the paper-style benchmark report assembler."""

from __future__ import annotations

from pathlib import Path

import pytest

from tulip.core.exceptions import ConfigurationError, DataError
from tulip.evaluation.benchmark_report import DEFAULT_TITLE, benchmark_report
from tulip.evaluation.error_analysis import error_report
from tulip.evaluation.fairness import fairness_report
from tulip.evaluation.predictions import PredictionRecord, SplitPredictions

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


@pytest.mark.parametrize(
    ("bias_md", "found"),
    [
        (
            "# Errors\n\n| Sample | True | Predicted | Confidence |\n"
            "| :--- | ---: | ---: | ---: |\n| dgp-001 | podhale | spisz | 0.9 |",
            r"single samples \(line 3\)",
        ),
        ("| speaker_id | inf-07 * | 1 | 0.0 | 0.0 |", r"name a speaker \(line 1\)"),
        ("> | speaker_id | inf-07 | 1 | 0.0 | 0.0 |", "name a speaker"),
        ("speaker_id | inf-07 | 1 | 0.0 | 0.0", "name a speaker"),
        ("| `speaker_id` | inf-07 | 1 | 0.0 | 0.0 |\r\n", "name a speaker"),
        ("| speaker_id | not named | 0.2 | inf-08 | 1.0 | 0.8 | 0.2 | no |", "name a speaker"),
        ("| speaker_id | inf-07 | 0.2 | not named | 1.0 | 0.8 | 0.2 | no |", "name a speaker"),
        ("| speaker_id | accuracy |\n| --- | --- |\n| inf-07 | 0.2 |", "name a speaker"),
        (
            "| Model | Dimension | Value | N |\n| --- | --- | --- | --- |\n"
            "| lr | speaker_id | 7 | 1 |",
            "name a speaker",
        ),
        (
            "| Dimension | Group | Accuracy |\n| --- | --- | --- |\n| speaker_id | inf-07 | 0.2 |",
            "name a speaker",
        ),
        (
            "| Dimension | Gap |\n| --- | --- |\n| gender | 0.2 |\n\n| speaker_id | 7 |",
            "name a speaker",
        ),
        (
            "| Dimension | Worst group | Gap |\n|--|--|--|\n| speaker_id | 7 | 0.2 |",
            "name a speaker",
        ),
        (
            "| Dimension | Best group | Gap |\n|--|--|--|\n| speaker_id | 7 | 0.2 |",
            "name a speaker",
        ),
        (
            "| Dimension | Worst group | Worst acc | Best group | Best acc | Gap | Ratio |\nSig |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
            "| speaker_id |\n" + "inf-07" * 20,
            "name a speaker",
        ),
        ("| Dimension | Gap |\n|--|--|\n| speaker_id | 7 | 0.2 |", "name a speaker"),
        ('\ufeff{"selective": {"aurc": 0.1}}\n', "JSON"),
        ("[0.1, 0.2]", "JSON"),
        ('UserWarning: one label\n{"id": "dgp-001"}', "JSON"),
        ('{"slices": [{"dimension": "speaker_id", "value": "inf-07"', "JSON"),
    ],
)
def test_a_bias_analysis_naming_a_sample_or_speaker_is_refused(
    tmp_path: Path, bias_md: str, found: str
) -> None:
    with pytest.raises(ConfigurationError, match=found) as error:
        benchmark_report(_board(tmp_path), bias_md=bias_md)
    assert "--aggregates-only" in str(error.value)
    assert "inf-0" not in str(error.value) and "dgp-001" not in str(error.value)


@pytest.mark.parametrize(
    "bias_md",
    [
        "The gap between speakers is wide, but speaker_id slices stay private.",
        "| Dimension | Gap |\n| :--- | ---: |\n| gender | 0.20 |",
        "| speaker_id | not named (low support) | 0.2 | not named | 1.0 | 0.8 | 0.2 | no |",
        "| Dimension | Groups | Gap | Sig |\n| --- | ---: | ---: | ---: |\n"
        "| speaker_id | 40 | 0.75 [0.6, 0.9] | yes |",
        "| Dimension | Gap | p |\n| --- | ---: | ---: |\n"
        "| speaker_id | 0.75 \u00b1 0.05 (0.70\u20130.80) | p < 1e-05 |",
        "> | Dimension | Gap |\n> | --- | ---: |\n> | speaker_id | 0.75 |",
        # The aggregates table as an 80-column console wraps it.
        "| Dimension | Worst group | Worst acc | Best group | Best acc | Gap | Ratio |\nSig |\n"
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| speaker_id | not named | 0.2 | not named | 1.0 | 0.8 | 0.2 | no |",
        "[The analysis](analyses/fairness.json) finds no gap.",
        "{not json}",
    ],
)
def test_a_summary_without_names_is_embedded(tmp_path: Path, bias_md: str) -> None:
    assert bias_md in benchmark_report(_board(tmp_path), bias_md=bias_md)


@pytest.mark.parametrize("speaker", ["inf-07", "7", "a|b"])
def test_the_check_reads_the_tables_the_reports_write(tmp_path: Path, speaker: str) -> None:
    # Each table is given alone, so no other part of the analysis can be what is caught.
    records = tuple(
        PredictionRecord(
            id=f"s{index}",
            y_true="podhale",
            y_pred="podhale" if index else "spisz",
            proba=(0.8, 0.2) if index else (0.2, 0.8),
            source="dgp",
            speaker_id=name,
        )
        for index, name in enumerate((speaker, f"{speaker}0"))
    )
    predictions = SplitPredictions(
        model="m", split="test", labels=("podhale", "spisz"), records=records
    )
    errors, fairness = error_report(predictions), fairness_report(predictions)
    slices = errors.to_markdown().partition("## Slice metrics")[2]
    board = _board(tmp_path)
    for table in (slices, fairness.to_markdown()):
        with pytest.raises(ConfigurationError, match="name a speaker"):
            benchmark_report(board, bias_md=table)
    for safe in (errors.aggregates(), fairness.aggregates()):
        benchmark_report(board, bias_md=safe.to_markdown())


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
