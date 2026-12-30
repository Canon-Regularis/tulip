"""CLI tests for analyze, and for its way into the benchmark report."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from test_real_text_commit_policy import _per_sample_keys
from tulip.cli.app import app
from tulip.evaluation.predictions import PredictionRecord, SplitPredictions

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import Result

runner = CliRunner()

_LABELS = ("kashubia", "podhale", "spisz")


def _record(
    sample_id: str,
    y_true: str,
    y_pred: str,
    confidence: float = 0.8,
    speaker: str = "spk0",
) -> PredictionRecord:
    rest = (1.0 - confidence) / (len(_LABELS) - 1)
    proba = tuple(confidence if label == y_pred else rest for label in _LABELS)
    return PredictionRecord(
        id=sample_id,
        y_true=y_true,
        y_pred=y_pred,
        proba=proba,
        source="syn",
        speaker_id=speaker,
        n_chars=40,
    )


def _save_predictions(path: Path) -> None:
    records = (
        _record("s0", "podhale", "podhale", speaker="informant_anna"),
        _record("s1", "podhale", "spisz", speaker="informant_anna"),  # family match, wrong dialect
        _record("s2", "spisz", "podhale", speaker="informant_jan"),
        _record("s3", "kashubia", "kashubia", speaker="informant_ola"),
        _record("s4", "podhale", "kashubia", speaker="informant_ola"),  # family mismatch
    )
    SplitPredictions(model="m", split="test", labels=_LABELS, records=records).save(path)


def test_analyze_hierarchical_and_power_markdown(tmp_path: Path) -> None:
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    result = runner.invoke(app, ["analyze", str(path), "--hierarchical", "--power"])
    assert result.exit_code == 0, result.output
    assert "Hierarchical metrics" in result.output
    assert "power" in result.output.lower()


def test_analyze_hierarchical_and_power_json(tmp_path: Path) -> None:
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    result = runner.invoke(app, ["analyze", str(path), "--hierarchical", "--power", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "hierarchical" in payload
    assert "power" in payload


def test_analyze_fairness(tmp_path: Path) -> None:
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    result = runner.invoke(app, ["analyze", str(path), "--fairness"])
    assert result.exit_code == 0, result.output
    assert "Fairness" in result.output

    result_json = runner.invoke(app, ["analyze", str(path), "--fairness", "--json"])
    assert result_json.exit_code == 0, result_json.output
    assert "fairness" in json.loads(result_json.output)


def test_analyze_writes_markdown_to_out_file(tmp_path: Path) -> None:
    # The real-corpus runbook feeds analyze's report to `card benchmark --bias`, so
    # it must land in a file as clean markdown, not via a rich-console redirect that
    # would mangle a table cell like "[0.5, 0.9]" as console markup.
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    out = tmp_path / "bias.md"
    result = runner.invoke(app, ["analyze", str(path), "--fairness", "--out", str(out)])
    assert result.exit_code == 0, result.output
    body = out.read_text(encoding="utf-8")
    assert "Fairness" in body
    assert "Selective prediction" in body  # the base report is written too
    assert "\x1b[" not in body  # no ANSI escapes leaked into the file


def test_analyze_writes_json_to_out_file(tmp_path: Path) -> None:
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    out = tmp_path / "analysis.json"
    result = runner.invoke(app, ["analyze", str(path), "--power", "--json", "--out", str(out)])
    assert result.exit_code == 0, result.output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "power" in payload and "selective" in payload


def test_aggregates_only_keeps_no_sample_and_rounds(tmp_path: Path) -> None:
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    out = tmp_path / "fairness.json"
    result = runner.invoke(
        app,
        [
            "analyze",
            str(path),
            "--fairness",
            "--hierarchical",
            "--power",
            "--json",
            "--aggregates-only",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert {"fairness", "hierarchical", "power", "errors", "selective"} <= set(payload)
    assert "hardest_errors" not in payload["errors"]
    assert "least_confident" not in payload["errors"]
    assert "curve" not in payload["selective"]
    assert _per_sample_keys(payload) == []
    text = out.read_text(encoding="utf-8")
    assert "informant_" not in text  # no speaker is named, in a key or a value
    speakers = next(d for d in payload["fairness"]["dimensions"] if d["dimension"] == "speaker_id")
    assert speakers["n_groups"] == 3 and speakers["gap"] > 0  # the disparity itself stays
    assert speakers["best_group"] is None and speakers["worst_group"] is None
    assert all(row["dimension"] != "speaker_id" for row in payload["errors"]["slices"])
    assert all(len(number.split(".")[1]) <= 6 for number in _decimals(text))


#: Anything in the small corpus that names one of its samples or speakers.
_NAMED = re.compile(r"informant_|\bs[0-4]\b")


def _analyse(tmp_path: Path, *options: str) -> Path:
    """Run analyze on the small corpus and return the file it wrote."""
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    out = tmp_path / "bias.md"
    result = runner.invoke(app, ["analyze", str(path), *options, "--out", str(out)])
    assert result.exit_code == 0, result.output
    return out


def _report(tmp_path: Path, bias: Path) -> tuple[Result, Path]:
    """Build the benchmark report around a bias analysis."""
    board = tmp_path / "board"
    board.mkdir()
    (board / "leaderboard.md").write_text("# Leaderboard: b\n", encoding="utf-8")
    out = tmp_path / "benchmark.md"
    args = ["card", "benchmark", str(board), "--bias", str(bias), "--out", str(out)]
    return runner.invoke(app, args), out


def test_the_aggregates_reach_the_report_without_a_sample_or_speaker(tmp_path: Path) -> None:
    bias = _analyse(tmp_path, "--fairness", "--aggregates-only")
    result, out = _report(tmp_path, bias)

    assert result.exit_code == 0, result.output
    body = out.read_text(encoding="utf-8")
    assert _NAMED.search(body) is None
    assert "Highest-confidence errors" not in body
    # The population numbers stay: the speaker gap, the other slices, the confusions.
    assert re.search(r"\| speaker_id \| not named .*\| not named \|", body)
    assert "| source | syn |" in body
    assert "Most-confused pairs" in body


def test_aggregates_only_prints_no_name_to_the_console(tmp_path: Path) -> None:
    path = tmp_path / "predictions_test.json"
    _save_predictions(path)
    result = runner.invoke(app, ["analyze", str(path), "--aggregates-only"])
    assert result.exit_code == 0, result.output
    assert "Error analysis" in result.output
    assert _NAMED.search(result.output) is None


@pytest.mark.parametrize(
    "options",
    [(), ("--fairness",), ("--json",), ("--json", "--fairness", "--aggregates-only")],
    ids=["full", "full-fairness", "json", "aggregates-json"],
)
def test_the_report_refuses_any_other_analysis(tmp_path: Path, options: tuple[str, ...]) -> None:
    result, out = _report(tmp_path, _analyse(tmp_path, *options))

    assert result.exit_code != 0
    assert "--aggregates-only" in result.output  # the way to make a safe one
    assert _NAMED.search(result.output) is None
    assert not out.exists()


def _decimals(text: str) -> list[str]:
    return re.findall(r"\d+\.\d+", text)
