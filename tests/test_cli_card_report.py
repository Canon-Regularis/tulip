"""`tulip card report` renders, checks, and refuses like the renderer it wraps."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from tulip.cli.app import app

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()

_TEMPLATE = (
    "---\nsources:\n  board: benchmarks/results/board\n---\n"
    "# Report\n\nMacro F1 was {{ num board/provenance.json :: results[0].f1_macro | f3 }}.\n"
)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    board = tmp_path / "benchmarks" / "results" / "board"
    board.mkdir(parents=True)
    (board / "provenance.json").write_text(
        json.dumps({"results": [{"f1_macro": 0.8123}]}), encoding="utf-8"
    )
    (tmp_path / "report.md").write_text(_TEMPLATE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_renders_to_a_file(workspace: Path) -> None:
    result = runner.invoke(app, ["card", "report", "report.md", "--out", "docs/report.md"])
    assert result.exit_code == 0, result.output
    text = (workspace / "docs" / "report.md").read_text(encoding="utf-8")
    assert "Macro F1 was 0.812." in text
    assert "benchmarks/results/board/provenance.json sha256:" in text


def test_check_writes_nothing(workspace: Path) -> None:
    result = runner.invoke(app, ["card", "report", "report.md", "--check"])
    assert result.exit_code == 0, result.output
    assert "every marker resolves" in result.output
    assert sorted(p.name for p in workspace.iterdir()) == ["benchmarks", "report.md"]


def test_check_with_out_catches_a_stale_render(workspace: Path) -> None:
    rendered = ["card", "report", "report.md", "--out", "docs/report.md"]
    assert runner.invoke(app, rendered).exit_code == 0
    check = ["card", "report", "report.md", "--check", "--out", "docs/report.md"]
    assert runner.invoke(app, check).exit_code == 0

    board = workspace / "benchmarks" / "results" / "board" / "provenance.json"
    board.write_text(json.dumps({"results": [{"f1_macro": 0.9}]}), encoding="utf-8")
    result = runner.invoke(app, check)
    assert result.exit_code == 1
    assert "not the current render" in " ".join(result.output.split())

    missing = runner.invoke(app, ["card", "report", "report.md", "--check", "--out", "no.md"])
    assert missing.exit_code == 1
    assert not (workspace / "no.md").exists()


def test_stdout_is_exactly_what_out_writes(workspace: Path) -> None:
    long_line = "Every word here keeps the line long. " * 6
    (workspace / "report.md").write_text(
        _TEMPLATE
        + f"\nSee [the board](benchmarks/x.md), the \u0394 column, and kaj.\n{long_line}\n",
        encoding="utf-8",
    )
    printed = runner.invoke(app, ["card", "report", "report.md"])
    assert printed.exit_code == 0, printed.output
    assert runner.invoke(app, ["card", "report", "report.md", "--out", "r.md"]).exit_code == 0
    written = (workspace / "r.md").read_text(encoding="utf-8")
    assert printed.stdout_bytes.decode("utf-8") == written
    assert "[the board](benchmarks/x.md)" in written


def test_a_hand_typed_number_fails_cleanly(workspace: Path) -> None:
    (workspace / "report.md").write_text(_TEMPLATE + "\nIt beat 0.5.\n", encoding="utf-8")
    result = runner.invoke(app, ["card", "report", "report.md", "--check"])
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "hand-typed number" in " ".join(result.output.split())


def test_source_overrides_an_alias(workspace: Path) -> None:
    other = workspace / "rehearsal"
    other.mkdir()
    (other / "provenance.json").write_text(
        json.dumps({"results": [{"f1_macro": 0.25}]}), encoding="utf-8"
    )
    result = runner.invoke(
        app, ["card", "report", "report.md", "--source", f"board={other}", "--out", "r.md"]
    )
    assert result.exit_code == 0, result.output
    assert "Macro F1 was 0.250." in (workspace / "r.md").read_text(encoding="utf-8")


def test_a_malformed_source_is_refused(workspace: Path) -> None:
    result = runner.invoke(app, ["card", "report", "report.md", "--source", "board"])
    assert result.exit_code == 1
    assert "ALIAS=DIR" in result.output


def test_a_text_only_stdout_still_gets_the_report(workspace: Path) -> None:
    import contextlib
    import io

    from tulip.cli.commands.cards import _print_markdown

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        _print_markdown("| a | [0.5, 0.9] |")
    assert "[0.5, 0.9]" in captured.getvalue()
