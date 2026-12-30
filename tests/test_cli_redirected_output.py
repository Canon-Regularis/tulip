"""Output saved with ``> FILE`` is UTF-8, and a Markdown report arrives unchanged."""

from __future__ import annotations

import contextlib
import io
import re
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

import tulip.data.validation
import tulip.evaluation
import tulip.pipeline
import tulip.robustness
from test_cli_analyze import _save_predictions
from test_cli_json_output import _TEXT, workspace  # noqa: F401 - the fixture is used by name
from tulip.cli import _context
from tulip.cli.app import app

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: A row far wider than 80 columns, letters cp1252 lacks, and text like markup.
_REPORT = "# Raport\n\n| Żółw | Δ | [name] |\n| :--- | :--- | :--- |\n" + f"| {'ż ' * 90}| 1 | 2 |"


#: Typer colours its help on GitHub Actions, even in a redirect.
_ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")


class _Terminal(io.TextIOWrapper):
    def isatty(self) -> bool:
        return True


def _plain_console() -> _context._ResultConsole:
    """A console that ignores the width and the colours of the caller's terminal."""
    return _context._ResultConsole(width=80, color_system=None)


@pytest.fixture(autouse=True)
def _default_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo what one run leaves on the shared console, and any choice of the caller."""
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.setattr(_context._console, "original_encoding", None)


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Callable[..., bytes]:
    """Run a command with standard output on a stream of its own; return the bytes."""

    def _run(
        *args: str,
        encoding: str = "cp1252",
        errors: str = "strict",
        stream: type[io.TextIOWrapper] = io.TextIOWrapper,
    ) -> bytes:
        written = io.BytesIO()
        monkeypatch.setattr(sys, "stdout", stream(written, encoding, errors, newline=""))
        code = app(list(args), standalone_mode=False)
        sys.stdout.flush()
        assert code in (None, 0)
        return written.getvalue()

    return _run


@pytest.fixture
def stubbed_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every report the same difficult text, without training anything."""
    report = SimpleNamespace(to_markdown=lambda: _REPORT, ok=True)

    def make(*_: Any, **__: Any) -> Any:
        return report

    novelty = SimpleNamespace(evaluate=make, fit_conformal=make)
    monkeypatch.setattr("tulip.config.load_experiment_config", make)
    monkeypatch.setattr("tulip.data.read_samples", lambda *_: [])
    monkeypatch.setattr(tulip.pipeline.DialectClassifier, "load", staticmethod(make))
    for module, name in (
        (tulip.pipeline, "evaluate_samples"),
        (tulip.pipeline, "learning_curve"),  # stands for all that share _emit_report
        (tulip.evaluation, "run_loco"),
        (tulip.robustness, "run_robustness"),
        (tulip.data.validation, "validate_manifest"),
    ):
        monkeypatch.setattr(module, name, make)
    for name in ("ConformalClassifier", "OpenSetClassifier"):
        monkeypatch.setattr(tulip.pipeline, name, lambda *_, **__: novelty)


_REPORT_COMMANDS = (
    ("evaluate", "model", "data"),
    ("learning-curve", "config"),
    ("transfer", "config"),
    ("robustness", "config"),
    ("openset", "model", "calibration", "test"),
    ("data", "validate", "manifest"),
)


@pytest.mark.usefixtures("stubbed_reports")
@pytest.mark.parametrize("args", _REPORT_COMMANDS, ids=lambda args: args[0])
def test_a_redirected_report_is_the_exact_text(
    args: tuple[str, ...], run: Callable[..., bytes]
) -> None:
    for encoding in ("cp1252", "utf-8"):
        assert run(*args, encoding=encoding).decode("utf-8") == _REPORT + "\n"


def test_a_redirected_analysis_is_what_out_writes(
    tmp_path: Path, run: Callable[..., bytes]
) -> None:
    predictions, saved = tmp_path / "predictions.json", tmp_path / "analysis.md"
    _save_predictions(predictions)
    args = ("analyze", str(predictions), "--fairness", "--power")

    printed = run(*args)
    run(*args, "--out", str(saved))

    assert printed == saved.read_bytes()


@pytest.mark.usefixtures("stubbed_reports")
def test_a_terminal_still_gets_a_wrapped_report(
    run: Callable[..., bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_context, "_console", _plain_console())
    shown = run("evaluate", "model", "data", encoding="utf-8", stream=_Terminal).decode("utf-8")
    assert _REPORT not in shown
    assert "name" in shown  # not taken for formatting
    assert shown.count("ż") == 90


@pytest.mark.parametrize(
    "command",
    [
        ("explain", "{single}", _TEXT),
        ("predict", "{single}", _TEXT, "--explain", "top_tfidf"),
        ("contrast", "{train}", "podhale", "silesia", "--min-support", "1"),
        ("isogloss-diagnostics", "{single}", "{test}", "--min-support", "1"),
    ],
    ids=lambda command: command[0],
)
def test_commands_that_crashed_on_windows_write_utf8(
    command: tuple[str, ...],
    workspace: dict[str, str],  # noqa: F811 - the imported fixture
    run: Callable[..., bytes],
) -> None:
    text = run(*(arg.format(**workspace) for arg in command)).decode("utf-8")
    assert not text.isascii()
    # The borders stay plain: older Windows shells do not read UTF-8.
    assert not any("\u2500" <= letter <= "\u257f" for letter in text)


def test_redirected_help_keeps_its_plain_borders(run: Callable[..., bytes]) -> None:
    text = _ANSI_STYLE.sub("", run("robustness", "--help").decode("cp1252"))
    assert "--perturbation" in text
    assert text.isascii()


def test_a_chosen_encoding_is_kept(
    run: Callable[..., bytes], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PYTHONIOENCODING", "cp1250")
    table = run("data", "list", "--root", str(tmp_path / "żółw"), encoding="cp1250")
    assert "żółw" in table.decode("cp1250").replace("\r", "").replace("\n", "")

    monkeypatch.setattr(
        tulip.data.validation,
        "validate_manifest",
        lambda *_, **__: SimpleNamespace(to_markdown=lambda: "| żółw |", ok=True),
    )
    assert run("data", "validate", "manifest", encoding="cp1250") == "| żółw |\n".encode("cp1250")


@pytest.mark.usefixtures("stubbed_reports")
def test_a_chosen_error_handler_is_kept(
    run: Callable[..., bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONIOENCODING", ":replace")
    expected = (_REPORT + "\n").encode("cp1252", "replace")
    assert run("evaluate", "model", "data", errors="replace") == expected


def test_a_name_that_is_not_text_does_not_end_the_command(
    run: Callable[..., bytes], tmp_path: Path
) -> None:
    # Python stands "\udcff" in for a byte it could not decode, and writes it back.
    root = str(tmp_path / "a\udcff")
    assert b"\xff" in run("data", "list", "--root", root, errors="surrogateescape")


@pytest.mark.usefixtures("stubbed_reports")
def test_a_terminal_that_lacks_a_letter_shows_a_question_mark(run: Callable[..., bytes]) -> None:
    # Windows reports NUL as a terminal with the older encoding.
    shown = run("evaluate", "model", "data", stream=_Terminal).decode("cp1252")
    assert "Raport" in shown
    assert "?ó?w" in shown


def test_a_stream_is_switched_only_when_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    for stream, before, after in (
        (io.TextIOWrapper(io.BytesIO(), encoding="cp1250"), "cp1250", "utf-8"),
        (io.TextIOWrapper(io.BytesIO(), encoding="UTF8"), None, "UTF8"),
        (_Terminal(io.BytesIO(), encoding="cp1250"), None, "cp1250"),
    ):
        monkeypatch.setattr(sys, "stdout", stream)
        assert _context._redirect_as_utf8() == before
        assert stream.encoding == after


def test_a_text_only_stream_gets_the_report(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_context, "_console", _plain_console())
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        assert _context._redirect_as_utf8() is None
        _context._print_report("| ż | [name] |")
    assert "| ż | [name] |" in captured.getvalue()


def test_no_output_stream_at_all_is_fine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    assert _context._redirect_as_utf8() is None
    _context._print_report(_REPORT)
