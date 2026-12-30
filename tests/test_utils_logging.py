"""Log lines go to stderr, so a command's standard output holds only its result.

The two streams are read with ``capsys``: the test runner of the oldest supported
click mixes them.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import TYPE_CHECKING

import pytest

from conftest import make_manifest_experiment_config, write_manifest_corpus
from tulip.cli.app import app
from tulip.config import save_experiment_config
from tulip.utils.logging import configure_logging, get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _fresh_logging(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start each test without a handler, as a new process does, and undo it after."""
    from tulip.cli import _context

    logger = get_logger()
    level = logger.level
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(_context, "_state", _context._State())
    yield
    logger.setLevel(level)


def _run(*args: str) -> None:
    assert app(list(args), standalone_mode=False) in (None, 0)


def _unwrapped(log: str) -> str:
    """Undo rich's line wrapping, which depends on the length of the temporary path."""
    return " ".join(log.split())


def test_a_debug_line_stays_out_of_the_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        '{"id": "a", "text": "Ide do dom", "dialect": "silesian"}\n'
        '{"id": "b", "dialect": "silesian"}\n',
        encoding="utf-8",
    )

    _run("-v", "data", "validate", str(manifest), "--json")

    captured = capsys.readouterr()
    assert json.loads(captured.out)["n_rows"] == 2
    assert "DEBUG" in captured.err
    assert "skipping row with neither text nor audio" in _unwrapped(captured.err)


def test_a_warning_stays_out_of_the_json_without_verbose(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = write_manifest_corpus(tmp_path / "corpus", speakers=5, variants=2)
    config = make_manifest_experiment_config(corpus, tmp_path / "artifacts", training={"epochs": 9})
    config_path = tmp_path / "experiment.yaml"
    save_experiment_config(config, config_path)

    _run("learning-curve", str(config_path), "--fractions", "1.0", "--json")

    captured = capsys.readouterr()
    assert len(json.loads(captured.out)["points"]) == 1
    assert "WARNING" in captured.err
    assert "sets a training block" in _unwrapped(captured.err)


def test_configuring_twice_prints_each_line_once(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(logging.WARNING)
    configure_logging(logging.DEBUG)  # the second call still sets the level

    get_logger("tests").debug("one line")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("one line") == 1


def test_the_fallback_without_rich_writes_to_stderr_too(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "rich.logging", None)  # makes the import fail
    configure_logging(logging.WARNING)

    get_logger("tests").warning("one line")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "WARNING tulip.tests: one line" in captured.err
