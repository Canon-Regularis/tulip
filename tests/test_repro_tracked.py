"""The reproducibility gate over a tracked board, whose tracks sit in subdirectories."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tulip.cli._repro import _compare_trees, reproduce_from_scratch, verify_reproduction

if TYPE_CHECKING:
    from pathlib import Path


def _board(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


_TRACKED = {
    "leaderboard-tracks.md": "# Leaderboard: b",
    "text/leaderboard.md": "| text |",
    "text/provenance.json": "{}",
    "text/leaderboard.json": "timings 1",
    "audio/leaderboard.md": "| audio |",
    "audio/provenance.json": "{}",
}


def test_identical_nested_boards_have_no_drift(tmp_path: Path) -> None:
    committed = _board(tmp_path / "committed", _TRACKED)
    fresh = _board(tmp_path / "fresh", _TRACKED)
    assert _compare_trees(committed, fresh) == []


def test_drift_in_a_track_is_named_by_its_path_in_the_board(tmp_path: Path) -> None:
    committed = _board(tmp_path / "committed", _TRACKED)
    fresh = _board(tmp_path / "fresh", {**_TRACKED, "audio/provenance.json": '{"x": 1}'})
    assert _compare_trees(committed, fresh) == [
        "audio/provenance.json: regenerated output differs from the committed artifact"
    ]


def test_a_track_file_missing_from_the_fresh_run_is_drift(tmp_path: Path) -> None:
    committed = _board(tmp_path / "committed", _TRACKED)
    fresh = _board(
        tmp_path / "fresh", {k: v for k, v in _TRACKED.items() if k != "text/leaderboard.md"}
    )
    assert _compare_trees(committed, fresh) == [
        "text/leaderboard.md: committed artifact was not regenerated"
    ]


def test_leaderboard_json_is_skipped_at_every_depth(tmp_path: Path) -> None:
    committed = _board(tmp_path / "committed", {**_TRACKED, "leaderboard.json": "a"})
    fresh = _board(
        tmp_path / "fresh",
        {**_TRACKED, "text/leaderboard.json": "timings 2", "leaderboard.json": "b"},
    )
    assert _compare_trees(committed, fresh) == []


_CONFIG_YAML = """\
name: {name}
seed: 42
task: text
target: dialect
data:
  root: data/raw
  datasets:
    - name: synthetic
      params:
        n_speakers_per_dialect: 6
        samples_per_speaker: 8
        include_standard: false
        seed: {seed}
  deduplicate: false
  min_text_chars: 10
features:
  - name: char_tfidf
model:
  name: logistic_regression
split:
  seed: 42
output_dir: {output_dir}
"""


@pytest.fixture
def tracked_and_committed(tmp_path: Path) -> tuple[Path, Path]:
    """A two-track synthetic suite and its committed board.

    Returns ``(suite_path, committed_root)``; the board is at
    ``committed_root/repro-tracked/``.
    """
    from tulip.evaluation.tracks import (
        load_tracked_suite,
        run_tracked_leaderboard,
        write_tracked_leaderboard,
        write_tracked_significance,
    )

    output_dir = (tmp_path / "artifacts").as_posix()
    paths = []
    for name, seed in (("first", 7), ("second", 11)):
        path = tmp_path / f"{name}.yaml"
        path.write_text(
            _CONFIG_YAML.format(name=name, seed=seed, output_dir=output_dir), encoding="utf-8"
        )
        paths.append(path.as_posix())
    suite_path = tmp_path / "tracked.yaml"
    suite_path.write_text(
        "name: repro-tracked\n"
        "caption: fixture\n"
        "tracks:\n"
        f"  - {{name: one, task: text, configs: [{paths[0]}], models: [naive_bayes, majority]}}\n"
        f"  - {{name: two, task: text, configs: [{paths[1]}], models: [naive_bayes, majority]}}\n",
        encoding="utf-8",
    )
    suite = load_tracked_suite(suite_path)
    track_results = run_tracked_leaderboard(suite)
    committed_root = tmp_path / "committed"
    write_tracked_leaderboard(track_results, committed_root / suite.name, suite=suite)
    write_tracked_significance(track_results, committed_root / suite.name)
    return suite_path, committed_root


@pytest.mark.slow
def test_a_tracked_board_reproduces(
    tracked_and_committed: tuple[Path, Path], tmp_path: Path
) -> None:
    suite_path, committed_root = tracked_and_committed
    assert (committed_root / "repro-tracked" / "two" / "significance-second.md").is_file()
    assert verify_reproduction(suite_path, committed_root, tmp_path / "work", tracked=True) == []


@pytest.mark.slow
def test_a_tracked_board_reproduces_from_scratch(
    tracked_and_committed: tuple[Path, Path], tmp_path: Path
) -> None:
    suite_path, committed_root = tracked_and_committed
    work = tmp_path / "scratch"
    assert reproduce_from_scratch(suite_path, committed_root, work, tracked=True) == []
    assert (work / "build").is_dir()


@pytest.mark.slow
def test_drift_inside_a_track_fails_the_gate(
    tracked_and_committed: tuple[Path, Path], tmp_path: Path
) -> None:
    suite_path, committed_root = tracked_and_committed
    tampered = committed_root / "repro-tracked" / "two" / "significance-second.json"
    tampered.write_text('{"tampered": true}', encoding="utf-8")
    drift = verify_reproduction(suite_path, committed_root, tmp_path / "work", tracked=True)
    assert drift == [
        "two/significance-second.json: regenerated output differs from the committed artifact"
    ]


def test_cli_repro_verify_reads_a_tracked_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from tulip.cli import _repro
    from tulip.cli.app import app

    seen: list[bool] = []

    def fake_verify(suite_path: Path, against: Path, work: Path, *, tracked: bool) -> list[str]:
        seen.append(tracked)
        return []

    monkeypatch.setattr(_repro, "verify_reproduction", fake_verify)
    result = CliRunner().invoke(app, ["repro", "verify", str(tmp_path / "s.yaml"), "--tracks"])
    assert result.exit_code == 0, result.output
    assert seen == [True]


def test_cli_repro_from_scratch_reads_a_tracked_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from tulip.cli import _repro
    from tulip.cli.app import app

    seen: list[bool] = []

    def fake_reproduce(suite_path: Path, against: Path, work: Path, *, tracked: bool) -> list[str]:
        seen.append(tracked)
        return []

    monkeypatch.setattr(_repro, "reproduce_from_scratch", fake_reproduce)
    result = CliRunner().invoke(
        app, ["repro", "from-scratch", str(tmp_path / "s.yaml"), "--tracks"]
    )
    assert result.exit_code == 0, result.output
    assert seen == [True]


def test_a_tracked_board_regenerates_every_artifact_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tulip.cli._repro import _TrackedBoard
    from tulip.core.types import TaskType
    from tulip.evaluation import tracks
    from tulip.evaluation.tracks import Track, TrackedSuite

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        tracks,
        "run_tracked_leaderboard",
        lambda suite, *, output_dir=None, n_jobs=1: calls.append(("run", output_dir)) or [],
    )
    monkeypatch.setattr(
        tracks,
        "write_tracked_leaderboard",
        lambda results, out_dir, *, suite, build_dir=None: calls.append(("board", build_dir)),
    )
    monkeypatch.setattr(
        tracks,
        "write_tracked_significance",
        lambda results, out_dir, *, seed=0: calls.append(("significance", out_dir)) or {},
    )
    suite = TrackedSuite(
        name="b", tracks=[Track(name="t", task=TaskType.TEXT, configs=[], models=["majority"])]
    )
    build = tmp_path / "build"
    _TrackedBoard(suite).regenerate(tmp_path / "fresh", build_dir=build)
    assert calls == [("run", build), ("board", build), ("significance", tmp_path / "fresh")]
