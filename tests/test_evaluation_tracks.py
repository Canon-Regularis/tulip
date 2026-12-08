"""Tests for tulip.evaluation.tracks (multi-track leaderboards)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from tulip.core.exceptions import ConfigurationError
from tulip.core.types import TaskType
from tulip.evaluation.benchmark import BenchmarkResult
from tulip.evaluation.leaderboard import (
    LEADERBOARD_JSON,
    LEADERBOARD_MD,
    PROVENANCE_JSON,
    LeaderboardSuite,
)
from tulip.evaluation.metrics import compute_metrics
from tulip.evaluation.tracks import (
    TRACKS_MD,
    Track,
    TrackedSuite,
    TrackResult,
    load_tracked_suite,
    render_tracked_markdown,
    write_tracked_leaderboard,
)

if TYPE_CHECKING:
    from pathlib import Path

_CONFIG_YAML = """\
name: {name}
seed: 7
task: text
target: dialect
data:
  root: data/raw
  datasets:
    - name: synthetic
features:
  - name: char_tfidf
model:
  name: logistic_regression
output_dir: {output_dir}
"""


def _tracked_suite_yaml(name: str, config_path: Path, model: str) -> str:
    return (
        f"name: {name}\n"
        "tracks:\n"
        "  - name: text\n"
        "    task: text\n"
        f"    configs: [{config_path.as_posix()}]\n"
        f"    models: [{model}]\n"
    )


def _result(experiment: str, model: str, errors: int) -> BenchmarkResult:
    y_true = ["a", "a", "a", "a", "b", "b", "b", "b"]
    y_pred = list(y_true)
    for index in range(errors):
        y_pred[index] = "b" if y_true[index] == "a" else "a"
    report = compute_metrics(y_true, y_pred)
    return BenchmarkResult(experiment=experiment, model=model, reports={"test": report}, n_train=50)


def _track_results() -> list[TrackResult]:
    text = Track(name="text", task=TaskType.TEXT, configs=[], models=["logistic_regression"])
    audio = Track(name="audio", task=TaskType.AUDIO, configs=[], models=["wav2vec2"])
    return [
        TrackResult(track=text, results=(_result("e-text", "logistic_regression", 0),)),
        TrackResult(track=audio, results=(_result("e-audio", "wav2vec2", 2),)),
    ]


# --------------------------------------------------------------- validation


def test_tracked_suite_requires_at_least_one_track() -> None:
    with pytest.raises(ValidationError):
        TrackedSuite(name="empty", tracks=[])


def test_tracked_suite_rejects_duplicate_track_names() -> None:
    # A duplicate name would overwrite one track's per-track dump with another's.
    text_a = Track(name="text", task=TaskType.TEXT, configs=[])
    text_b = Track(name="text", task=TaskType.TEXT, configs=[])
    with pytest.raises(ValidationError, match="unique"):
        TrackedSuite(name="dupes", tracks=[text_a, text_b])


def test_track_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Track.model_validate({"name": "text", "task": "text", "configs": [], "bogus": 1})


def test_track_as_suite_preserves_fields() -> None:
    track = Track(
        name="text",
        task=TaskType.TEXT,
        configs=[],
        models=["naive_bayes"],
        calibration_bins=10,
    )
    suite = track.as_suite()
    assert isinstance(suite, LeaderboardSuite)
    assert suite.name == "text"
    assert suite.models == ["naive_bayes"]
    assert suite.calibration_bins == 10


# --------------------------------------------------------------- render / write


def test_render_has_a_section_per_track_and_is_deterministic() -> None:
    track_results = _track_results()
    markdown = render_tracked_markdown(track_results, name="demo")
    assert "# Leaderboard: demo" in markdown
    assert "## Track: text (text)" in markdown
    assert "## Track: audio (audio)" in markdown
    assert markdown.index("Track: text") < markdown.index("Track: audio")  # declared order
    assert render_tracked_markdown(track_results, name="demo") == markdown


def test_write_emits_combined_markdown_and_a_full_board_per_track(tmp_path: Path) -> None:
    suite = TrackedSuite(
        name="demo",
        tracks=[tr.track for tr in _track_results()],
    )
    write_tracked_leaderboard(_track_results(), tmp_path, suite=suite)
    assert (tmp_path / TRACKS_MD).is_file()
    for track in ("text", "audio"):
        for artifact in (LEADERBOARD_MD, LEADERBOARD_JSON, PROVENANCE_JSON):
            assert (tmp_path / track / artifact).is_file(), f"{track}/{artifact}"


def test_each_track_records_its_board_and_track_in_provenance(tmp_path: Path) -> None:
    suite = TrackedSuite(name="demo", tracks=[tr.track for tr in _track_results()])
    write_tracked_leaderboard(_track_results(), tmp_path, suite=suite)
    for track in ("text", "audio"):
        provenance = json.loads((tmp_path / track / PROVENANCE_JSON).read_text(encoding="utf-8"))
        assert provenance["suite"] == f"demo/{track}"


def test_a_track_board_ranks_only_that_track(tmp_path: Path) -> None:
    suite = TrackedSuite(name="demo", tracks=[tr.track for tr in _track_results()])
    write_tracked_leaderboard(_track_results(), tmp_path, suite=suite)
    text_board = (tmp_path / "text" / LEADERBOARD_MD).read_text(encoding="utf-8")
    assert "e-text" in text_board
    assert "e-audio" not in text_board


def test_the_caption_heads_the_combined_and_every_track_board(tmp_path: Path) -> None:
    suite = TrackedSuite(
        name="demo",
        tracks=[tr.track for tr in _track_results()],
        caption="**Synthetic fixture.**",
    )
    write_tracked_leaderboard(_track_results(), tmp_path, suite=suite)
    combined = (tmp_path / TRACKS_MD).read_text(encoding="utf-8")
    assert combined.startswith("# Leaderboard: demo\n\n**Synthetic fixture.**\n\n## Track:")
    for track in ("text", "audio"):
        board = (tmp_path / track / LEADERBOARD_MD).read_text(encoding="utf-8")
        assert board.startswith("**Synthetic fixture.**")


def test_without_a_caption_the_combined_board_is_unchanged() -> None:
    markdown = render_tracked_markdown(_track_results(), name="demo")
    assert markdown.startswith("# Leaderboard: demo\n\n## Track: text")


def test_the_written_board_is_byte_stable(tmp_path: Path) -> None:
    suite = TrackedSuite(name="demo", tracks=[tr.track for tr in _track_results()])
    first, second = tmp_path / "a", tmp_path / "b"
    write_tracked_leaderboard(_track_results(), first, suite=suite)
    write_tracked_leaderboard(_track_results(), second, suite=suite)
    files = sorted(
        path.relative_to(first)
        for path in first.rglob("*")
        if path.is_file() and path.name != LEADERBOARD_JSON
    )
    assert len(files) == 5  # the combined ranking, then leaderboard.md + provenance per track
    for relative in files:
        assert (first / relative).read_bytes() == (second / relative).read_bytes(), relative


def test_suite_for_names_the_board_and_carries_the_caption() -> None:
    track = Track(name="audio", task=TaskType.AUDIO, configs=[], models=["majority"])
    suite = TrackedSuite(name="board", tracks=[track], caption="note")
    single = suite.suite_for(track)
    assert single.name == "board/audio"
    assert single.caption == "note"
    assert single.models == ["majority"]


def test_run_tracked_leaderboard_forwards_isolation_and_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tulip.evaluation import tracks

    calls: list[tuple[str, Path | None, int]] = []

    def fake_run(suite: LeaderboardSuite, *, output_dir: Path | None = None, n_jobs: int = 1):
        calls.append((suite.name, output_dir, n_jobs))
        return []

    monkeypatch.setattr(tracks, "run_leaderboard", fake_run)
    suite = TrackedSuite(name="board", tracks=[tr.track for tr in _track_results()])
    tracks.run_tracked_leaderboard(suite, output_dir=tmp_path, n_jobs=3)
    assert calls == [("board/text", tmp_path, 3), ("board/audio", tmp_path, 3)]


# --------------------------------------------------------------- loading


def test_load_tracked_suite_reads_a_valid_file(tmp_path: Path) -> None:
    path = tmp_path / "tracks.yaml"
    path.write_text(
        "name: t\n"
        "tracks:\n"
        "  - name: text\n"
        "    task: text\n"
        "    configs: []\n"
        "    models: [naive_bayes]\n",
        encoding="utf-8",
    )
    suite = load_tracked_suite(path)
    assert suite.name == "t"
    assert suite.tracks[0].task is TaskType.TEXT


def test_load_tracked_suite_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_tracked_suite(tmp_path / "nope.yaml")


def test_load_tracked_suite_rejects_a_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="mapping"):
        load_tracked_suite(path)


# --------------------------------------------------------------- integration


def test_run_tracked_leaderboard_over_a_real_config(tmp_path: Path) -> None:
    from tulip.evaluation.tracks import run_tracked_leaderboard

    config_path = tmp_path / "text.yaml"
    config_path.write_text(
        _CONFIG_YAML.format(name="synth-text", output_dir=(tmp_path / "artifacts").as_posix()),
        encoding="utf-8",
    )
    suite = TrackedSuite(
        name="one-track",
        tracks=[
            Track(name="text", task=TaskType.TEXT, configs=[config_path], models=["naive_bayes"])
        ],
    )
    track_results = run_tracked_leaderboard(suite)
    assert len(track_results) == 1
    assert track_results[0].track.name == "text"
    assert len(track_results[0].results) == 1
    assert track_results[0].results[0].model == "naive_bayes"


def test_cli_leaderboard_tracks(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tulip.cli.app import app

    config_path = tmp_path / "text.yaml"
    config_path.write_text(
        _CONFIG_YAML.format(name="synth-text", output_dir=(tmp_path / "artifacts").as_posix()),
        encoding="utf-8",
    )
    suite_path = tmp_path / "tracks.yaml"
    suite_path.write_text(
        _tracked_suite_yaml("cli-tracks", config_path, "naive_bayes"), encoding="utf-8"
    )
    result = CliRunner().invoke(
        app, ["leaderboard", str(suite_path), "--tracks", "--out", str(tmp_path / "out")]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "cli-tracks" / TRACKS_MD).is_file()


def _two_model_cli_suite(tmp_path: Path) -> Path:
    config_path = tmp_path / "text.yaml"
    config_path.write_text(
        _CONFIG_YAML.format(name="synth-text", output_dir=(tmp_path / "artifacts").as_posix()),
        encoding="utf-8",
    )
    suite_path = tmp_path / "tracks.yaml"
    suite_path.write_text(
        _tracked_suite_yaml("cli-tracks", config_path, "naive_bayes, logistic_regression"),
        encoding="utf-8",
    )
    return suite_path


def test_cli_leaderboard_tracks_writes_significance_per_track(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tulip.cli.app import app

    suite_path = _two_model_cli_suite(tmp_path)
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["leaderboard", str(suite_path), "--tracks", "--out", str(out), "--jobs", "1"]
    )
    assert result.exit_code == 0, result.output
    track_dir = out / "cli-tracks" / "text"
    assert (track_dir / LEADERBOARD_MD).is_file()
    assert (track_dir / PROVENANCE_JSON).is_file()
    assert (track_dir / "significance-synth-text.md").is_file()
    assert (track_dir / "significance-synth-text.json").is_file()


def test_cli_leaderboard_tracks_no_significance(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tulip.cli.app import app

    suite_path = _two_model_cli_suite(tmp_path)
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["leaderboard", str(suite_path), "--tracks", "--out", str(out), "--no-significance"]
    )
    assert result.exit_code == 0, result.output
    track_dir = out / "cli-tracks" / "text"
    assert (track_dir / LEADERBOARD_MD).is_file()
    assert not list(track_dir.glob("significance-*"))


def test_write_tracked_significance_writes_into_each_track(tmp_path: Path) -> None:
    from tulip.evaluation.tracks import run_tracked_leaderboard, write_tracked_significance

    suite = load_tracked_suite(_two_model_cli_suite(tmp_path))
    track_results = run_tracked_leaderboard(suite)
    written = write_tracked_significance(track_results, tmp_path / "board")
    assert written == {"text": ["synth-text"]}
    assert (tmp_path / "board" / "text" / "significance-synth-text.md").is_file()


def test_cli_leaderboard_tracks_forwards_jobs_and_the_significance_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from tulip.cli.app import app
    from tulip.evaluation import tracks

    seen: dict[str, object] = {}

    def fake_run(suite: TrackedSuite, *, output_dir: Path | None = None, n_jobs: int = 1):
        seen["n_jobs"] = n_jobs
        return []

    def fake_significance(results, out_dir, *, seed: int = 0):
        seen["seed"] = seed
        return {}

    monkeypatch.setattr(tracks, "run_tracked_leaderboard", fake_run)
    monkeypatch.setattr(tracks, "write_tracked_leaderboard", lambda *a, **k: None)
    monkeypatch.setattr(tracks, "write_tracked_significance", fake_significance)
    suite_path = tmp_path / "tracks.yaml"
    suite_path.write_text(
        _tracked_suite_yaml("fwd", tmp_path / "unused.yaml", "majority"), encoding="utf-8"
    )
    result = CliRunner().invoke(
        app,
        [
            "leaderboard",
            str(suite_path),
            "--tracks",
            "--jobs",
            "3",
            "--sig-seed",
            "7",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen == {"n_jobs": 3, "seed": 7}
