"""Every shipped leaderboard suite resolves: configs, datasets, features, models.

These suites are wired by hand in YAML, so a typo (a renamed feature, a dropped
dataset) would only surface at run time, and the real-text suite cannot run
without a manually-acquired corpus. This test validates the wiring statically:
each suite loads, every referenced config loads, and every dataset, feature,
and model name it names is registered. A tracked suite is checked track by track,
and each config must share its track's input modality.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tulip.config import ExperimentConfig, load_experiment_config
from tulip.data.registry import DATASETS
from tulip.evaluation.leaderboard import LeaderboardSuite, load_suite
from tulip.evaluation.tracks import load_tracked_suite
from tulip.features.registries import AUDIO_FEATURES, TEXT_FEATURES
from tulip.models.registry import MODELS
from tulip.utils.io import read_yaml

_BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"

#: Every top-level suite YAML shipped under ``benchmarks/``.
_SUITES = sorted(_BENCHMARKS.glob("*suite*.yaml"))


def test_suite_files_are_discovered() -> None:
    # Guard against the glob silently matching nothing (e.g. a moved directory).
    names = {path.name for path in _SUITES}
    assert {
        "suite.yaml",
        "real_text_suite.yaml",
        "tracked_suite.yaml",
        "real_tracked_suite.yaml",
        "real_text_neural_suite.yaml",
    } <= names


def _competitions(suite_path: Path) -> list[tuple[LeaderboardSuite, str | None]]:
    """Each table a suite ranks, with the modality its track requires (if any)."""
    if "tracks" in (read_yaml(suite_path) or {}):
        tracked = load_tracked_suite(suite_path)
        return [(tracked.suite_for(track), track.task.value) for track in tracked.tracks]
    return [(load_suite(suite_path), None)]


@pytest.mark.parametrize("suite_path", _SUITES, ids=lambda path: path.stem)
def test_suite_wiring_resolves(suite_path: Path) -> None:
    for suite, task in _competitions(suite_path):
        assert suite.configs, f"{suite.name} lists no configs"

        names = [entry if isinstance(entry, str) else entry.name for entry in suite.models]
        for model_name in names:
            MODELS.get(model_name)  # raises UnknownComponentError if unregistered

        for config_path in suite.configs:
            config = load_experiment_config(config_path)
            for model_name in names:
                _assert_model_reads_the_config_input(model_name, config, config_path)
            if task is not None:
                assert config.task.value == task, f"{config_path} is not a {task} config"
            for dataset in config.data.datasets:
                DATASETS.get(dataset.name)
            registry = AUDIO_FEATURES if config.task.value == "audio" else TEXT_FEATURES
            for feature in config.features:
                registry.get(feature.name)


#: Install extras whose models run a neural network on raw inputs only.
_NEURAL_EXTRAS = {"transformers", "speech"}


def _assert_model_reads_the_config_input(
    model_name: str, config: ExperimentConfig, path: Path
) -> None:
    """A suite may only pair a model with an experiment whose input it can read.

    A feature-less experiment needs a raw-input model, and a neural model needs a
    feature-less experiment: given features, it would train on the printed matrix.
    """
    metadata = MODELS.metadata(model_name)
    features = config.features
    if not features:
        assert metadata.get("raw_input"), f"{model_name} cannot read the raw input of {path}"
    if metadata.get("extra") in _NEURAL_EXTRAS:
        assert not features, f"{model_name} reads raw input, but {path} declares features"


def test_neural_configs_build_the_classical_split() -> None:
    # The neural rows are only comparable with the classical ones if both
    # experiments load the same data and split it the same way.
    for neural, classical in (
        ("real_text_neural.yaml", "real_text_char.yaml"),
        ("real_audio_neural.yaml", "real_audio_classical.yaml"),
    ):
        a = load_experiment_config(_BENCHMARKS / "configs" / neural)
        b = load_experiment_config(_BENCHMARKS / "configs" / classical)
        assert a.data == b.data, neural
        assert a.split == b.split, neural
        assert a.target == b.target, neural
        assert a.seed == b.seed, neural
        assert not a.features, neural


def test_neural_competitors_are_pinned_to_one_hub_commit() -> None:
    suites = [
        load_tracked_suite(_BENCHMARKS / "real_text_neural_suite.yaml"),
        load_tracked_suite(_BENCHMARKS / "real_tracked_suite.yaml"),
    ]
    entries = [
        entry
        for suite in suites
        for track in suite.tracks
        for entry in track.models
        if not isinstance(entry, str)
    ]
    assert {entry.name for entry in entries} == {"herbert", "wav2vec2"}
    for entry in entries:
        revision = str(entry.params.get("revision", ""))
        assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision), entry
    for config in ("real_text_neural.yaml", "real_audio_neural.yaml"):
        model = load_experiment_config(_BENCHMARKS / "configs" / config).model
        assert model.params["revision"] in {e.params["revision"] for e in entries}, config


def test_real_text_suite_targets_dialektarium_and_dgp() -> None:
    # The real-text track's whole point is the two real prose corpora; keep the
    # wiring honest so the docs' "acquire these two" instruction stays accurate.
    suite = load_suite(_BENCHMARKS / "real_text_suite.yaml")
    corpora = {
        dataset.name
        for config_path in suite.configs
        for dataset in load_experiment_config(config_path).data.datasets
    }
    assert corpora == {"dialektarium", "dgp"}


def test_real_tracked_suite_covers_all_three_modalities() -> None:
    # Text from both prose corpora, audio from dialektarium's recordings, and the
    # text the ASR bridge wrote from those recordings.
    suite = load_tracked_suite(_BENCHMARKS / "real_tracked_suite.yaml")
    corpora = {
        track.name: {
            dataset.name
            for config_path in track.configs
            for dataset in load_experiment_config(config_path).data.datasets
        }
        for track in suite.tracks
    }
    assert corpora == {
        "text": {"dialektarium", "dgp"},
        "audio": {"dialektarium"},
        "audio_neural": {"dialektarium"},
        "transcribed_speech": {"manifest"},
    }
    (transcribed,) = (track for track in suite.tracks if track.name == "transcribed_speech")
    (transcribed_config,) = transcribed.configs
    (dataset,) = load_experiment_config(transcribed_config).data.datasets
    assert dataset.params["root"] == "dialektarium-asr"


def test_tracked_suite_runs_offline_on_synthetic_corpora() -> None:
    suite = load_tracked_suite(_BENCHMARKS / "tracked_suite.yaml")
    assert [(track.name, track.task.value) for track in suite.tracks] == [
        ("text", "text"),
        ("audio", "audio"),
    ]
    corpora = {
        dataset.name
        for track in suite.tracks
        for config_path in track.configs
        for dataset in load_experiment_config(config_path).data.datasets
    }
    assert corpora == {"synthetic", "synthetic_audio"}
    assert suite.caption is not None and "Synthetic fixture" in suite.caption


# ------------------------------------------- the family track's standard negatives

_FAMILY_CONFIG = _BENCHMARKS / "configs" / "real_family_char.yaml"


def test_family_config_uses_the_unlabelled_corpora_as_negatives() -> None:
    config = load_experiment_config(_FAMILY_CONFIG)

    assert config.target.value == "family"
    assert [spec.name for spec in config.data.datasets] == [
        "dialektarium",
        "dgp",
        "nkjp",
        "common_voice_pl",
        "bigos",
    ]
    for spec in config.data.datasets:
        assert spec.name in DATASETS


def _write_family_corpora(root: Path) -> None:
    """Tiny stand-ins for the five corpora, in each one's own layout."""
    import csv

    def manifest(name: str, header: list[str], rows: list[list[str]]) -> None:
        folder = root / name
        folder.mkdir(parents=True)
        with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def lines(prefix: str, label: str, speakers: int = 6, each: int = 3) -> list[list[str]]:
        return [
            [
                f"{prefix}-{s}-{i}",
                f"{prefix} mówca {s} zdanie numer {i} {label} tekst",
                f"{prefix}-spk{s}",
                label,
            ]
            for s in range(speakers)
            for i in range(each)
        ]

    manifest(
        "dialektarium",
        ["id", "text", "speaker_id", "dialect"],
        lines("dk-po", "podhale") + lines("dk-si", "silesia"),
    )
    manifest("dgp", ["id", "text", "speaker_id", "dialect"], lines("dgp", "kurpie"))
    manifest("nkjp", ["id", "text", "speaker_id"], [row[:3] for row in lines("nkjp", "")])
    manifest(
        "bigos",
        ["id", "text", "speaker_id", "subset"],
        [[*row[:3], "sub-a"] for row in lines("bigos", "")],
    )
    cv = root / "common_voice_pl"
    cv.mkdir()
    cv_rows = ["client_id\tpath\tsentence"] + [
        f"{row[2]}\t{row[0]}.mp3\t{row[1]}" for row in lines("cv", "")
    ]
    (cv / "validated.tsv").write_text("\n".join(cv_rows) + "\n", encoding="utf-8")


def test_family_config_prepares_once_the_corpora_exist(tmp_path: Path) -> None:
    from tulip.data import DatasetBuilder

    _write_family_corpora(tmp_path)
    config = load_experiment_config(_FAMILY_CONFIG)
    data = config.data.model_copy(update={"root": tmp_path})

    splits = DatasetBuilder(data).build(config.split, target=config.target)

    every = [*splits.train, *splits.validation, *splits.test]
    assert all(part for part in (splits.train, splits.validation, splits.test))
    families = {sample.labels.family for sample in every}
    assert families == {"lesser_polish", "silesian", "masovian", "standard"}
    standard_sources = {s.source for s in every if s.labels.family == "standard"}
    assert standard_sources == {"nkjp", "common_voice_pl", "bigos"}
    train_speakers = {s.speaker_id for s in splits.train}
    held_out = {s.speaker_id for s in [*splits.validation, *splits.test]}
    assert not train_speakers & held_out


# ------------------------------------------------- the CI determinism gate


def test_ci_repro_job_regenerates_the_tracked_suite_with_the_audio_extra() -> None:
    import yaml

    workflow = yaml.safe_load(
        (_BENCHMARKS.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["repro"]["steps"]
    commands = "\n".join(str(step.get("run", "")) for step in steps)
    assert "uv sync --locked --extra audio" in commands
    assert commands.count("tulip leaderboard benchmarks/tracked_suite.yaml --tracks") == 2
    assert "diff -r -x leaderboard.json" in commands


# ------------------------------------------------- the committed tracked board

_TRACKED_BOARD = _BENCHMARKS / "results" / "synthetic-tracked"


def test_the_committed_tracked_board_has_a_full_board_per_track() -> None:
    committed = sorted(
        path.relative_to(_TRACKED_BOARD).as_posix()
        for path in _TRACKED_BOARD.rglob("*")
        if path.is_file() and path.name != "leaderboard.json"
    )
    assert committed == [
        "audio/leaderboard.md",
        "audio/provenance.json",
        "audio/significance-synthetic-audio-baseline.json",
        "audio/significance-synthetic-audio-baseline.md",
        "leaderboard-tracks.md",
        "text/leaderboard.md",
        "text/provenance.json",
        "text/significance-synthetic-char-baseline.json",
        "text/significance-synthetic-char-baseline.md",
    ]


def test_the_committed_tracked_board_is_labelled_synthetic() -> None:
    combined = (_TRACKED_BOARD / "leaderboard-tracks.md").read_text(encoding="utf-8")
    assert sum(line.startswith("# ") for line in combined.splitlines()) == 1
    for track in ("text", "audio"):
        board = (_TRACKED_BOARD / track / "leaderboard.md").read_text(encoding="utf-8")
        assert board.startswith("**Synthetic fixture, not real dialect accuracy.**")


def test_a_committed_track_feeds_the_benchmark_report() -> None:
    from tulip.evaluation.benchmark_report import benchmark_report

    report = benchmark_report(_TRACKED_BOARD / "audio", synthetic=True)
    assert sum(line.startswith("# ") for line in report.splitlines()) == 1
    assert "### synthetic-audio-baseline" in report
    assert "linear_svm" in report
