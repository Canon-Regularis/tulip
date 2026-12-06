"""Every shipped leaderboard suite resolves: configs, datasets, features, models.

These suites are wired by hand in YAML, so a typo (a renamed feature, a dropped
dataset) would only surface at run time, and the real-text suite cannot run
without a manually-acquired corpus. This test validates the wiring statically:
each suite loads, every referenced config loads, and every dataset, feature,
and model name it names is registered.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tulip.config import load_experiment_config
from tulip.data.registry import DATASETS
from tulip.evaluation.leaderboard import load_suite
from tulip.features.registries import AUDIO_FEATURES, TEXT_FEATURES
from tulip.models.registry import MODELS

_BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"

#: Every top-level suite YAML shipped under ``benchmarks/``.
_SUITES = sorted(_BENCHMARKS.glob("*suite*.yaml"))


def test_suite_files_are_discovered() -> None:
    # Guard against the glob silently matching nothing (e.g. a moved directory).
    names = {path.name for path in _SUITES}
    assert {"suite.yaml", "real_text_suite.yaml"} <= names


@pytest.mark.parametrize("suite_path", _SUITES, ids=lambda path: path.stem)
def test_suite_wiring_resolves(suite_path: Path) -> None:
    suite = load_suite(suite_path)
    assert suite.configs, f"{suite_path.name} lists no configs"

    for model_name in suite.models:
        MODELS.get(model_name)  # raises UnknownComponentError if unregistered

    for config_path in suite.configs:
        config = load_experiment_config(config_path)
        for dataset in config.data.datasets:
            DATASETS.get(dataset.name)
        registry = AUDIO_FEATURES if config.task.value == "audio" else TEXT_FEATURES
        for feature in config.features:
            registry.get(feature.name)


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
