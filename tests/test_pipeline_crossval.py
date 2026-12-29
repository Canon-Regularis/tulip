"""Tests for grouped stratified K-fold cross-validation (tulip.pipeline.crossval)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from conftest import (
    make_manifest_experiment_config,
    make_samples,
    write_manifest_corpus,
    write_noisy_corpus,
)
from tulip.config.schemas import ComponentConfig
from tulip.core.exceptions import ConfigurationError, DataError, UnknownComponentError
from tulip.labels.taxonomy import LabelLevel
from tulip.pipeline import (
    CVConfig,
    cross_validate_models,
    crossval,
    grouped_stratified_kfold,
    run_cross_validation,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tulip.config import ExperimentConfig


class TestFolds:
    def test_folds_are_speaker_disjoint_and_cover_every_sample(self) -> None:
        samples = make_samples(repeats=6)
        folds = list(grouped_stratified_kfold(samples, k=3, seed=0, target=LabelLevel.DIALECT))
        assert len(folds) == 3
        test_ids: set[str] = set()
        for train, test in folds:
            train_speakers = {s.speaker_id for s in train}
            test_speakers = {s.speaker_id for s in test}
            assert train_speakers.isdisjoint(test_speakers)
            test_ids |= {s.id for s in test}
        # Every labelled (dialect-carrying) sample appears in exactly one test fold.
        labelled = [s for s in samples if s.labels.dialect is not None]
        assert test_ids == {s.id for s in labelled}

    def test_too_few_groups_raises(self) -> None:
        with pytest.raises(DataError, match="distinct"):
            list(
                grouped_stratified_kfold(
                    make_samples(repeats=2), k=20, seed=0, target=LabelLevel.DIALECT
                )
            )


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    corpus = write_manifest_corpus(tmp_path / "corpus", speakers=6, variants=3)
    return make_manifest_experiment_config(corpus, tmp_path / "artifacts", name="cv")


class TestRunCrossValidation:
    def test_report_shape_and_bounds(self, config: ExperimentConfig) -> None:
        report = run_cross_validation(config, CVConfig(k=3))
        assert len(report.folds) == 3
        assert {m.metric for m in report.metrics} == {
            "accuracy",
            "balanced_accuracy",
            "f1_macro",
            "f1_weighted",
        }
        f1 = report.summary("f1_macro")
        assert 0.0 <= f1.low <= f1.mean <= f1.high <= 1.0

    def test_multi_seed_multiplies_the_runs(self, config: ExperimentConfig) -> None:
        report = run_cross_validation(config, CVConfig(k=3, seeds=(0, 1)))
        assert len(report.folds) == 6
        assert {f.seed for f in report.folds} == {0, 1}

    def test_is_deterministic(self, config: ExperimentConfig) -> None:
        a = run_cross_validation(config, CVConfig(k=3, seeds=(0,)))
        b = run_cross_validation(config, CVConfig(k=3, seeds=(0,)))
        assert a.summary("f1_macro").mean == b.summary("f1_macro").mean

    def test_parallel_matches_sequential(self, config: ExperimentConfig) -> None:
        # Each fold re-seeds its own process, so process-parallel folds produce a
        # report identical to the sequential run (CVFoldResult carries no timing).
        cv = CVConfig(k=3, seeds=(0, 1))
        sequential = run_cross_validation(config, cv, n_jobs=1)
        parallel = run_cross_validation(config, cv, n_jobs=2)
        assert sequential.model_dump() == parallel.model_dump()

    def test_markdown_renders(self, config: ExperimentConfig) -> None:
        report = run_cross_validation(config, CVConfig(k=3))
        markdown = report.to_markdown()
        assert "Cross-validation" in markdown and "95% range" in markdown


class TestCompareModels:
    def test_models_share_the_folds_and_the_best_comes_first(
        self, config: ExperimentConfig
    ) -> None:
        cv = CVConfig(k=3, seeds=(0, 1))
        # Neither the given order nor the alphabet puts the better model first.
        comparison = cross_validate_models(config, cv, ["majority", "naive_bayes"])
        assert [report.model for report in comparison.models] == ["naive_bayes", "majority"]
        best, floor = comparison.models
        assert best.summary().mean > floor.summary().mean
        runs = [(fold.seed, fold.fold, fold.n_train, fold.n_test) for fold in best.folds]
        assert runs == [(f.seed, f.fold, f.n_train, f.n_test) for f in floor.folds]
        # Alone or in company, a model gets the same report.
        alone = config.model_copy(update={"model": ComponentConfig(name="naive_bayes")})
        assert best == run_cross_validation(alone, cv)

    def test_each_run_seeds_the_model_with_its_fold_seed(
        self, config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run, seen = crossval._run_one_fold, []

        def spy(candidate: ExperimentConfig, seed: int, *rest: Any) -> crossval.CVFoldResult:
            seen.append((candidate.model.name, candidate.seed, seed))
            return run(candidate, seed, *rest)

        monkeypatch.setattr(crossval, "_run_one_fold", spy)
        cross_validate_models(config, CVConfig(k=2, seeds=(3, 8)), ["majority"])
        assert seen == [("majority", seed, seed) for seed in (3, 3, 8, 8)]

    def test_parallel_matches_sequential(self, config: ExperimentConfig) -> None:
        cv = CVConfig(k=3)
        models = ["majority", "logistic_regression"]
        one, two = (cross_validate_models(config, cv, models, n_jobs=jobs) for jobs in (1, 2))
        assert one == two

    def test_a_tie_is_ordered_by_name(self, config: ExperimentConfig) -> None:
        comparison = cross_validate_models(
            config, CVConfig(k=3), ["naive_bayes", "logistic_regression"]
        )
        first, second = comparison.models
        assert first.summary().mean == second.summary().mean
        assert (first.model, second.model) == ("logistic_regression", "naive_bayes")

    def test_the_configs_own_model_keeps_its_parameters(self, tmp_path: Path) -> None:
        # A fit weak enough to score differently from the default parameters.
        weak = ComponentConfig(name="logistic_regression", params={"C": 1e-3})
        config = make_manifest_experiment_config(
            write_noisy_corpus(tmp_path / "corpus"), tmp_path / "artifacts", model=weak
        )
        expected = run_cross_validation(config, CVConfig(k=3)).folds
        for spelling in ("logistic_regression", "Logistic-Regression"):
            (named,) = cross_validate_models(config, CVConfig(k=3), [spelling]).models
            assert named.model == "logistic_regression"
            assert named.folds == expected
        (default,) = cross_validate_models(
            config, CVConfig(k=3), [ComponentConfig(name="logistic_regression")]
        ).models
        assert default.folds != expected

    def test_a_bad_list_is_refused_before_any_training(
        self, config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def never(*args: object, **kwargs: object) -> None:
            raise AssertionError("trained before checking the models")

        monkeypatch.setattr("tulip.pipeline.crossval._run_one_fold", never)
        cv = CVConfig(k=3)
        with pytest.raises(UnknownComponentError, match="logistic_regresion"):
            cross_validate_models(config, cv, ["majority", "logistic_regresion"])
        with pytest.raises(ConfigurationError, match="compared once"):
            cross_validate_models(config, cv, ["majority", "Majority"])
        with pytest.raises(ConfigurationError, match="at least one model"):
            cross_validate_models(config, cv, [])

    def test_the_saved_file_states_the_protocol_once(
        self, config: ExperimentConfig, tmp_path: Path
    ) -> None:
        comparison = cross_validate_models(config, CVConfig(k=3, seeds=(0, 1)), ["majority"])
        comparison.save(tmp_path / "crossval.json")
        saved = json.loads((tmp_path / "crossval.json").read_text(encoding="utf-8"))
        (model,) = saved.pop("models")
        assert saved == {
            "experiment": "cv",
            "k": 3,
            "n_runs": 6,
            "seeds": [0, 1],
            "target": "dialect",
        }
        assert set(model) == {"model", "metrics", "folds"}
        assert len(model["folds"]) == 6
        mean = comparison.models[0].summary().mean
        (f1,) = (entry for entry in model["metrics"] if entry["metric"] == "f1_macro")
        assert f1["mean"] == round(mean, 6) != mean


class TestConfig:
    def test_k_floor(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            CVConfig(k=1)

    def test_n_runs(self) -> None:
        assert CVConfig(k=5, seeds=(0, 1, 2)).n_runs == 15
