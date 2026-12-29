"""Grouped, stratified K-fold cross-validation with multi-seed aggregation.

A single train/test split gives one number with no error bar. On the small,
single-locality corpora tulip targets, that number swings with the split.
Cross-validation replaces it with a mean and the range the score moves in.

The folds are speaker-disjoint and label-stratified, the same discipline as the
main split (:mod:`tulip.data.splitting`): a speaker never appears in both the
training and test side of a fold, so a fold cannot reward speaker
re-identification. The folding itself reuses scikit-learn's
:class:`~sklearn.model_selection.StratifiedGroupKFold` rather than
reimplementing it.

Run it over several seeds to average out the fold assignment. Every metric is
summarised by its mean, standard deviation, and the range holding the middle 95%
of all ``k * len(seeds)`` fold runs. That range says how far one split's score can
land from another's. It is not a confidence interval for the mean, because the
folds share training data and so are not independent. Everything is seeded, so a
report is reproducible.

Several models can be compared on the same folds
(:func:`cross_validate_models`), so a difference between them is not a difference
between their splits.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from tulip._serialize import round_floats, write_sorted_json
from tulip.config.schemas import ComponentConfig
from tulip.core.exceptions import ConfigurationError, DataError
from tulip.evaluation._format import format_metric, markdown_table
from tulip.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from tulip.config.schemas import ExperimentConfig
    from tulip.core.types import Sample
    from tulip.labels.taxonomy import LabelLevel

__all__ = [
    "CVComparison",
    "CVConfig",
    "CVFoldResult",
    "CVReport",
    "MetricSummary",
    "cross_validate_models",
    "grouped_stratified_kfold",
    "run_cross_validation",
]

_logger = get_logger(__name__)

#: Metrics summarised in a CV report, read from each fold's EvaluationReport.
_METRICS = ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted")

#: Digits kept in the JSON artifact, matching the other committed aggregates.
CROSSVAL_FLOAT_DIGITS = 6


class CVConfig(BaseModel):
    """How to cross-validate: fold count, seeds, and the grouping key.

    Owned by this module, not layered onto the frozen ``ExperimentConfig``: it is
    an evaluation protocol, not part of a single experiment declaration.
    """

    model_config = ConfigDict(frozen=True)

    k: int = Field(default=5, ge=2)
    seeds: tuple[int, ...] = Field(default=(0,), min_length=1)
    group_by: str = "speaker_id"

    @property
    def n_runs(self) -> int:
        """Total fold runs: ``k`` folds for each seed."""
        return self.k * len(self.seeds)


class CVFoldResult(BaseModel):
    """One fold's metrics for one seed."""

    model_config = ConfigDict(frozen=True)

    seed: int
    fold: int
    n_train: int = Field(ge=0)
    n_test: int = Field(ge=1)
    accuracy: float = Field(ge=0.0, le=1.0)
    balanced_accuracy: float = Field(ge=0.0, le=1.0)
    f1_macro: float = Field(ge=0.0, le=1.0)
    f1_weighted: float = Field(ge=0.0, le=1.0)


class MetricSummary(BaseModel):
    """A metric aggregated across all fold runs.

    ``low`` and ``high`` bound the middle 95% of the fold scores.
    """

    model_config = ConfigDict(frozen=True)

    metric: str
    mean: float = Field(ge=0.0, le=1.0)
    std: float = Field(ge=0.0)
    low: float = Field(ge=0.0, le=1.0)
    high: float = Field(ge=0.0, le=1.0)


class CVReport(BaseModel):
    """Cross-validation summary for one model on one dataset."""

    model_config = ConfigDict(frozen=True)

    model: str
    target: str
    k: int = Field(ge=2)
    seeds: tuple[int, ...]
    metrics: tuple[MetricSummary, ...]
    folds: tuple[CVFoldResult, ...]

    def summary(self, metric: str = "f1_macro") -> MetricSummary:
        """Return the aggregate for one metric.

        Raises:
            KeyError: if ``metric`` was not summarised.
        """
        for entry in self.metrics:
            if entry.metric == metric:
                return entry
        raise KeyError(metric)

    def to_markdown(self) -> str:
        """Render the report as a markdown metrics table (mean and 95% range)."""
        rows = [
            (
                entry.metric,
                format_metric(entry.mean),
                format_metric(entry.std),
                f"[{format_metric(entry.low)}, {format_metric(entry.high)}]",
            )
            for entry in self.metrics
        ]
        title = (
            f"# Cross-validation - {self.model} ({self.target})\n\n"
            f"{self.k}-fold, seeds {list(self.seeds)}, {len(self.folds)} runs"
        )
        return f"{title}\n\n{markdown_table(('Metric', 'Mean', 'Std', '95% range'), rows)}"


class CVComparison(BaseModel):
    """Several models cross-validated on the same folds, best mean macro-F1 first."""

    model_config = ConfigDict(frozen=True)

    experiment: str
    target: str
    k: int = Field(ge=2)
    seeds: tuple[int, ...]
    models: tuple[CVReport, ...] = Field(min_length=1)

    def save(self, path: Path | str) -> None:
        """Write the comparison as rounded, sorted JSON (aggregates only).

        The protocol is written once, with the number of fold runs behind each
        model's figures.
        """
        shared = {"k", "seeds", "target"}
        payload: dict[str, Any] = self.model_dump(mode="json", exclude={"models"})
        payload["n_runs"] = self.k * len(self.seeds)
        payload["models"] = [
            report.model_dump(mode="json", exclude=shared) for report in self.models
        ]
        write_sorted_json(Path(path), round_floats(payload, CROSSVAL_FLOAT_DIGITS))


def grouped_stratified_kfold(
    samples: Sequence[Sample],
    *,
    k: int,
    seed: int,
    target: LabelLevel,
    group_by: str = "speaker_id",
) -> Iterator[tuple[list[Sample], list[Sample]]]:
    """Yield ``k`` speaker-disjoint, label-stratified ``(train, test)`` folds.

    Samples without a label at ``target`` are dropped. Grouping is by
    ``group_by`` (default ``speaker_id``); a sample missing that key is its own
    group, so it can never leak across a fold boundary.

    Args:
        samples: The samples to fold.
        k: Number of folds.
        seed: Seed for the fold assignment.
        target: Label level to stratify on.
        group_by: Sample attribute that groups rows (kept together in a fold).

    Yields:
        ``(train_samples, test_samples)`` for each fold, in fold order.

    Raises:
        DataError: if fewer than ``k`` labelled samples or distinct groups exist.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    labelled = [s for s in samples if s.labels.at_level(target) is not None]
    if len(labelled) < k:
        raise DataError(f"need at least k={k} labelled samples for CV, got {len(labelled)}")
    labels = [str(s.labels.at_level(target)) for s in labelled]
    groups = [str(getattr(s, group_by, None) or s.id) for s in labelled]
    n_groups = len(set(groups))
    if n_groups < k:
        raise DataError(
            f"only {n_groups} distinct {group_by!r} group(s); a {k}-fold "
            "speaker-disjoint CV needs at least that many"
        )
    placeholder = np.zeros((len(labelled), 1))
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for train_index, test_index in splitter.split(placeholder, labels, groups):
        yield [labelled[i] for i in train_index], [labelled[i] for i in test_index]


def run_cross_validation(config: ExperimentConfig, cv: CVConfig, *, n_jobs: int = 1) -> CVReport:
    """Cross-validate the experiment's model and aggregate the fold metrics.

    Loads and prepares the corpus once (load, clean, deduplicate), then for every
    seed folds it, trains a fresh classifier per fold, and evaluates on the held
    out fold. Deduplication runs before folding, so near-duplicates cannot
    straddle a fold.

    Args:
        config: The experiment declaration (data, features, model, target).
        cv: The cross-validation protocol.
        n_jobs: Fold runs to execute in parallel. ``1`` runs in-process and
            sequentially (the default). Above 1 (or ``-1`` for all cores) runs
            folds in separate processes via joblib; because each fold's fit
            re-seeds its own process, the aggregated report is identical to the
            sequential run.

    Returns:
        A :class:`CVReport` with per-metric aggregates and per-fold results.

    Raises:
        DataError: if the corpus cannot be folded (see
            :func:`grouped_stratified_kfold`).
    """
    return cross_validate_models(config, cv, n_jobs=n_jobs).models[0]


def cross_validate_models(
    config: ExperimentConfig,
    cv: CVConfig,
    models: Sequence[ComponentConfig | str] | None = None,
    *,
    n_jobs: int = 1,
) -> CVComparison:
    """Cross-validate several models on the same folds of one corpus.

    The corpus is loaded and folded once, so every model trains and is scored on
    exactly the same samples in each run.

    Args:
        config: The experiment declaration. Its features apply to every model.
        cv: The cross-validation protocol.
        models: The competitors (registry names or component configs). A name that
            is the config's own model keeps the config's parameters. Defaults to
            the config's model alone.
        n_jobs: Fold runs to execute in parallel, as in
            :func:`run_cross_validation`.

    Returns:
        A :class:`CVComparison`, best mean macro-F1 first.

    Raises:
        ConfigurationError: if ``models`` is empty or names a model twice.
        DataError: if the corpus cannot be folded.
        UnknownComponentError: if a model is not registered.
    """
    from joblib import Parallel, delayed

    from tulip.data.builder import DatasetBuilder

    # Checked before any training, so a typo cannot waste the runs ahead of it.
    entries = _competitors(config, models)
    samples = DatasetBuilder(config.data).load_samples()
    folds = [
        (seed, fold, train, test)
        for seed in cv.seeds
        for fold, (train, test) in enumerate(
            grouped_stratified_kfold(
                samples, k=cv.k, seed=seed, target=config.target, group_by=cv.group_by
            )
        )
    ]
    # Every (model, seed, fold) unit is dispatched together; joblib preserves this
    # order, so the aggregate is deterministic.
    results: list[CVFoldResult] = Parallel(n_jobs=n_jobs)(
        delayed(_run_one_fold)(
            config.model_copy(update={"model": entry, "seed": seed}), seed, fold, train, test
        )
        for entry in entries
        for seed, fold, train, test in folds
    )
    reports = []
    for index, entry in enumerate(entries):
        own = results[index * len(folds) : (index + 1) * len(folds)]
        reports.append(
            CVReport(
                model=entry.name,
                target=config.target.value,
                k=cv.k,
                seeds=cv.seeds,
                metrics=tuple(_summarise(metric, own) for metric in _METRICS),
                folds=tuple(own),
            )
        )
        _logger.info(
            "cross-validation %r: %d runs (%d-fold x %d seeds)",
            entry.name,
            len(own),
            cv.k,
            len(cv.seeds),
        )
    reports.sort(key=lambda report: (-report.summary("f1_macro").mean, report.model))
    return CVComparison(
        experiment=config.name,
        target=config.target.value,
        k=cv.k,
        seeds=cv.seeds,
        models=tuple(reports),
    )


def _competitors(
    config: ExperimentConfig, models: Sequence[ComponentConfig | str] | None
) -> list[ComponentConfig]:
    """Resolve the models to compare, refusing an unknown or repeated one."""
    from tulip.models import MODELS

    own = MODELS.get(config.model.name)
    entries = [
        (config.model if MODELS.get(entry) is own else ComponentConfig(name=entry))
        if isinstance(entry, str)
        else entry
        for entry in (models if models is not None else [config.model])
    ]
    if not entries:
        raise ConfigurationError("cross-validation needs at least one model")
    components = [MODELS.get(entry.name) for entry in entries]
    if len({id(component) for component in components}) != len(components):
        raise ConfigurationError(
            f"each model can be compared once; got {[entry.name for entry in entries]}"
        )
    return entries


def _run_one_fold(
    config: ExperimentConfig,
    seed: int,
    fold: int,
    train: Sequence[Sample],
    test: Sequence[Sample],
) -> CVFoldResult:
    """Train and evaluate one fold (a parallel unit).

    A module-level function so joblib's process backend can pickle it. ``config``
    already carries the model and the fold's ``seed``, so a fold's result is
    independent of which process runs it.
    """
    from tulip.pipeline.experiment import build_classifier, evaluate_samples

    classifier = build_classifier(config)
    classifier.fit(train)
    report = evaluate_samples(classifier, test, name=f"seed{seed}-fold{fold}")
    return CVFoldResult(
        seed=seed,
        fold=fold,
        n_train=len(train),
        n_test=report.n_samples,
        accuracy=report.accuracy,
        balanced_accuracy=report.balanced_accuracy,
        f1_macro=report.f1_macro,
        f1_weighted=report.f1_weighted,
    )


def _summarise(metric: str, folds: Sequence[CVFoldResult]) -> MetricSummary:
    """Aggregate one metric across fold runs into its mean, std, and 95% range."""
    values = np.array([getattr(fold, metric) for fold in folds], dtype=float)
    low, high = np.percentile(values, [2.5, 97.5]) if values.size > 1 else (values[0], values[0])
    return MetricSummary(
        metric=metric,
        mean=float(values.mean()),
        std=float(values.std(ddof=1)) if values.size > 1 else 0.0,
        low=float(low),
        high=float(high),
    )
