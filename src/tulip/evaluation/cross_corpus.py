"""Cross-corpus transfer evaluation: does the model learn dialect or channel?

A model trained and tested on one corpus can score well by keying on recording
channel, transcription style, or speaker set instead of dialect. The honest test
of generalisation is to train on some corpora and test on a different one. This
module runs two such protocols over the corpora already present in a sample set,
partitioned by :attr:`~tulip.core.types.Sample.source`.

* **Leave-one-corpus-out (LOCO).** For each corpus, train on every other corpus
  and test on the held-out one. This is the number that predicts deployment to a
  new region.
* **Transfer matrix.** Train on each corpus and test on each corpus, filling a
  full train-by-test grid. The off-diagonal cells show where a model transfers
  and where it does not; the diagonal is in-sample and optimistic.

Every score carries a bootstrap interval over the texts it was tested on, and so
does the mean across corpora. Each test corpus is resampled on its own, and models
tested on the same corpus share its resamples.

Both reuse the training and scoring machinery (``DialectClassifier``,
``collect_predictions``); the pipeline imports are lazy, matching
:mod:`tulip.evaluation.leaderboard`, so there is no import cycle. A dialect the
training corpus never saw degrades the score honestly instead of raising.
Everything is seeded, so a report is reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from tulip._intervals import (
    DEFAULT_BOOTSTRAP,
    BootstrapSpec,
    IntervalScores,
    MetricCI,
    format_interval,
    metric_draws,
    percentile_interval,
)
from tulip._serialize import round_floats, write_sorted_json
from tulip.core.exceptions import DataError
from tulip.evaluation._format import markdown_table
from tulip.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tulip.config.schemas import ExperimentConfig
    from tulip.core.types import Sample
    from tulip.evaluation.predictions import SplitPredictions

__all__ = [
    "CrossCorpusReport",
    "LocoResult",
    "TransferMatrix",
    "partition_by_source",
    "run_loco",
    "transfer_matrix",
]

_logger = get_logger(__name__)


class LocoResult(IntervalScores):
    """One held-out corpus: train on the rest, test on it."""

    held_out: str
    n_train: int = Field(ge=1)
    n_test: int = Field(ge=1)


class CrossCorpusReport(BaseModel):
    """Leave-one-corpus-out results across every corpus."""

    model_config = ConfigDict(frozen=True)

    model: str
    target: str
    bootstrap: BootstrapSpec
    #: The interval of :attr:`macro_f1`.
    mean_interval: MetricCI
    results: tuple[LocoResult, ...]

    @property
    def macro_f1(self) -> float:
        """Mean held-out macro-F1 across corpora (0.0 when empty)."""
        if not self.results:
            return 0.0
        return sum(result.f1_macro for result in self.results) / len(self.results)

    def to_markdown(self) -> str:
        """Render the LOCO results as a markdown table."""
        rows = [
            (
                result.held_out,
                str(result.n_train),
                str(result.n_test),
                format_interval(result.interval("accuracy")),
                format_interval(result.interval("f1_macro")),
            )
            for result in self.results
        ]
        title = f"# Leave-one-corpus-out - {self.model} ({self.target})"
        summary = (
            f"Mean held-out macro-F1: {format_interval(self.mean_interval)}\n\n"
            f"{self.bootstrap.describe()}"
        )
        table = markdown_table(("Held-out corpus", "Train", "Test", "Accuracy", "F1 (macro)"), rows)
        return f"{title}\n\n{summary}\n\n{table}"

    def save(self, path: Path | str) -> None:
        """Write the results and their mean as rounded, sorted JSON (aggregates only)."""
        _save_with_summary(self.model_dump(mode="json"), {"mean_f1_macro": self.macro_f1}, path)


class TransferMatrix(BaseModel):
    """A train-corpus by test-corpus grid of macro-F1 scores."""

    model_config = ConfigDict(frozen=True)

    model: str
    target: str
    sources: tuple[str, ...]
    bootstrap: BootstrapSpec
    #: ``f1[train_source][test_source]`` macro-F1.
    f1: dict[str, dict[str, float]]
    #: The interval of each macro-F1 in :attr:`f1`, under the same keys.
    f1_intervals: dict[str, dict[str, MetricCI]]
    #: The interval of :attr:`mean_off_diagonal`.
    mean_off_diagonal_interval: MetricCI

    def score(self, train_source: str, test_source: str) -> float:
        """Macro-F1 of training on ``train_source`` and testing on ``test_source``."""
        return self.f1[train_source][test_source]

    @property
    def mean_off_diagonal(self) -> float:
        """Mean transfer score across all train != test cells (0.0 if none)."""
        cells = [
            self.f1[train][test] for train in self.sources for test in self.sources if train != test
        ]
        return sum(cells) / len(cells) if cells else 0.0

    def to_markdown(self) -> str:
        """Render the matrix (rows = train corpus, columns = test corpus)."""
        headers = ("train \\ test", *self.sources)
        rows = [
            (train, *(format_interval(self.f1_intervals[train][test]) for test in self.sources))
            for train in self.sources
        ]
        title = f"# Cross-corpus transfer matrix - {self.model} ({self.target})"
        note = (
            f"Mean off-diagonal (transfer) macro-F1: "
            f"{format_interval(self.mean_off_diagonal_interval)}\n\n{self.bootstrap.describe()}"
        )
        return f"{title}\n\n{note}\n\n{markdown_table(headers, rows)}"

    def save(self, path: Path | str) -> None:
        """Write the matrix and its mean transfer score as rounded, sorted JSON."""
        payload = self.model_dump(mode="json")
        _save_with_summary(payload, {"mean_off_diagonal_f1_macro": self.mean_off_diagonal}, path)


#: Rounding for the saved transfer reports, matching the other committed aggregates.
CROSS_CORPUS_FLOAT_DIGITS = 6


def _save_with_summary(
    payload: dict[str, Any], summary: dict[str, float], path: Path | str
) -> None:
    """Write a report with its headline numbers, which are properties, alongside."""
    write_sorted_json(Path(path), round_floats({**payload, **summary}, CROSS_CORPUS_FLOAT_DIGITS))


def partition_by_source(samples: Sequence[Sample], target: str) -> dict[str, list[Sample]]:
    """Group samples that carry a ``target``-level label by their source corpus."""
    from tulip.labels.taxonomy import LabelLevel

    level = LabelLevel(target)
    by_source: dict[str, list[Sample]] = {}
    for sample in samples:
        if sample.labels.at_level(level) is not None:
            by_source.setdefault(sample.source, []).append(sample)
    return by_source


def run_loco(
    config: ExperimentConfig,
    *,
    samples: Sequence[Sample] | None = None,
    bootstrap: BootstrapSpec = DEFAULT_BOOTSTRAP,
) -> CrossCorpusReport:
    """Run leave-one-corpus-out evaluation over the sources in the data.

    Args:
        config: The experiment declaration (data, features, model, target). Its
            ``split`` is ignored; the corpus partition defines the folds.
        samples: Pre-loaded samples to partition; loaded from ``config.data`` when
            omitted.
        bootstrap: How the intervals are drawn.

    Returns:
        A :class:`CrossCorpusReport`, one entry per held-out corpus.

    Raises:
        DataError: if fewer than two source corpora carry a target-level label.
    """
    from tulip.pipeline.experiment import build_classifier, collect_predictions

    by_source = _require_multi_source(config, samples)
    sources = sorted(by_source)
    results: list[LocoResult] = []
    draws: list[np.ndarray] = []
    for index, held_out in enumerate(sources):
        train = [sample for source in sources if source != held_out for sample in by_source[source]]
        classifier = build_classifier(config)
        classifier.fit(train)
        predictions = collect_predictions(classifier, by_source[held_out], name=held_out)
        scores = predictions.scores(bootstrap, stream=index)
        draws.append(_f1_draws(predictions, bootstrap, index))
        results.append(
            LocoResult(
                held_out=held_out,
                n_train=len(train),
                n_test=len(predictions),
                accuracy=scores.accuracy,
                f1_macro=scores.f1_macro,
                intervals=scores.intervals,
            )
        )
    _logger.info("LOCO %r: evaluated %d held-out corpora", config.model.name, len(results))
    return CrossCorpusReport(
        model=config.model.name,
        target=config.target.value,
        bootstrap=bootstrap,
        mean_interval=_mean_f1_interval(
            [result.f1_macro for result in results], draws, bootstrap.alpha
        ),
        results=tuple(results),
    )


def transfer_matrix(
    config: ExperimentConfig,
    *,
    samples: Sequence[Sample] | None = None,
    bootstrap: BootstrapSpec = DEFAULT_BOOTSTRAP,
) -> TransferMatrix:
    """Fill the full train-corpus by test-corpus macro-F1 matrix.

    Trains one classifier per source corpus and evaluates it against every source
    corpus, so each classifier is reused across its whole test row.

    Args:
        config: The experiment declaration.
        samples: Pre-loaded samples; loaded from ``config.data`` when omitted.
        bootstrap: How the intervals are drawn.

    Returns:
        A :class:`TransferMatrix`.

    Raises:
        DataError: if fewer than two source corpora carry a target-level label.
    """
    from tulip.pipeline.experiment import build_classifier, collect_predictions

    by_source = _require_multi_source(config, samples)
    sources = sorted(by_source)
    f1: dict[str, dict[str, float]] = {}
    intervals: dict[str, dict[str, MetricCI]] = {}
    draws: list[np.ndarray] = []
    for train_source in sources:
        classifier = build_classifier(config)
        classifier.fit(by_source[train_source])
        intervals[train_source] = {}
        for index, test_source in enumerate(sources):
            predictions = collect_predictions(
                classifier, by_source[test_source], name=f"{train_source}->{test_source}"
            )
            # The stream belongs to the test corpus, so every model tested on it is
            # scored on the same resamples.
            scores = predictions.scores(bootstrap, stream=index)
            intervals[train_source][test_source] = scores.interval("f1_macro")
            if test_source != train_source:
                draws.append(_f1_draws(predictions, bootstrap, index))
        f1[train_source] = {test: ci.point for test, ci in intervals[train_source].items()}
    _logger.info("transfer matrix %r: %dx%d", config.model.name, len(sources), len(sources))
    off_diagonal = [f1[train][test] for train in sources for test in sources if train != test]
    return TransferMatrix(
        model=config.model.name,
        target=config.target.value,
        sources=tuple(sources),
        bootstrap=bootstrap,
        f1=f1,
        f1_intervals=intervals,
        mean_off_diagonal_interval=_mean_f1_interval(off_diagonal, draws, bootstrap.alpha),
    )


def _f1_draws(predictions: SplitPredictions, bootstrap: BootstrapSpec, stream: int) -> np.ndarray:
    """The macro-F1 of every redraw of one test corpus."""
    y_true, y_pred = predictions.true_labels(), predictions.pred_labels()
    return metric_draws(y_true, y_pred, bootstrap, stream=stream)["f1_macro"]


def _mean_f1_interval(
    scores: Sequence[float], draws: Sequence[np.ndarray], alpha: float
) -> MetricCI:
    """The interval of a mean macro-F1: each redraw scores every corpus, then averages."""
    mean = sum(scores) / len(scores)
    return percentile_interval("f1_macro", mean, np.mean(draws, axis=0), alpha)


def _require_multi_source(
    config: ExperimentConfig, samples: Sequence[Sample] | None
) -> dict[str, list[Sample]]:
    """Load and partition samples, requiring at least two source corpora."""
    if samples is None:
        from tulip.data.builder import DatasetBuilder

        samples = DatasetBuilder(config.data).load_samples()
    by_source = partition_by_source(samples, config.target.value)
    if len(by_source) < 2:
        raise DataError(
            f"cross-corpus evaluation needs >= 2 source corpora with a "
            f"{config.target.value!r} label; found {sorted(by_source) or 'none'}"
        )
    return by_source
