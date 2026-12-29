"""Seeded bootstrap intervals for the headline classification metrics.

One score on one test set says nothing about how much it would move on another.
The leaderboard's significance report, the learning curve, the robustness sweep
and the cross-corpus reports all answer that the same way: redraw the test set
with replacement many times, score each redraw, and report the range that holds
the middle of those scores. One copy lives here, so an interval means the same
thing wherever it is printed.

The scores are computed from per-class counts over all redraws at once. They equal
scikit-learn's ``accuracy_score`` and ``f1_score`` (macro and weighted over the
classes present, ``zero_division=0``), which take minutes to call this many times
over a whole curve.

The module needs only numpy and pydantic, so any layer can import it without
pulling in scikit-learn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from tulip._serialize import format_metric

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

__all__ = [
    "DEFAULT_BOOTSTRAP",
    "INTERVAL_METRICS",
    "BootstrapSpec",
    "IntervalScores",
    "MetricCI",
    "format_interval",
    "metric_draws",
    "metric_points",
    "percentile_interval",
    "score_with_intervals",
]

#: The metrics that carry an interval, in the order they are reported.
INTERVAL_METRICS = ("accuracy", "f1_macro", "f1_weighted")

#: Labels drawn and scored at a time, which bounds the memory a large test set takes.
_BLOCK_SIZE = 1_000_000


class BootstrapSpec(BaseModel):
    """How an interval is drawn: its level, the number of redraws, and the seed."""

    model_config = ConfigDict(frozen=True)

    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    n_resamples: int = Field(default=2000, ge=1)
    seed: int = Field(default=0, ge=0)  # feeds numpy's default_rng, which rejects negatives

    def describe(self) -> str:
        """One sentence for a report, naming the level, the redraws and the seed."""
        return (
            f"Intervals are {(1 - self.alpha) * 100:g}% percentile bootstrap over the test "
            f"samples ({self.n_resamples} resamples, seed {self.seed})."
        )


#: The settings every report uses unless told otherwise, so their intervals compare.
DEFAULT_BOOTSTRAP = BootstrapSpec()


class MetricCI(BaseModel):
    """A metric's point estimate with a bootstrap confidence interval."""

    model_config = ConfigDict(frozen=True)

    metric: str
    point: float = Field(ge=0.0, le=1.0)
    low: float = Field(ge=0.0, le=1.0)
    high: float = Field(ge=0.0, le=1.0)


class IntervalScores(BaseModel):
    """The scores of one model on one test set, each with its interval."""

    model_config = ConfigDict(frozen=True)

    accuracy: float = Field(ge=0.0, le=1.0)
    f1_macro: float = Field(ge=0.0, le=1.0)
    intervals: tuple[MetricCI, ...]

    def interval(self, metric: str = "f1_macro") -> MetricCI:
        """Return the interval for one metric.

        Raises:
            KeyError: if ``metric`` carries no interval.
        """
        for entry in self.intervals:
            if entry.metric == metric:
                return entry
        raise KeyError(metric)


def metric_draws(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    spec: BootstrapSpec = DEFAULT_BOOTSTRAP,
    *,
    stream: int | None = None,
) -> dict[str, np.ndarray]:
    """Score every redraw of the test set, one array of scores per metric.

    Two models scored on the same test set with the same settings are scored on
    the same redraws, which is what makes their intervals comparable.

    Args:
        y_true: Gold labels.
        y_pred: Predicted labels, aligned with ``y_true``.
        spec: The bootstrap settings.
        stream: Set it when several test sets enter one estimate. Each stream
            draws on its own, so two test sets of the same size do not move
            together.
    """
    n_labels, truth, guess = _encode(y_true, y_pred)
    scored = [
        _score_rows(truth[rows], guess[rows], n_labels)
        for rows in _resampled_rows(len(truth), spec, stream)
    ]
    return {
        metric: np.concatenate([part[index] for part in scored])
        for index, metric in enumerate(INTERVAL_METRICS)
    }


def metric_points(
    y_true: Sequence[str] | np.ndarray, y_pred: Sequence[str] | np.ndarray
) -> dict[str, float]:
    """The metrics on the test set as it is, computed the way its redraws are."""
    n_labels, truth, guess = _encode(y_true, y_pred)
    scored = _score_rows(truth[None, :], guess[None, :], n_labels)
    return {
        metric: float(values[0]) for metric, values in zip(INTERVAL_METRICS, scored, strict=True)
    }


def _encode(
    y_true: Sequence[str] | np.ndarray, y_pred: Sequence[str] | np.ndarray
) -> tuple[int, np.ndarray, np.ndarray]:
    """The number of labels in use, and both sides as codes into them."""
    labels, codes = np.unique(
        np.concatenate([np.asarray(y_true, dtype=str), np.asarray(y_pred, dtype=str)]),
        return_inverse=True,
    )
    codes = codes.reshape(-1)
    return len(labels), codes[: len(y_true)], codes[len(y_true) :]


def _resampled_rows(n: int, spec: BootstrapSpec, stream: int | None) -> Iterator[np.ndarray]:
    """Draw ``n_resamples`` rows of ``n`` indices, a block of rows at a time.

    The generator hands out the same numbers in blocks as in one call, so the
    block size bounds the memory and changes nothing else.
    """
    rng = np.random.default_rng(spec.seed if stream is None else (spec.seed, stream))
    block = max(1, _BLOCK_SIZE // max(1, n))
    for start in range(0, spec.n_resamples, block):
        yield rng.integers(0, n, size=(min(block, spec.n_resamples - start), n))


def _score_rows(
    truth: np.ndarray, guess: np.ndarray, n_labels: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accuracy, macro F1 and weighted F1 of each row of label codes."""
    n_rows, n = truth.shape
    shape = (n_rows, n_labels)
    # Shifting each row into its own range of codes counts all rows in one pass.
    offset = np.arange(n_rows)[:, None] * n_labels
    truth, guess = truth + offset, guess + offset
    size = n_rows * n_labels
    support = np.bincount(truth.ravel(), minlength=size).reshape(shape)
    predicted = np.bincount(guess.ravel(), minlength=size).reshape(shape)
    hits = np.bincount(truth[truth == guess], minlength=size).reshape(shape)
    present = support + predicted
    f1 = np.divide(2.0 * hits, present, out=np.zeros(shape), where=present > 0)
    return (
        hits.sum(axis=1) / n,
        f1.sum(axis=1) / (present > 0).sum(axis=1),
        (f1 * support).sum(axis=1) / n,
    )


def percentile_interval(metric: str, point: float, draws: np.ndarray, alpha: float) -> MetricCI:
    """The range holding the middle ``1 - alpha`` of ``draws``, widened to hold ``point``."""
    low, high = np.percentile(draws, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return MetricCI(
        metric=metric,
        point=_clip(point),
        low=_clip(min(float(low), point)),
        high=_clip(max(float(high), point)),
    )


def score_with_intervals(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    spec: BootstrapSpec = DEFAULT_BOOTSTRAP,
    *,
    stream: int | None = None,
) -> IntervalScores:
    """Score predictions against the gold labels, with an interval per metric.

    The arguments are those of :func:`metric_draws`.
    """
    points = metric_points(y_true, y_pred)
    draws = metric_draws(y_true, y_pred, spec, stream=stream)
    intervals = tuple(
        percentile_interval(metric, points[metric], draws[metric], spec.alpha)
        for metric in INTERVAL_METRICS
    )
    by_name = {entry.metric: entry.point for entry in intervals}
    return IntervalScores(
        accuracy=by_name["accuracy"], f1_macro=by_name["f1_macro"], intervals=intervals
    )


def format_interval(ci: MetricCI) -> str:
    """Render an interval as ``point [low, high]``."""
    return f"{format_metric(ci.point)} [{format_metric(ci.low)}, {format_metric(ci.high)}]"


def _clip(value: float) -> float:
    """Clamp a metric to [0, 1] against floating-point drift."""
    return min(1.0, max(0.0, float(value)))
