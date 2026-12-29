"""Tests for tulip._intervals: the bootstrap intervals every report shares."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from tulip import _intervals
from tulip._intervals import (
    DEFAULT_BOOTSTRAP,
    INTERVAL_METRICS,
    BootstrapSpec,
    MetricCI,
    format_interval,
    metric_draws,
    metric_points,
    percentile_interval,
    score_with_intervals,
)
from tulip.evaluation.predictions import PredictionRecord, SplitPredictions
from tulip.evaluation.significance import paired_significance

_CLASSES = ("podhale", "silesia", "kurpie", "łowicz")


def _labels(n: int, *, seed: int = 0, n_classes: int = 4) -> tuple[list[str], list[str]]:
    """Gold and predicted labels that agree about two times in three."""
    rng = np.random.default_rng(seed)
    y_true = [_CLASSES[i] for i in rng.integers(0, n_classes, size=n)]
    noise = [_CLASSES[i] for i in rng.integers(0, n_classes, size=n)]
    keep = rng.random(n) < 0.6
    return y_true, [t if k else z for t, k, z in zip(y_true, keep, noise, strict=True)]


def _sklearn_scores(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    )


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        pytest.param(*_labels(60), id="four-classes"),
        # Five texts over four classes: most resamples miss a class entirely.
        pytest.param(*_labels(5, seed=1), id="classes-missing-from-a-resample"),
        pytest.param(["podhale"] * 6 + ["kurpie"], ["podhale"] * 7, id="a-class-never-predicted"),
        pytest.param(["podhale"] * 6, ["podhale"] * 5 + ["kurpie"], id="a-class-never-gold"),
        pytest.param(["podhale"] * 4, ["kurpie"] * 4, id="everything-wrong"),
        pytest.param(["podhale"], ["podhale"], id="one-text"),
    ],
)
def test_every_draw_equals_scikit_learn(y_true: list[str], y_pred: list[str]) -> None:
    draws = metric_draws(y_true, y_pred, BootstrapSpec(n_resamples=40, seed=1))
    rows = np.random.default_rng(1).integers(0, len(y_true), size=(40, len(y_true)))
    truth, guess = np.array(y_true), np.array(y_pred)
    expected = np.array([_sklearn_scores(truth[row], guess[row]) for row in rows])
    for index, metric in enumerate(INTERVAL_METRICS):
        np.testing.assert_allclose(draws[metric], expected[:, index], rtol=0, atol=1e-12)
    points = metric_points(y_true, y_pred)
    assert [points[metric] for metric in INTERVAL_METRICS] == pytest.approx(
        _sklearn_scores(truth, guess), abs=1e-12
    )


@pytest.mark.parametrize("rows_at_a_time", [1, 7])
def test_drawing_in_blocks_changes_nothing(
    rows_at_a_time: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An odd test size, so a block can end halfway through the generator's buffer.
    y_true, y_pred = _labels(31)
    spec = BootstrapSpec(n_resamples=50)
    whole = metric_draws(y_true, y_pred, spec)
    monkeypatch.setattr(_intervals, "_BLOCK_SIZE", rows_at_a_time * 31)
    parts = metric_draws(y_true, y_pred, spec)
    for metric in INTERVAL_METRICS:
        np.testing.assert_array_equal(whole[metric], parts[metric])


def test_the_interval_is_the_middle_of_the_draws() -> None:
    draws = np.linspace(0.0, 1.0, 101)
    ci = percentile_interval("f1_macro", 0.5, draws, alpha=0.1)
    assert (ci.low, ci.point, ci.high) == pytest.approx((0.05, 0.5, 0.95))


@pytest.mark.parametrize("point", [0.2, 0.9])
def test_the_interval_always_holds_its_point(point: float) -> None:
    ci = percentile_interval("accuracy", point, np.array([0.5, 0.6]), alpha=0.05)
    assert ci.low <= point <= ci.high


def test_scores_carry_one_interval_per_metric() -> None:
    scores = score_with_intervals(*_labels(60))
    assert tuple(entry.metric for entry in scores.intervals) == INTERVAL_METRICS
    assert scores.accuracy == scores.interval("accuracy").point
    assert scores.f1_macro == scores.interval().point
    for entry in scores.intervals:
        assert 0.0 <= entry.low < entry.point < entry.high <= 1.0
    with pytest.raises(KeyError):
        scores.interval("roc_auc")


def test_more_texts_give_a_narrower_interval() -> None:
    few, many = (score_with_intervals(*_labels(n)).interval() for n in (40, 1000))
    assert many.high - many.low < (few.high - few.low) / 2


def test_the_draw_depends_only_on_the_seed_and_stream() -> None:
    y_true, y_pred = _labels(40)

    def draws(seed: int, stream: int | None) -> list[float]:
        spec = BootstrapSpec(n_resamples=20, seed=seed)
        return metric_draws(y_true, y_pred, spec, stream=stream)["accuracy"].tolist()

    # numpy draws the same numbers for (5, 0) as for 5, so stream 0 is left out.
    keys = [(5, None), (6, None), (5, 1), (5, 2), (6, 1)]
    drawn = [draws(*key) for key in keys]
    assert drawn == [draws(*key) for key in keys]
    assert len({tuple(row) for row in drawn}) == len(keys)


def _predictions(model: str, y_true: list[str], y_pred: list[str]) -> SplitPredictions:
    records = tuple(
        PredictionRecord(id=f"s{i}", y_true=t, y_pred=p, proba=(0.25,) * 4)
        for i, (t, p) in enumerate(zip(y_true, y_pred, strict=True))
    )
    return SplitPredictions(model=model, split="test", labels=_CLASSES, records=records)


def test_predictions_get_the_interval_their_board_gives_them() -> None:
    y_true, y_pred = _labels(50)
    model = _predictions("model", y_true, y_pred)
    board = paired_significance([model, _predictions("floor", y_true, ["podhale"] * 50)])
    (own,) = (entry for entry in board.models if entry.model == "model")
    assert model.scores().intervals == own.metrics


def test_the_settings_and_the_interval_print_plainly() -> None:
    assert DEFAULT_BOOTSTRAP.describe() == (
        "Intervals are 95% percentile bootstrap over the test samples (2000 resamples, seed 0)."
    )
    assert "90%" in BootstrapSpec(alpha=0.1).describe()
    ci = MetricCI(metric="accuracy", point=0.5, low=0.25, high=0.75)
    assert format_interval(ci) == "0.5000 [0.2500, 0.7500]"


def test_importing_the_module_pulls_no_heavy_library() -> None:
    code = (
        "import sys, tulip._intervals as _;"
        "heavy=[m for m in ('sklearn','torch','pandas') if m in sys.modules];"
        "raise SystemExit(1 if heavy else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603  (trusted, fixed input)
    assert result.returncode == 0
