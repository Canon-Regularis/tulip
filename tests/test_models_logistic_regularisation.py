"""LogisticRegression regularisation on scikit-learn releases before and after 1.10.

scikit-learn 1.10 deprecated ``C`` in favour of ``alpha = 1 / C``. tulip's
configs keep writing ``C``, so :mod:`tulip.models._logistic` passes whichever
keyword the installed release takes. These tests cover both sides by faking the
release check, and on a release with ``alpha`` they check that the model it
builds is the same model ``C`` built.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from tulip.core.exceptions import ConfigurationError
from tulip.models import MODELS, _logistic
from tulip.models._logistic import logistic_regularisation
from tulip.models.neural_audio import EmbeddingSpeechClassifier

_HAS_ALPHA = "alpha" in LogisticRegression().get_params()


def _on_release(monkeypatch: pytest.MonkeyPatch, *, takes_alpha: bool) -> None:
    """Fake which side of the 1.10 change the installed release is on."""
    monkeypatch.setattr(_logistic, "_takes_alpha", lambda: takes_alpha)


@pytest.mark.parametrize(
    ("given", "new", "old"),
    [
        ({"c": 0.5}, {"alpha": 2.0}, {"C": 0.5}),
        ({"c": 1.0}, {"alpha": 1.0}, {"C": 1.0}),
        ({"c": math.inf}, {"alpha": 0.0}, {"C": math.inf}),
        ({"alpha": 4.0}, {"alpha": 4.0}, {"C": 0.25}),
        ({"alpha": 0.0}, {"alpha": 0.0}, {"C": math.inf}),
        ({}, {}, {}),
    ],
)
def test_each_release_gets_the_keyword_it_takes(
    monkeypatch: pytest.MonkeyPatch,
    given: dict[str, float],
    new: dict[str, float],
    old: dict[str, float],
) -> None:
    _on_release(monkeypatch, takes_alpha=True)
    assert logistic_regularisation(**given) == new
    _on_release(monkeypatch, takes_alpha=False)
    assert logistic_regularisation(**given) == old


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"c": 1.0, "alpha": 1.0}, "either C or alpha, not both"),
        ({"c": 0.0}, "C must be > 0"),
        ({"c": -1.0}, "C must be > 0"),
        ({"c": math.nan}, "C must be > 0"),
        ({"alpha": -0.5}, "alpha must be finite and >= 0"),
        ({"alpha": math.inf}, "alpha must be finite and >= 0"),
        ({"c": 1e-320}, "C is too small to invert"),
        # YAML 1.1 reads a float without a dot, such as 1e-3, as text.
        ({"c": "1e-3"}, "C must be a number.*write 1.0e-3"),
        ({"alpha": "1.0"}, "alpha must be a number"),
        ({"c": True}, "C must be a number"),
    ],
)
def test_invalid_regularisation_is_refused(given: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        logistic_regularisation(**given)


def test_the_factory_accepts_c_or_alpha_but_not_both() -> None:
    with pytest.raises(ConfigurationError, match="not both"):
        MODELS.create("logistic_regression", C=1.0, alpha=1.0)


@pytest.mark.parametrize("name", ["C", "alpha"])
def test_the_factory_refuses_a_null_strength(name: str) -> None:
    with pytest.raises(ConfigurationError, match=f"{name} must be a number, got null"):
        MODELS.create("logistic_regression", **{name: None})


def _fit_tiny(model: LogisticRegression) -> LogisticRegression:
    rng = np.random.default_rng(0)
    features = rng.random((40, 5))
    labels = np.array(["a", "b"] * 20)
    return model.fit(features, labels)


@pytest.mark.parametrize("params", [{}, {"C": 1.0}, {"C": 0.5}, {"alpha": 2.0}])
def test_the_factory_builds_and_fits_without_a_deprecation_warning(
    params: dict[str, float],
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _fit_tiny(MODELS.create("logistic_regression", seed=0, **params))


@pytest.mark.skipif(not _HAS_ALPHA, reason="this scikit-learn has no alpha to compare with")
# Powers of two invert exactly, so the fits match bit for bit. Other values of C
# give the same model to within floating-point rounding.
@pytest.mark.parametrize("c", [1.0, 0.5])
def test_alpha_fits_the_same_model_c_did(c: float) -> None:
    from_config = _fit_tiny(MODELS.create("logistic_regression", C=c, seed=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        direct = _fit_tiny(
            LogisticRegression(
                C=c, max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=0
            )
        )
    assert np.array_equal(from_config.coef_, direct.coef_)
    assert np.array_equal(from_config.intercept_, direct.intercept_)


def test_the_audio_embedding_head_translates_head_c() -> None:
    head = EmbeddingSpeechClassifier(head_c=0.5)._make_head()
    if _HAS_ALPHA:
        assert head.alpha == pytest.approx(2.0)
        assert head.C == "deprecated"
    else:
        assert pytest.approx(0.5) == head.C
