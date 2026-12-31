"""The scalers that bring hand-made features to a size a linear model can handle.

:class:`BoundedMaxAbsScaler` treats every column alike, and
:class:`WholeFeatureScaler` treats a feature as one unit. See
:mod:`tulip.features._composite` for when each one applies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.preprocessing import MaxAbsScaler

__all__ = ["BoundedMaxAbsScaler", "WholeFeatureScaler"]


class BoundedMaxAbsScaler(MaxAbsScaler):
    """Divide each column by its largest absolute training value, and stay within 1.

    :class:`~sklearn.preprocessing.MaxAbsScaler` bounds the training rows only. A
    new text can still get a large value, and one such column then decides the
    prediction on its own. This scaler closes both ways that happens:

    - A column that is zero in every training row has no maximum to divide by and
      would pass through unscaled. It becomes zero, because training taught the
      model nothing about it.
    - A column with a tiny maximum is magnified. The share of capital letters may
      peak at 0.025 in training, so a text in capitals would get 40. Values are
      capped at 1, the largest the model has seen.
    """

    scale_: np.ndarray

    def partial_fit(self, X: Any, y: Any = None) -> BoundedMaxAbsScaler:
        """Learn the column maxima; ``fit`` goes through here as well."""
        super().partial_fit(X, y)
        self.scale_ = np.where(self.max_abs_ == 0, np.inf, self.scale_)
        return self

    def transform(self, X: Any) -> Any:
        """Scale the columns and cap every value at the training maximum."""
        scaled = super().transform(X)
        # MaxAbsScaler's own ``clip`` option needs scikit-learn 1.8.
        if sparse.issparse(scaled):
            np.clip(scaled.data, -1.0, 1.0, out=scaled.data)
            return scaled
        return np.clip(scaled, -1.0, 1.0)


class WholeFeatureScaler(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Centre each column, then divide the whole feature by one number.

    The number makes the variances of the columns add up to 1. Every feature then
    carries the same total weight, whatever its unit and however many columns it
    has, while its own columns keep their relative sizes. That matters for MFCCs:
    the low coefficients vary a lot and carry most of the signal, and the high ones
    are small and noisy. Scaling each column on its own would make them equal.

    New values are capped at the range seen in training, for the same reason as in
    :class:`BoundedMaxAbsScaler`: a clip much quieter than every training clip would
    otherwise decide the prediction by its loudness alone. A column that never
    varies in training always becomes zero.

    The result can be negative, so naive Bayes cannot use it.
    """

    def fit(self, X: Any, y: Any = None) -> WholeFeatureScaler:
        """Learn the centre and the range of each column, and the size of the feature."""
        del y
        values = np.asarray(X, dtype=np.float64)
        self.n_features_in_: int = values.shape[1]
        self.low_: np.ndarray = values.min(axis=0)
        self.high_: np.ndarray = values.max(axis=0)
        # Rounding can put the mean of equal values just outside them. Clipping it
        # keeps a constant column at exactly zero.
        self.center_: np.ndarray = np.clip(values.mean(axis=0), self.low_, self.high_)
        total_variance = float(np.square(values - self.center_).mean(axis=0).sum())
        self.scale_: float = total_variance**0.5 or 1.0
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Cap the values at the training range, then centre and scale them."""
        values = np.clip(np.asarray(X, dtype=np.float64), self.low_, self.high_)
        return (values - self.center_) / self.scale_
