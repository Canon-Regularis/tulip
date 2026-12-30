"""The scaler that brings large hand-made features down to the size of TF-IDF."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.preprocessing import MaxAbsScaler

__all__ = ["BoundedMaxAbsScaler"]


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
