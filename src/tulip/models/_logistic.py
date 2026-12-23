"""Regularisation keywords for ``LogisticRegression`` on any supported scikit-learn.

scikit-learn 1.10 replaced ``LogisticRegression(C=...)`` with ``alpha``, the
regularisation strength, and will remove ``C`` in 1.14. The two describe the
same penalty (``alpha = 1 / C``). tulip supports releases on both sides of the
change, and its configs, some hashed into benchmark provenance, keep writing
``C``. :func:`logistic_regularisation` turns either value into the keyword the
installed release takes.
"""

from __future__ import annotations

import math
import numbers
from functools import cache

from tulip.core.exceptions import ConfigurationError

__all__ = ["logistic_regularisation"]


@cache
def _takes_alpha() -> bool:
    """Whether the installed ``LogisticRegression`` has the ``alpha`` parameter."""
    from sklearn.linear_model import LogisticRegression

    return "alpha" in LogisticRegression().get_params()


def logistic_regularisation(
    *, c: float | None = None, alpha: float | None = None
) -> dict[str, float]:
    """The regularisation keyword to pass to ``LogisticRegression``.

    Args:
        c: Inverse regularisation strength, scikit-learn's ``C`` as configs
            write it. Must be a number > 0; ``inf`` means no penalty.
        alpha: Regularisation strength. Must be a finite number >= 0; ``0``
            means no penalty.

    Returns:
        ``{"alpha": ...}`` where scikit-learn takes ``alpha``, else ``{"C": ...}``.
        Empty when neither is given, so scikit-learn's default (``C = 1``, the
        same as ``alpha = 1``) applies on every release.

    Raises:
        ConfigurationError: If both are given, if either is not a number, or
            if either is out of range.
    """
    if c is not None and alpha is not None:
        raise ConfigurationError(
            "give LogisticRegression either C or alpha, not both (alpha = 1 / C)"
        )
    if c is not None:
        _require_number("C", c)
        if not c > 0:
            raise ConfigurationError(f"C must be > 0, got {c}")
        if math.isinf(_inverse(c)):
            raise ConfigurationError(f"C is too small to invert, got {c}")
    if alpha is not None:
        _require_number("alpha", alpha)
        if not 0 <= alpha < math.inf:
            raise ConfigurationError(f"alpha must be finite and >= 0, got {alpha}")
    if c is not None:
        return {"alpha": _inverse(c)} if _takes_alpha() else {"C": float(c)}
    if alpha is not None:
        return {"alpha": float(alpha)} if _takes_alpha() else {"C": _inverse(alpha)}
    return {}


def _require_number(name: str, value: object) -> None:
    """Refuse a value that is not a real number, such as YAML's text ``1e-3``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ConfigurationError(
            f"{name} must be a number, got {value!r}. YAML reads a float without a "
            "dot, such as 1e-3, as text: write 1.0e-3"
        )


def _inverse(value: float) -> float:
    """``1 / value`` as a float, with ``inf`` and ``0`` mapping to each other."""
    value = float(value)
    if value == 0:
        return math.inf
    if math.isinf(value):
        return 0.0
    return 1.0 / value
