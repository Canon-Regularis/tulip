"""A marker for feature extractors that learn nothing in ``fit``.

sklearn decides whether an estimator is fitted by looking for an attribute that
ends in an underscore. An extractor that learns nothing sets none, so sklearn
calls it unfitted, and so is any ``FeatureUnion`` or ``Pipeline`` slice holding
it. tulip transforms such slices (``pipeline[:-1]``) for ``top_tfidf`` and
``nearest_examples`` explanations and for ensemble uncertainty, and those would
then raise ``NotFittedError`` on a trained model.
"""

from __future__ import annotations

from typing import Any, cast

__all__ = ["StatelessTransformerMixin"]


class StatelessTransformerMixin:
    """Tells sklearn this transformer is always ready to transform.

    List it before ``TransformerMixin`` and ``BaseEstimator`` in the bases. It is
    the hook sklearn's own ``FunctionTransformer`` uses, and ``check_is_fitted``
    has honoured it across every scikit-learn release tulip supports.
    """

    def __sklearn_is_fitted__(self) -> bool:
        """Return True: there is nothing to learn, so the extractor is always fitted."""
        return True

    def __sklearn_tags__(self) -> Any:
        """Mark the extractor as needing no fit, as ``FunctionTransformer`` does.

        scikit-learn 1.6 and later read this tag before the hook above; older
        releases never call this method.
        """
        # The next class in the bases (BaseEstimator) defines the method; the
        # mixin itself derives from object, so the type checker cannot see it.
        tags = cast("Any", super()).__sklearn_tags__()
        tags.requires_fit = False
        return tags
