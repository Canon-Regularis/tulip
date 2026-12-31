"""Shared machinery for composing registered extractors into a FeatureUnion.

Both :func:`tulip.features.text.composite.build_text_features` and
:func:`tulip.features.audio.composite.build_audio_features` delegate here, so
config coercion, step naming, and error behaviour are identical for the two
modalities. Previously each had its own copy with silently divergent policies
(different step-name normalisation, only one accepting bare-string entries).

An extractor can ask for scaling when it registers. Large values would otherwise
outweigh every other feature in a linear model, and slow the training down:

- ``metadata={"scale": "columns"}`` divides each column by its largest absolute
  training value (:class:`~tulip.features._scaling.BoundedMaxAbsScaler`). It suits
  hand-made text features next to TF-IDF, whose weights stay below 1. It keeps
  zeros at zero and never makes a value negative, which naive Bayes needs.
- ``metadata={"scale": "feature"}`` centres the columns and divides the whole
  feature by one number (:class:`~tulip.features._scaling.WholeFeatureScaler`). It
  suits acoustic features, whose units differ from one feature to the next.

Both cap new inputs at what training has seen.

Scaling is a choice each extractor makes, not a default. ``"columns"`` gives every
column the same peak, so for a feature with many rare or noisy columns, such as
``affix_frequency`` or ``mfcc``, it blows those up and lowers the scores.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from sklearn.pipeline import FeatureUnion, make_pipeline

from tulip.config.schemas import ComponentConfig
from tulip.core.exceptions import ConfigurationError
from tulip.features._scaling import BoundedMaxAbsScaler, WholeFeatureScaler
from tulip.utils.logging import get_logger

if TYPE_CHECKING:
    from tulip.core.registry import Registry

logger = get_logger(__name__)

__all__ = ["build_feature_union"]

ConfigEntry = ComponentConfig | Mapping[str, Any] | str

#: What an extractor may ask for in its ``scale`` metadata.
_SCALERS: Mapping[str, Callable[[], Any]] = {
    "columns": BoundedMaxAbsScaler,
    "feature": WholeFeatureScaler,
}


def build_feature_union(registry: Registry[Any], configs: Sequence[ConfigEntry]) -> FeatureUnion:
    """Build a :class:`~sklearn.pipeline.FeatureUnion` from component configs.

    Args:
        registry: The feature registry to resolve names against.
        configs: Feature specifications; each entry may be a
            :class:`ComponentConfig`, a mapping with ``name``/``params`` keys
            (as parsed from YAML), or a bare registry name (default params).

    Returns:
        An unfitted FeatureUnion over the configured extractors, in order.
        Step names are normalised (lowercase, dashes to underscores, matching
        registry normalisation); repeated components get numeric suffixes so
        FeatureUnion names stay unique. Extractors registered with ``scale``
        metadata are wrapped in a pipeline with that scaler; their column names
        stay the same.

    Raises:
        ConfigurationError: If ``configs`` is empty, an entry is malformed, or
            an extractor registered with an unknown ``scale``.
        UnknownComponentError: If a name is not registered (the error lists
            close-match suggestions).
    """
    if not configs:
        raise ConfigurationError(
            f"at least one {registry.kind} config is required to build a feature union"
        )
    steps: list[tuple[str, Any]] = []
    used_names: set[str] = set()
    for entry in configs:
        config = _coerce_config(registry, entry)
        try:
            extractor = registry.create(config.name, **config.params)
        except (TypeError, ValueError) as exc:
            # A mistyped params entry reaches the extractor constructor as an
            # unexpected keyword; name the feature, don't leak a raw traceback.
            raise ConfigurationError(
                f"cannot build {registry.kind} {config.name!r} from its configured "
                f"params {dict(config.params)!r}: {exc}"
            ) from exc
        scaler = _scaler_for(registry, config.name)
        if scaler is not None:
            extractor = make_pipeline(extractor, scaler)
        base = config.name.strip().lower().replace("-", "_")
        step_name = base
        suffix = 2
        while step_name in used_names:
            step_name = f"{base}_{suffix}"
            suffix += 1
        used_names.add(step_name)
        steps.append((step_name, extractor))
    logger.debug("built %s FeatureUnion with steps: %s", registry.kind, [name for name, _ in steps])
    return FeatureUnion(steps)


def _scaler_for(registry: Registry[Any], name: str) -> Any | None:
    """Return a new scaler of the kind ``name`` registered with, or None."""
    kind = registry.metadata(name).get("scale")
    if kind is None:
        return None
    if kind not in _SCALERS:
        raise ConfigurationError(
            f"{registry.kind} {name!r} is registered with scale={kind!r}; "
            f"use one of {sorted(_SCALERS)}"
        )
    return _SCALERS[kind]()


def _coerce_config(registry: Registry[Any], entry: ConfigEntry) -> ComponentConfig:
    """Normalise a config entry into a :class:`ComponentConfig`."""
    if isinstance(entry, ComponentConfig):
        return entry
    if isinstance(entry, str):
        return ComponentConfig(name=entry)
    if isinstance(entry, Mapping):
        try:
            return ComponentConfig.model_validate(dict(entry))
        except ValueError as exc:
            raise ConfigurationError(f"invalid {registry.kind} config {entry!r}: {exc}") from exc
    raise ConfigurationError(
        f"cannot interpret {registry.kind} config of type {type(entry).__name__}: {entry!r}"
    )
