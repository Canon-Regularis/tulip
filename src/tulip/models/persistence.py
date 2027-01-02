"""Persistence for trained tulip models and pipelines.

A trained model (or full sklearn ``Pipeline``) is saved as a directory
artifact with two files:

* ``model.joblib``: the estimator, serialised with joblib.
* ``metadata.json``: a deterministic JSON sidecar recording the environment
  (tulip and Python versions), the model class, the fitted class labels when
  available, and arbitrary user metadata (resolved config, metrics, ...).

The sidecar is deterministic by construction: keys are sorted and no
timestamps are written, so saving the same model twice produces
byte-identical metadata, keeping artifacts diff-friendly and content-hashable
for experiment tracking.

joblib files are pickles, so loading an artifact can run any code it contains.
Only load artifacts from a source you trust.
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib

from tulip._jsonio import read_json_object, require_known_format
from tulip._serialize import sorted_json_text, tulip_version
from tulip.core.exceptions import ConfigurationError, DataError
from tulip.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = get_logger(__name__)

#: File name of the joblib-serialised estimator inside a model directory.
MODEL_FILENAME = "model.joblib"
#: File name of the JSON sidecar inside a model directory.
METADATA_FILENAME = "metadata.json"
#: Version of the on-disk artifact layout, recorded in the sidecar. docs/public-api.md
#: says when it goes up.
FORMAT_VERSION = 1

__all__ = [
    "FORMAT_VERSION",
    "METADATA_FILENAME",
    "MODEL_FILENAME",
    "load_model",
    "read_sidecar",
    "save_model",
]


def _json_default(value: Any) -> Any:
    """Coerce common non-JSON values (numpy scalars/arrays, ``Path``) to JSON.

    Anything else raises ``TypeError`` so :func:`save_model` can fail loudly
    instead of writing a lossy or non-deterministic sidecar.
    """
    if isinstance(value, Path):
        return str(value)
    to_list = getattr(value, "tolist", None)  # numpy scalars and arrays
    if callable(to_list):
        return to_list()
    raise TypeError(f"{type(value).__name__} is not JSON-serialisable")


def _classes_of(model: Any) -> list[Any] | None:
    """Return the fitted class labels of ``model`` as a JSON-friendly list.

    Returns ``None`` when the model is unfitted or exposes no ``classes_``. An
    unfitted sklearn ``Pipeline`` has the property but raises ``AttributeError``
    from it, which ``getattr`` turns into the default.
    """
    classes = getattr(model, "classes_", None)
    if classes is None:
        return None
    to_list = getattr(classes, "tolist", None)
    return to_list() if callable(to_list) else list(classes)


def save_model(model: Any, path: Path | str, metadata: Mapping[str, Any] | None = None) -> Path:
    """Save a trained model (or pipeline) plus a deterministic JSON sidecar.

    Writes ``<path>/model.joblib`` and ``<path>/metadata.json``, creating the
    directory if needed and overwriting an existing artifact in place. The
    sidecar is serialised (and thus validated) before anything touches disk,
    so a bad ``metadata`` value never leaves a partial artifact behind.

    Args:
        model: A fitted (or unfitted) estimator/pipeline to serialise.
        path: Directory to write the artifact into.
        metadata: User metadata (e.g. resolved experiment config, metrics),
            stored under the sidecar's ``"metadata"`` key. Values must be
            JSON-serialisable; numpy scalars/arrays and ``Path`` are coerced.

    Returns:
        The artifact directory as a ``Path``.

    Raises:
        ConfigurationError: If ``metadata`` is not JSON-serialisable, or the
            model itself cannot be pickled (native handles without
            ``__getstate__``/``__setstate__`` support).
        DataError: If ``path`` exists and is not a directory.
    """
    target = Path(path)
    sidecar: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "tulip_version": tulip_version(),
        "python_version": platform.python_version(),
        "classes": _classes_of(model),
        "metadata": dict(metadata or {}),
    }
    try:
        payload = sorted_json_text(sidecar, default=_json_default)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"model metadata is not JSON-serialisable: {exc}") from exc

    if target.exists() and not target.is_dir():
        raise DataError(f"cannot save model: {target} exists and is not a directory")
    target.mkdir(parents=True, exist_ok=True)
    model_file = target / MODEL_FILENAME
    try:
        joblib.dump(model, model_file)
    except MemoryError:
        raise
    except Exception as exc:  # pickling failures surface as many exception types
        model_file.unlink(missing_ok=True)  # never leave a partial artifact behind
        raise ConfigurationError(
            f"{type(model).__name__} cannot be serialised with joblib ({exc}); models "
            "holding native library handles must round-trip them in __getstate__/"
            "__setstate__ (see FastTextClassifier for the pattern)"
        ) from exc
    (target / METADATA_FILENAME).write_text(payload + "\n", encoding="utf-8", newline="\n")
    logger.info("saved %s to %s", sidecar["model_class"], target)
    return target


def read_sidecar(path: Path | str, *, what: str = "model sidecar") -> dict[str, Any]:
    """Read a model directory's ``metadata.json`` without loading the model.

    Everything that reads the sidecar goes through here, so a model in an unknown
    format is refused when it is registered, published or described, and not only
    when it is loaded.

    Args:
        path: The artifact directory.
        what: A short noun for the sidecar, used in the error messages.

    Returns:
        The parsed sidecar.

    Raises:
        DataError: If the sidecar is missing, corrupt, or in a format this tulip
            does not know.
    """
    sidecar_path = Path(path) / METADATA_FILENAME
    if not sidecar_path.is_file():
        raise DataError(f"{what} not found: {sidecar_path}")
    sidecar = read_json_object(sidecar_path, what=what)
    require_known_format(sidecar, sidecar_path, what=what, known=FORMAT_VERSION)
    return sidecar


def load_model(path: Path | str) -> tuple[Any, dict[str, Any]]:
    """Load a model artifact written by :func:`save_model`.

    Security: ``model.joblib`` is a pickle, and loading a pickle can run any code
    it contains. Only load artifacts you built yourself or got from a source you
    trust.

    Args:
        path: The artifact directory containing ``model.joblib`` and
            ``metadata.json``.

    Returns:
        ``(model, metadata)`` where ``metadata`` is the parsed sidecar dict
        (user metadata lives under its ``"metadata"`` key).

    Raises:
        DataError: If the directory or either file is missing, a file is
            corrupt/unparseable, or the artifact is in an unknown format.
        MissingDependencyError: Propagated from unpickling when the model's
            library (e.g. xgboost) is not installed; not masked as corruption.
    """
    target = Path(path)
    if not target.is_dir():
        raise DataError(f"model directory not found: {target}")
    model_path = target / MODEL_FILENAME
    metadata_path = target / METADATA_FILENAME
    missing = [p.name for p in (model_path, metadata_path) if not p.is_file()]
    if missing:
        raise DataError(f"model artifact at {target} is incomplete: missing {', '.join(missing)}")

    # Before unpickling: a model in an unknown format must not run any code.
    metadata = read_sidecar(target, what="metadata sidecar")

    try:
        model = joblib.load(model_path)
    except (ImportError, MemoryError):
        raise  # a missing library is an environment problem, not file corruption
    except Exception as exc:
        raise DataError(
            f"failed to load model from {model_path}: file is corrupt or incompatible ({exc})"
        ) from exc
    logger.info("loaded %s from %s", metadata.get("model_class", type(model).__name__), target)
    return model, metadata
