"""A constrained-choice LLM baseline for dialect classification.

:class:`LLMClassifier` asks Claude to label a short Polish text with exactly one
dialect from the taxonomy, wrapped in the scikit-learn estimator API so it drops
into ``benchmark`` and ``train`` as ``-m llm_zeroshot`` or ``-m llm_fewshot``
alongside the classical and neural models. Zero-shot sends only the label glossary;
few-shot prepends a few seeded worked examples per class.

The determinism problem this baseline poses is real: an API call is network-bound
and its output is not reproducible from a seed. Current Claude models do not accept
a sampling temperature, so there is no in-band knob to pin the output either. The
reproducibility boundary is therefore a content-addressed response cache
(:class:`~tulip.models._llm_cache.LLMResponseCache`). A run that has to hit the
network (a cache miss) is non-deterministic and must never feed a committed
artifact; the leaderboard's byte-for-byte guarantee is preserved by keeping this
baseline out of the committed suite and gating it behind a populated cache.

``anthropic`` is an optional extra, imported lazily inside the one method that calls
the API, so importing this module (and registering the baseline) never pulls the
SDK. The request and response protocol, prompt building, reply parsing, voting, and
cache keying, lives in :mod:`tulip.models._llm_protocol` as pure functions unit
tested without the SDK or a network; the three names the public surface has always
carried (:func:`build_system_prompt`, :func:`build_messages`, :func:`parse_label`)
are re-exported here unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from tulip.core.exceptions import ConfigurationError, TulipError
from tulip.models._common import (
    ArgmaxPredictMixin,
    empty_proba,
    reconcile_seed_param,
    require_fitted,
    validate_fit_inputs,
)
from tulip.models._llm_cache import LLMResponseCache
from tulip.models._llm_exemplars import EXEMPLAR_SELECTORS
from tulip.models._llm_protocol import (
    _cache_key,
    _majority_vote,
    build_messages,
    build_system_prompt,
    parse_label,
)
from tulip.models.registry import MODELS
from tulip.utils.logging import get_logger
from tulip.utils.optional import optional_import

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Default Claude model: the balanced tier, a sensible cost/latency/quality point
#: for a baseline over many short texts. Override via the ``model`` parameter.
DEFAULT_MODEL = "claude-sonnet-5"

#: Output cap: a label id is a few tokens, so a small ceiling keeps the model terse
#: and the cost down.
DEFAULT_MAX_TOKENS = 64

#: The pip extra that provides the SDK, named in the install hint and the registry
#: metadata.
ANTHROPIC_EXTRA = "anthropic"

#: What a text gets when no reply for it names a label (``on_unparseable``):
#: ``"prior"`` the training class frequencies, ``"uniform"`` an equal share per
#: class, ``"error"`` a :class:`~tulip.core.exceptions.TulipError`.
UNPARSEABLE_POLICIES = ("prior", "uniform", "error")

logger = get_logger(__name__)

__all__ = [
    "ANTHROPIC_EXTRA",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL",
    "UNPARSEABLE_POLICIES",
    "LLMClassifier",
    "LLMResponseCache",
    "build_messages",
    "build_system_prompt",
    "parse_label",
]


class LLMClassifier(ArgmaxPredictMixin, ClassifierMixin, BaseEstimator):
    """A constrained-choice Claude classifier with a scikit-learn interface.

    ``fit`` records the label set and (for few-shot) a seeded set of worked
    examples; it makes no API calls. ``predict``/``predict_proba`` classify each
    text with one constrained-choice request, served from the response cache when
    possible. Probabilities are one-hot on the chosen label: this is a hard
    classifier, not a calibrated one. A text whose reply names no label (a refusal,
    an empty or off-format answer) gets the row ``on_unparseable`` chooses instead,
    and is counted, never passed off as a confident vote for some class.

    Attributes:
        classes_: Sorted array of class labels (after ``fit``).
        class_prior_: Training label frequencies, aligned with ``classes_``.
        exemplars_: The few-shot demonstrations (after ``fit``).
        system_prompt_: The instruction and glossary sent as the system prompt.
        prediction_diagnostics_: Counts from the latest ``predict_proba`` call:
            ``replies`` and ``unresolved_replies`` (with their ``unresolved_rate``),
            ``texts`` and ``unresolved_texts``, and the ``on_unparseable`` policy.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        few_shot: int = 0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        cache_dir: Path | str | None = None,
        system_prompt: str | None = None,
        exemplar_selection: str = "random",
        self_consistency: int = 1,
        on_unparseable: str = "prior",
        seed: int = 42,
    ) -> None:
        """Configure the wrapper; the SDK is imported only when the API is called.

        Args:
            model: Claude model id.
            few_shot: Worked examples per class to include (0 is zero-shot).
            max_tokens: Output token cap per request.
            cache_dir: Directory backing the response cache; ``None`` caches only in
                memory (so a fresh process re-queries).
            system_prompt: Override for the auto-built instruction and glossary.
            exemplar_selection: Few-shot selection strategy (``"random"`` or
                ``"similar"``; see :data:`~tulip.models._llm_exemplars.EXEMPLAR_SELECTORS`).
                ``"similar"`` picks per-class examples closest to the query text.
            self_consistency: Number of prompt variants to classify and
                majority-vote (1 disables it). Diversity comes from asking each
                variant for a different exemplar set, so it only helps with
                ``few_shot > 0``.
            on_unparseable: The row a text gets when no reply for it names a
                label: ``"prior"`` (the training class frequencies, so ``predict``
                picks the majority class), ``"uniform"``, or ``"error"`` to stop.
                See :data:`UNPARSEABLE_POLICIES`.
            seed: Seed for the deterministic few-shot example selection.

        Note:
            Per the scikit-learn estimator contract, ``__init__`` only stores
            parameters; validation happens in :meth:`fit`.
        """
        self.model = model
        self.few_shot = few_shot
        self.max_tokens = max_tokens
        self.cache_dir = cache_dir
        self.system_prompt = system_prompt
        self.exemplar_selection = exemplar_selection
        self.self_consistency = self_consistency
        self.on_unparseable = on_unparseable
        self.seed = seed

    def _validate_hyperparameters(self) -> None:
        """Validate constructor/set_params values (called from :meth:`fit`)."""
        if self.few_shot < 0:
            raise ConfigurationError(f"few_shot must be >= 0, got {self.few_shot}")
        if self.max_tokens < 1:
            raise ConfigurationError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if self.self_consistency < 1:
            raise ConfigurationError(f"self_consistency must be >= 1, got {self.self_consistency}")
        self._check_unparseable_policy()
        if self.exemplar_selection not in set(EXEMPLAR_SELECTORS.names()):
            options = ", ".join(EXEMPLAR_SELECTORS.names())
            raise ConfigurationError(
                f"unknown exemplar_selection {self.exemplar_selection!r}; choose from: {options}"
            )

    def _check_unparseable_policy(self) -> None:
        """Refuse an ``on_unparseable`` value that is not a known policy.

        Called from :meth:`fit` and again from :meth:`predict_proba`, so a value
        changed with ``set_params`` after fitting is caught too.
        """
        if self.on_unparseable not in UNPARSEABLE_POLICIES:
            raise ConfigurationError(
                f"unknown on_unparseable {self.on_unparseable!r}; "
                f"choose from: {', '.join(UNPARSEABLE_POLICIES)}"
            )

    def fit(self, X: Sequence[str], y: Sequence[Any]) -> LLMClassifier:
        """Record the label set and few-shot examples; no API calls are made.

        Args:
            X: Sequence of raw documents.
            y: Parallel sequence of labels (coerced to str).

        Returns:
            ``self``, fitted.

        Raises:
            ConfigurationError: if a hyperparameter is out of range.
            DataError: if inputs are empty, mismatched, or single-class.
        """
        self._validate_hyperparameters()
        texts = [str(text) for text in X]
        classes, encoded = validate_fit_inputs(texts, y)
        labels = [str(label) for label in classes[encoded]]
        class_ids = [str(label) for label in classes]
        self.classes_ = classes
        self.class_prior_ = np.bincount(encoded, minlength=len(classes)) / len(encoded)
        self.system_prompt_ = self.system_prompt or build_system_prompt(class_ids)

        by_label: dict[str, list[str]] = {}
        for text, label in zip(texts, labels, strict=True):
            by_label.setdefault(label, []).append(text)
        self.selector_ = EXEMPLAR_SELECTORS.create(self.exemplar_selection).fit(
            by_label, class_ids, self.few_shot, self.seed
        )
        # A representative (variant 0) snapshot, so the query-independent random
        # selection stays inspectable and the value is defined for every strategy.
        self.exemplars_ = self.selector_.select("", variant=0)
        return self

    def predict_proba(self, X: Sequence[str]) -> np.ndarray:
        """Return a class distribution for each text.

        A text whose reply names a label gets a one-hot row. A text with no
        resolvable reply gets the row ``on_unparseable`` chooses, and every call
        records its counts in ``prediction_diagnostics_`` and logs one warning if
        any reply was unresolved.

        Args:
            X: Sequence of raw documents.

        Returns:
            Array of shape ``(len(X), n_classes)``; columns follow ``classes_``.

        Raises:
            TulipError: if the model has not been fitted, an API call fails, or a
                reply is unresolved under ``on_unparseable="error"``.
        """
        require_fitted(self, "classes_")
        self._check_unparseable_policy()
        texts = [str(text) for text in X]
        n_classes = len(self.classes_)
        class_to_index = {str(label): index for index, label in enumerate(self.classes_)}
        rows: list[np.ndarray] = []
        n_replies = n_unresolved_replies = n_unresolved_texts = 0
        for text in texts:
            label, replies, unresolved = self._classify(text)
            n_replies += replies
            n_unresolved_replies += len(unresolved)
            if label is None:
                n_unresolved_texts += 1
                rows.append(self._unresolved_row(unresolved))
                continue
            row = np.zeros(n_classes, dtype=np.float64)
            row[class_to_index[label]] = 1.0
            rows.append(row)
        self.prediction_diagnostics_ = {
            "replies": n_replies,
            "unresolved_replies": n_unresolved_replies,
            "unresolved_rate": round(n_unresolved_replies / n_replies, 6) if n_replies else 0.0,
            "texts": len(texts),
            "unresolved_texts": n_unresolved_texts,
            "on_unparseable": self.on_unparseable,
        }
        if n_unresolved_replies:
            logger.warning(
                "%d of %d LLM replies could not be resolved to a label; "
                "%d of %d texts used the %r row",
                n_unresolved_replies,
                n_replies,
                n_unresolved_texts,
                len(texts),
                self.on_unparseable,
            )
        if not rows:
            return empty_proba(n_classes)
        return np.vstack(rows)

    def _unresolved_row(self, replies: Sequence[str]) -> np.ndarray:
        """The row for a text whose replies name no label, as ``on_unparseable`` says.

        A model saved before the class prior was recorded has none, so ``"prior"``
        gives it the uniform row instead.
        """
        n_classes = len(self.classes_)
        prior = getattr(self, "class_prior_", None)
        if self.on_unparseable == "uniform" or (self.on_unparseable == "prior" and prior is None):
            return np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
        if self.on_unparseable == "error":
            shown = replies[0][:80] if replies else ""
            raise TulipError(
                f"could not resolve the LLM reply {shown!r} to a label; set "
                f"on_unparseable to {UNPARSEABLE_POLICIES[0]!r} or "
                f"{UNPARSEABLE_POLICIES[1]!r} to continue past such replies"
            )
        return np.asarray(prior, dtype=np.float64).copy()

    def _classify(self, text: str) -> tuple[str | None, int, list[str]]:
        """Classify one text; a single request, or a self-consistency vote.

        With ``self_consistency == 1`` this is one constrained-choice request
        (variant 0). Above 1, the same text is classified through several prompt
        variants (each a different exemplar set) and the resolved labels are
        majority-voted, ties broken by class order. A reply that names no label
        casts no vote.

        Returns:
            The label (``None`` if no reply resolved), the number of replies, and
            the replies that did not resolve.
        """
        replies = [self._reply(text, variant=v) for v in range(max(1, self.self_consistency))]
        votes = [parse_label(reply, self.classes_) for reply in replies]
        unresolved = [reply for reply, vote in zip(replies, votes, strict=True) if vote is None]
        return _majority_vote(votes, self.classes_), len(replies), unresolved

    def _reply(self, text: str, *, variant: int) -> str:
        """The model's reply for one text and prompt variant, from the cache when possible."""
        exemplars = self.selector_.select(text, variant=variant)
        messages = build_messages(text, exemplars)
        key = _cache_key(self.model, self.max_tokens, self.system_prompt_, messages)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        response = _complete(
            self._ensure_client(),
            model=self.model,
            system=self.system_prompt_,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        self._cache.put(
            key,
            response,
            request={"model": self.model, "system": self.system_prompt_, "messages": messages},
        )
        return response

    @property
    def _cache(self) -> LLMResponseCache:
        """The response cache, rebuilt lazily and after a ``cache_dir`` change."""
        desired = Path(self.cache_dir) if self.cache_dir is not None else None
        cache = getattr(self, "_cache_", None)
        if cache is None or cache.directory != desired:
            cache = self._cache_ = LLMResponseCache(self.cache_dir)
        return cache

    def _ensure_client(self) -> Any:
        """Build the Anthropic client lazily; never touched on a full cache hit."""
        client = getattr(self, "_client_", None)
        if client is None:
            anthropic = optional_import(
                "anthropic", extra=ANTHROPIC_EXTRA, purpose="LLM dialect classification baseline"
            )
            try:
                client = self._client_ = anthropic.Anthropic()
            except anthropic.AnthropicError as exc:
                # The SDK raises when no credential is resolvable; report how to set
                # one rather than leaking the raw SDK error past the CLI boundary.
                raise ConfigurationError(
                    f"could not initialise the Anthropic client; set ANTHROPIC_API_KEY: {exc}"
                ) from exc
        return client

    def __getstate__(self) -> dict[str, Any]:
        # The live client and cache are runtime-only; drop them so a fitted
        # classifier pickles, and rebuild them lazily after load.
        state = dict(self.__dict__)
        state.pop("_client_", None)
        state.pop("_cache_", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A model saved before on_unparseable existed predicts with the default.
        state.setdefault("on_unparseable", "prior")
        self.__dict__.update(state)


def _complete(
    client: Any, *, model: str, system: str, messages: Sequence[dict[str, str]], max_tokens: int
) -> str:
    """Call the Messages API and return the reply text, wrapping SDK errors."""
    try:
        response = client.messages.create(
            model=model, max_tokens=max_tokens, system=system, messages=list(messages)
        )
    except Exception as exc:
        # Network/SDK boundary: any SDK or transport error is re-raised as a clean
        # tulip error rather than surfacing a raw traceback.
        raise TulipError(f"Anthropic API call failed: {exc}") from exc
    return _extract_text(response)


def _extract_text(response: Any) -> str:
    """Join the text blocks of a Messages API response."""
    parts = [
        block.text
        for block in (getattr(response, "content", None) or [])
        if getattr(block, "text", None)
    ]
    return "".join(parts)


# raw_input: the baseline consumes raw texts directly, so it takes no extractors.
@MODELS.register("llm_zeroshot", metadata={"raw_input": True, "extra": ANTHROPIC_EXTRA})
def make_llm_zeroshot(**params: Any) -> LLMClassifier:
    """Create a zero-shot :class:`LLMClassifier` (``random_state`` aliases ``seed``)."""
    reconcile_seed_param(params)
    params.setdefault("few_shot", 0)
    return LLMClassifier(**params)


@MODELS.register("llm_fewshot", metadata={"raw_input": True, "extra": ANTHROPIC_EXTRA})
def make_llm_fewshot(**params: Any) -> LLMClassifier:
    """Create a few-shot :class:`LLMClassifier` (three examples per class by default)."""
    reconcile_seed_param(params)
    params.setdefault("few_shot", 3)
    return LLMClassifier(**params)
