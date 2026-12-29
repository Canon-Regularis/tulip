"""Feature extractors must look fitted to sklearn once ``fit`` has run.

tulip transforms the feature part of a trained pipeline (``pipeline[:-1]``) for
``top_tfidf`` and ``nearest_examples`` explanations and for ensemble
uncertainty. sklearn refuses to transform a slice holding an extractor it takes
for unfitted, so every registered extractor has to pass ``check_is_fitted``
after ``fit``, including the ones that learn nothing (issue #102).
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

import pytest
from sklearn import utils as sklearn_utils
from sklearn.pipeline import FeatureUnion
from sklearn.utils.validation import check_is_fitted

import tulip.features  # noqa: F401  (registers every extractor)
from conftest import make_samples
from tulip.core.exceptions import MissingDependencyError
from tulip.evaluation.uncertainty import member_probabilities
from tulip.features.registries import AUDIO_FEATURES, TEXT_FEATURES
from tulip.pipeline import DialectClassifier

_TEXT = "Jo żech je z Katowic i godom po naszymu."


def _texts_and_labels() -> tuple[list[str], list[str]]:
    samples = make_samples(repeats=1)
    texts = [sample.text or "" for sample in samples]
    labels = [sample.labels.dialect or sample.labels.family or "unknown" for sample in samples]
    return texts, labels


def _create(registry: Any, name: str) -> Any:
    try:
        return registry.create(name)
    except MissingDependencyError as exc:
        pytest.skip(f"{name} needs an optional extra: {exc}")
        return None


# --- the contract ---------------------------------------------------------------


@pytest.mark.parametrize("name", TEXT_FEATURES.names())
def test_every_text_extractor_is_fitted_after_fit(name: str) -> None:
    texts, labels = _texts_and_labels()
    extractor = _create(TEXT_FEATURES, name).fit(texts, labels)
    check_is_fitted(extractor)


@pytest.fixture
def fake_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in ``transformers`` whose checkpoint config needs no network.

    ``wav2vec2_embeddings`` reads the checkpoint config in ``fit`` to learn its
    embedding size.
    """
    config = SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace(hidden_size=8))
    fake = SimpleNamespace(AutoConfig=config)
    real = importlib.import_module

    def import_module(name: str, package: str | None = None) -> Any:
        return fake if name == "transformers" else real(name, package)

    monkeypatch.setattr(importlib, "import_module", import_module)


@pytest.mark.usefixtures("fake_transformers")
@pytest.mark.parametrize("name", AUDIO_FEATURES.names())
def test_every_audio_extractor_is_fitted_after_fit(name: str) -> None:
    # No audio extractor reads audio in fit, so no files are needed.
    extractor = _create(AUDIO_FEATURES, name).fit([])
    check_is_fitted(extractor)


def test_stateless_extractors_declare_that_they_need_no_fit() -> None:
    # scikit-learn 1.6 and later read the tag; older releases have no tags API.
    get_tags = getattr(sklearn_utils, "get_tags", None)
    if get_tags is None:
        pytest.skip("this scikit-learn has no estimator tags")
    for registry, name in (
        (TEXT_FEATURES, "stylometry"),
        (AUDIO_FEATURES, "mfcc"),
        (AUDIO_FEATURES, "pitch"),
    ):
        assert get_tags(_create(registry, name)).requires_fit is False, name
    assert get_tags(_create(TEXT_FEATURES, "char_tfidf")).requires_fit is True


def test_a_union_of_stateless_audio_extractors_is_fitted() -> None:
    union = FeatureUnion(
        [("mfcc", _create(AUDIO_FEATURES, "mfcc")), ("pitch", _create(AUDIO_FEATURES, "pitch"))]
    )
    check_is_fitted(union.fit([]))


# --- the code paths that transform a pipeline slice -------------------------------


@pytest.mark.parametrize("name", TEXT_FEATURES.names())
def test_top_tfidf_explains_a_model_using_each_text_feature(name: str) -> None:
    features = list(dict.fromkeys([name, "char_tfidf"]))
    classifier = DialectClassifier(model="logistic_regression", features=features, seed=0).fit(
        make_samples(repeats=3)
    )
    explanation = classifier.explain(_TEXT, method="top_tfidf")
    assert explanation.top_attributions(5)


def test_stylometry_beside_tfidf_explains_with_top_tfidf_and_nearest_examples() -> None:
    classifier = DialectClassifier(
        model="logistic_regression",
        features=["char_tfidf", "word_tfidf", "stylometry"],
        seed=0,
    ).fit(make_samples(repeats=3))
    assert classifier.explain(_TEXT, method="top_tfidf").top_attributions(5)
    assert classifier.explain(_TEXT, method="nearest_examples").neighbors


def test_ensemble_uncertainty_works_with_stylometry() -> None:
    voting = {"name": "voting", "params": {"estimators": ["logistic_regression", "naive_bayes"]}}
    # naive_bayes needs non-negative inputs, and stylometry's columns are all
    # counts and ratios, so the pair is valid.
    classifier = DialectClassifier(model=voting, features=["char_tfidf", "stylometry"], seed=0).fit(
        make_samples(repeats=3)
    )
    members = member_probabilities(classifier, [_TEXT])
    assert members.shape == (2, 1, len(classifier.classes_))
