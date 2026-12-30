"""Large hand-made features must not drown TF-IDF in a trained model (issue #188).

``stylometry`` and ``dialect_keywords`` return values in the hundreds, while
TF-IDF stays below 1. Left alone, they made logistic regression train for well
over a thousand steps and scored below TF-IDF on its own.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning

from conftest import make_samples
from tulip.config.loader import load_experiment_config
from tulip.data.builder import DatasetBuilder
from tulip.features._scaling import BoundedMaxAbsScaler
from tulip.features.audio import build_audio_features
from tulip.features.registries import AUDIO_FEATURES, TEXT_FEATURES
from tulip.features.text import (
    DialectKeywordExtractor,
    StylometryExtractor,
    build_text_features,
)
from tulip.pipeline import DialectClassifier
from tulip.pipeline.experiment import build_classifier

if TYPE_CHECKING:
    from collections.abc import Callable

    from tulip.config.schemas import ExperimentConfig

_ROOT = Path(__file__).resolve().parents[1]
_SCALED = {"stylometry", "dialect_keywords"}
_LEXICAL = "benchmarks/configs/lexical_baseline.yaml"

#: Above every scaled run (100 steps at most when written), and far below the
#: 1,300 or more that the unscaled features needed.
_MAX_STEPS = 200

_TEXTS = [
    "Jo żech je z Katowic i godom po naszymu.",
    "Baca pasie owce na hali, hej! Ka idziesz?",
    "Dzisiaj pada deszcz, więc zostaję w domu. Jutro też, a potem zobaczymy.",
    # Repeats itself, which is what makes Yule's K large.
    "No i tak, no i tak, no i tak.",
]
#: Denser than any training text, so it goes past the learned maximum. "Latoś" and
#: the digit fill columns that are zero in every training text.
_UNSEEN = "Kaj, kaj, kaj? Jo żech! Latoś 7. " * 20
#: Its marker ("latoś", Masovian) is in no training text here or in _classifier.
_NEW_MARKER = "Latoś była gula koło domu."


def _configs_with_scaled_features() -> list[str]:
    found = []
    for path in sorted([*_ROOT.glob("configs/*.yaml"), *_ROOT.glob("benchmarks/configs/*.yaml")]):
        config = load_experiment_config(path)
        if _SCALED & {feature.name for feature in config.features}:
            found.append(path.relative_to(_ROOT).as_posix())
    return found


_CONFIGS = _configs_with_scaled_features()


def _train(config: ExperimentConfig) -> DialectClassifier:
    """Train ``config``, on synthetic text when its own corpora are local-only."""
    if [dataset.name for dataset in config.data.datasets] != ["synthetic"]:
        stand_in = load_experiment_config(_ROOT / _LEXICAL)
        config = config.model_copy(update={"data": stand_in.data, "split": stand_in.split})
    splits = DatasetBuilder(config.data).build(config.split, target=config.target)
    return build_classifier(config).fit(splits.train)


# --- training -------------------------------------------------------------------


def test_the_configs_under_test_are_found() -> None:
    assert {"configs/synthetic_text.yaml", "configs/text_svm.yaml", _LEXICAL} <= set(_CONFIGS)


@pytest.mark.parametrize(
    ("path", "model"),
    # The leaderboard suite also trains a linear SVM on the lexical config.
    [*((path, None) for path in _CONFIGS), (_LEXICAL, "linear_svm")],
)
def test_configs_with_scaled_features_train_quickly(path: str, model: str | None) -> None:
    config = load_experiment_config(_ROOT / path)
    if model is not None:
        entry = config.model.model_copy(update={"name": model, "params": {}})
        config = config.model_copy(update={"model": entry})
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        classifier = _train(config)
    assert classifier.pipeline_ is not None
    if config.model.name == "logistic_regression":
        assert max(classifier.pipeline_[-1].n_iter_) < _MAX_STEPS


# --- which features are scaled, and how --------------------------------------------


def test_only_the_features_with_large_values_are_scaled() -> None:
    # Scaling affix_frequency lowers the scores a lot: it blows up rare affixes.
    text = {name for name in TEXT_FEATURES.names() if TEXT_FEATURES.metadata(name).get("scale")}
    assert text == _SCALED
    assert not [
        name for name in AUDIO_FEATURES.names() if AUDIO_FEATURES.metadata(name).get("scale")
    ]


def test_the_union_scales_flagged_features_and_leaves_the_others_bare() -> None:
    names = ["char_tfidf", "Dialect-Keywords", "stylometry", "affix_frequency"]
    steps = dict(build_text_features(names).transformer_list)
    scaled = {name for name, step in steps.items() if hasattr(step, "steps")}
    assert scaled == _SCALED
    assert all(isinstance(steps[name][-1], BoundedMaxAbsScaler) for name in scaled)
    ((_, mfcc),) = build_audio_features(["mfcc"]).transformer_list
    assert not hasattr(mfcc, "steps")


@pytest.mark.parametrize("name", sorted(_SCALED))
def test_columns_are_divided_by_their_largest_training_value(name: str) -> None:
    raw = TEXT_FEATURES.create(name)
    raw_train = np.asarray(raw.fit_transform(_TEXTS))
    assert raw_train.max() > 100, "the raw values are no longer large, so why scale them?"

    union = build_text_features([name]).fit(_TEXTS)
    peak = raw_train.max(axis=0)
    peak[peak == 0] = np.inf  # never seen in training, so it counts for nothing
    np.testing.assert_allclose(np.asarray(union.transform(_TEXTS)), raw_train / peak)
    assert np.asarray(union.transform(_TEXTS)).max() == pytest.approx(1.0)

    # A new text is divided by what training learned, not by its own maximum, and
    # a value past the training maximum is capped there.
    unseen = np.asarray(raw.transform([_UNSEEN])) / peak
    assert unseen.min() >= 0
    assert unseen.max() > 1
    np.testing.assert_allclose(np.asarray(union.transform([_UNSEEN])), np.minimum(unseen, 1.0))


def test_scaling_keeps_the_column_names() -> None:
    union = build_text_features(["dialect_keywords", "stylometry"]).fit(_TEXTS)
    keywords = DialectKeywordExtractor().fit(_TEXTS).get_feature_names_out()
    stylometry = StylometryExtractor().get_feature_names_out()
    assert list(union.get_feature_names_out()) == [
        *(f"dialect_keywords__{name}" for name in keywords),
        *(f"stylometry__{name}" for name in stylometry),
    ]


def test_per_tokens_does_not_change_what_a_model_sees() -> None:
    def union_values(per_tokens: float) -> np.ndarray:
        entry = {"name": "dialect_keywords", "params": {"per_tokens": per_tokens}}
        union = build_text_features([entry]).fit(_TEXTS)
        return np.asarray(union.transform([*_TEXTS, _NEW_MARKER]))

    np.testing.assert_allclose(union_values(1.0), union_values(1000.0))


@pytest.mark.parametrize("to_input", [np.asarray, sparse.csr_matrix])
def test_new_values_never_pass_the_training_range(to_input: Callable[[np.ndarray], Any]) -> None:
    scaler = BoundedMaxAbsScaler().fit(to_input(np.array([[2.0, 0.0, 1.0], [4.0, 0.0, -2.0]])))
    scaled = sparse.csr_matrix(
        scaler.transform(to_input(np.array([[3.0, 300.0, 1.0], [8.0, 0.0, -9.0]])))
    ).toarray()
    np.testing.assert_array_equal(scaled, [[0.75, 0.0, 0.5], [1.0, 0.0, -1.0]])


# --- models built on them ---------------------------------------------------------


def _classifier(model: str = "logistic_regression") -> DialectClassifier:
    features = ["word_tfidf", "dialect_keywords", "stylometry"]
    return DialectClassifier(model=model, features=features, seed=0).fit(make_samples(repeats=3))


def test_explanations_name_the_scaled_columns() -> None:
    explanation = _classifier().explain(_TEXTS[0], method="top_tfidf", top_k=100)
    tokens = {attribution.token for attribution in explanation.attributions}
    assert "dialect_keywords: keywords:silesia" in tokens
    assert "stylometry: uppercase_ratio" in tokens
    assert not [token for token in tokens if "maxabsscaler" in token.lower()]


def test_a_saved_model_keeps_its_scaling(tmp_path: Path) -> None:
    classifier = _classifier("naive_bayes")
    classifier.save(tmp_path / "model")
    loaded = DialectClassifier.load(tmp_path / "model")
    np.testing.assert_array_equal(loaded.predict_proba(_TEXTS), classifier.predict_proba(_TEXTS))


def test_a_marker_unseen_in_training_does_not_decide_the_prediction() -> None:
    # Naive Bayes gives the marker's column a weight for every class, so an
    # unscaled value there would outweigh the rest of the text.
    config = load_experiment_config(_ROOT / _LEXICAL)
    samples = DatasetBuilder(config.data).build(config.split, target=config.target).train
    silesian = [s for s in samples if s.labels.dialect == "silesia"]
    others = [s for s in samples if s.labels.dialect not in {"silesia", "mazovia_proper", "kurpie"}]
    lexicon = DialectKeywordExtractor().fit([])
    column = list(lexicon.get_feature_names_out()).index("keywords:masovia")
    train = [
        s
        for s in [*silesian, *others[::3]]
        if np.asarray(lexicon.transform([s.text or ""]))[0, column] == 0
    ]
    classifier = DialectClassifier(
        model="naive_bayes", features=["word_tfidf", "dialect_keywords"], seed=0
    ).fit(train)
    text = "Jo żech je z Katowic i godom po naszymu"
    before, after = classifier.predict_proba([f"{text}.", f"{text}, latoś."])
    np.testing.assert_allclose(after, before, atol=0.1)


@pytest.mark.parametrize("model", ["logistic_regression", "linear_svm", "naive_bayes"])
def test_capital_letters_do_not_decide_the_prediction(model: str) -> None:
    # Capitals make up at most a few percent of the training texts. Scaled without
    # a cap, a text in capitals moves far past them and nearly all texts get one label.
    config = load_experiment_config(_ROOT / _LEXICAL)
    entry = config.model.model_copy(update={"name": model, "params": {}})
    config = config.model_copy(update={"model": entry})
    splits = DatasetBuilder(config.data).build(config.split, target=config.target)
    classifier = build_classifier(config).fit(splits.train)

    texts = [sample.text or "" for sample in splits.test]
    labels = np.array([sample.labels.dialect for sample in splits.test])

    def accuracy(raws: list[str]) -> float:
        predicted = np.asarray(classifier.classes_)[classifier.predict_proba(raws).argmax(axis=1)]
        return float((predicted == labels).mean())

    normal = accuracy(texts)
    assert normal > 0.7
    assert accuracy([text.upper() for text in texts]) > normal - 0.1
