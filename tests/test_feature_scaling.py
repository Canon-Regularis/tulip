"""Features with large values must not swamp the rest of a model (issues #188 and #206).

``stylometry`` and ``dialect_keywords`` return values in the hundreds, while
TF-IDF stays below 1. Left alone, they made logistic regression train for well
over a thousand steps and scored below TF-IDF on its own.

On synthetic clips, audio features range from below 0.1 (loudness) to about 3,000
(formants), and linear models stopped before they had finished training. Scaling
each column, as the text features do, lowers the scores there, so each audio feature
is scaled as a whole.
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
from tulip.core.exceptions import ConfigurationError
from tulip.core.registry import Registry
from tulip.data._wav import write_int16_pcm_wav
from tulip.data.builder import DatasetBuilder
from tulip.data.synthetic_audio import AudioSyntheticSpec, generate_audio_corpus
from tulip.features._composite import build_feature_union
from tulip.features._scaling import BoundedMaxAbsScaler, WholeFeatureScaler
from tulip.features.audio import build_audio_features
from tulip.features.audio.loading import load_audio
from tulip.features.registries import AUDIO_FEATURES, TEXT_FEATURES
from tulip.features.text import (
    DialectKeywordExtractor,
    StylometryExtractor,
    build_text_features,
)
from tulip.models import MODELS
from tulip.pipeline import DialectClassifier
from tulip.pipeline.experiment import build_classifier

if TYPE_CHECKING:
    from collections.abc import Callable

    from tulip.config.schemas import ExperimentConfig
    from tulip.core.types import Sample

_ROOT = Path(__file__).resolve().parents[1]
_SCALED = {"stylometry", "dialect_keywords"}
_SCALED_AUDIO = {
    "chroma",
    "energy",
    "formants",
    "mel_spectrogram",
    "mfcc",
    "pitch",
    "spectral_centroid",
    "zero_crossing_rate",
}
_LEXICAL = "benchmarks/configs/lexical_baseline.yaml"
#: The shipped audio configs also use pitch, which takes most of the extraction time.
_AUDIO_FEATURES = ["mfcc", "formants", "spectral_centroid", "energy"]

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


def _registered_with(registry: Registry[Any]) -> dict[str, str]:
    kinds = {name: registry.metadata(name).get("scale") for name in registry.names()}
    return {name: kind for name, kind in kinds.items() if kind is not None}


def test_each_feature_asks_for_the_scaling_that_suits_it() -> None:
    # Scaling the columns of affix_frequency lowers the scores a lot: it blows up
    # rare affixes. wav2vec2_embeddings has not been measured.
    assert _registered_with(TEXT_FEATURES) == dict.fromkeys(_SCALED, "columns")
    assert _registered_with(AUDIO_FEATURES) == dict.fromkeys(_SCALED_AUDIO, "feature")


def test_an_unknown_kind_of_scaling_is_refused() -> None:
    registry: Registry[Any] = Registry("test feature")
    registry.add("odd", StylometryExtractor, metadata={"scale": True})
    with pytest.raises(ConfigurationError, match=r"'odd'.*scale=True.*columns.*feature"):
        build_feature_union(registry, ["odd"])


def test_the_union_scales_flagged_features_and_leaves_the_others_bare() -> None:
    names = ["char_tfidf", "Dialect-Keywords", "stylometry", "affix_frequency"]
    steps = dict(build_text_features(names).transformer_list)
    scaled = {name for name, step in steps.items() if hasattr(step, "steps")}
    assert scaled == _SCALED
    assert all(isinstance(steps[name][-1], BoundedMaxAbsScaler) for name in scaled)
    audio = build_audio_features(["mfcc", "wav2vec2_embeddings"])
    (_, mfcc), (_, embeddings) = audio.transformer_list
    assert isinstance(mfcc[-1], WholeFeatureScaler)
    assert not hasattr(embeddings, "steps")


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


# --- scaling a feature as a whole ---------------------------------------------------


def test_a_whole_feature_gets_one_unit_of_variance_and_keeps_its_proportions() -> None:
    rng = np.random.default_rng(0)
    spread = np.array([100.0, 10.0, 0.5])
    raw = rng.normal(size=(200, 3)) * spread + [900.0, -40.0, 0.0]
    scaled = WholeFeatureScaler().fit_transform(raw)
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
    assert scaled.var(axis=0).sum() == pytest.approx(1.0)
    np.testing.assert_allclose(
        scaled.std(axis=0) / scaled.std(axis=0)[0], raw.std(axis=0) / raw.std(axis=0)[0]
    )


def test_a_whole_feature_never_passes_the_training_range() -> None:
    train = np.array([[1.0, -5.0], [3.0, 5.0]])
    scaler = WholeFeatureScaler().fit(train)
    np.testing.assert_allclose(
        scaler.transform([[-900.0, 0.0], [2.0, 900.0]]),
        scaler.transform([[1.0, 0.0], [2.0, 5.0]]),
    )


@pytest.mark.parametrize("columns", [[0.1, 0.7], [0.1]])
def test_columns_that_never_vary_in_training_count_for_nothing(columns: list[float]) -> None:
    # 0.1 has no exact binary form, so the mean of many copies is slightly off.
    train = np.tile(columns, (49, 1))
    scaler = WholeFeatureScaler().fit(train)
    new = np.vstack([train[:1], train[:1] + 300.0])
    np.testing.assert_array_equal(scaler.transform(new), np.zeros((2, len(columns))))


# --- audio models -------------------------------------------------------------------


def _clips(root: Path, *, jitter: float, seed: int) -> list[Sample]:
    pytest.importorskip("librosa")
    pytest.importorskip("soundfile")
    spec = AudioSyntheticSpec(
        n_speakers_per_dialect=6, samples_per_speaker=2, duration_s=0.4, jitter=jitter, seed=seed
    )
    return generate_audio_corpus(spec, root)


@pytest.fixture(scope="module")
def hard_clips(tmp_path_factory: pytest.TempPathFactory) -> list[Sample]:
    """Few clips of voices that differ a lot, so the dialects overlap."""
    return _clips(tmp_path_factory.mktemp("hard_clips"), jitter=0.45, seed=0)


def _paths_and_labels(clips: list[Sample]) -> tuple[list[Any], list[str]]:
    return [clip.audio_path for clip in clips], [str(clip.labels.dialect) for clip in clips]


def test_linear_models_finish_training_on_hard_clips(hard_clips: list[Sample]) -> None:
    paths, labels = _paths_and_labels(hard_clips)
    values = build_audio_features(_AUDIO_FEATURES).fit_transform(paths)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        logistic = MODELS.create("logistic_regression", random_state=0).fit(values, labels)
        MODELS.create("linear_svm", random_state=0).fit(values, labels)
    assert max(logistic.n_iter_) < _MAX_STEPS


@pytest.mark.parametrize("model", ["logistic_regression", "linear_svm"])
def test_a_quiet_recording_does_not_decide_the_prediction(model: str, tmp_path: Path) -> None:
    # Every training clip is equally loud, so the loudness features hardly vary.
    # Without a cap, a quiet clip moves far past them and every clip gets one label.
    train = _clips(tmp_path / "train", jitter=0.3, seed=0)
    test = _clips(tmp_path / "test", jitter=0.3, seed=9)
    quiet = []
    for index, clip in enumerate(test):
        assert clip.audio_path is not None
        quiet.append(tmp_path / f"quiet-{index}.wav")
        write_int16_pcm_wav(quiet[-1], load_audio(clip.audio_path) * 0.2, 16_000)
    classifier = DialectClassifier(
        model=model, features=["mfcc", "energy"], task="audio", seed=0
    ).fit(train)

    paths, labels = _paths_and_labels(test)

    def accuracy(clips: list[Any]) -> float:
        predicted = np.asarray(classifier.classes_)[classifier.predict_proba(clips).argmax(axis=1)]
        return float((predicted == np.array(labels)).mean())

    assert accuracy(paths) > 0.6
    assert accuracy(quiet) > 0.6


def test_audio_columns_keep_their_names(hard_clips: list[Sample]) -> None:
    paths, _ = _paths_and_labels(hard_clips)
    union = build_audio_features(["mfcc", "energy"]).fit(paths[:3])
    names = [f"mfcc__mfcc_{i}_{stat}" for stat in ("mean", "std") for i in range(13)]
    assert list(union.get_feature_names_out()) == [*names, "energy__rms_mean", "energy__rms_std"]


def test_a_saved_audio_model_keeps_its_scaling(hard_clips: list[Sample], tmp_path: Path) -> None:
    classifier = DialectClassifier(
        model="logistic_regression", features=["mfcc", "energy"], task="audio", seed=0
    ).fit(hard_clips)
    classifier.save(tmp_path / "model")
    loaded = DialectClassifier.load(tmp_path / "model")
    paths, _ = _paths_and_labels(hard_clips)
    np.testing.assert_array_equal(loaded.predict_proba(paths), classifier.predict_proba(paths))
