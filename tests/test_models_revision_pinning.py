"""Checkpoint revisions reach every Hugging Face load, and raw-input models refuse features.

A neural row is only reproducible if the weights it fine-tuned from can be
fetched again, so every ``from_pretrained`` (and the Whisper ``pipeline``) must
receive the pinned ``revision``. These tests swap in recording fakes for torch
and transformers behind ``importlib.import_module``, the seam ``optional_import``
goes through, so they run without either installed and never download a model.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy import sparse

from tulip.core.exceptions import ConfigurationError
from tulip.data.transcribe import TranscribeConfig, TranscriptCache, _build_whisper_asr
from tulip.features.audio.embeddings import Wav2Vec2EmbeddingExtractor
from tulip.models.neural_audio_finetune import FinetunedSpeechClassifier
from tulip.models.neural_text import TransformerTextClassifier

if TYPE_CHECKING:
    from pathlib import Path

_PIN = "50e33e0567be0c0b313832314c586e3df0dc2297"


class _StopLoadingError(Exception):
    """Raised by the last fake load so a test ends before any training."""


class _Loader:
    """A ``from_pretrained`` stand-in that records each call's arguments."""

    def __init__(
        self, calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]], name: str, *, stop: bool
    ) -> None:
        self._calls, self._name, self._stop = calls, name, stop

    def from_pretrained(self, *args: Any, **kwargs: Any) -> Any:
        self._calls.append((self._name, args, kwargs))
        if self._stop:
            raise _StopLoadingError
        return SimpleNamespace(hidden_size=8, __class__=type(self._name, (), {}))


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    """Fake torch and transformers modules; returns the log of every load."""
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False), manual_seed=lambda seed: None
    )
    transformers = SimpleNamespace(
        AutoTokenizer=_Loader(calls, "AutoTokenizer", stop=False),
        AutoModelForSequenceClassification=_Loader(
            calls, "AutoModelForSequenceClassification", stop=True
        ),
        AutoFeatureExtractor=_Loader(calls, "AutoFeatureExtractor", stop=False),
        AutoModelForAudioClassification=_Loader(
            calls, "AutoModelForAudioClassification", stop=True
        ),
        WhisperForAudioClassification=_Loader(calls, "WhisperForAudioClassification", stop=True),
        AutoConfig=_Loader(calls, "AutoConfig", stop=False),
        pipeline=lambda *args, **kwargs: calls.append(("pipeline", args, kwargs)),
    )
    fakes = {"torch": torch, "transformers": transformers}
    real = importlib.import_module

    def import_module(name: str, package: str | None = None) -> Any:
        return fakes[name] if name in fakes else real(name, package)

    monkeypatch.setattr(importlib, "import_module", import_module)
    return calls


def _revisions(calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]]) -> dict[str, Any]:
    return {name: kwargs.get("revision", "<missing>") for name, _, kwargs in calls}


class TestRevisionReachesEveryLoad:
    def test_text_classifier(self, fake_hub: list[Any]) -> None:
        model = TransformerTextClassifier(revision=_PIN)
        with pytest.raises(_StopLoadingError):
            model.fit(["kaj idziesz", "dokąd idziesz"], ["podhale", "standard"])
        assert _revisions(fake_hub) == {
            "AutoTokenizer": _PIN,
            "AutoModelForSequenceClassification": _PIN,
        }

    def test_speech_classifier(self, fake_hub: list[Any], tmp_path: Path) -> None:
        clips = [tmp_path / "a.wav", tmp_path / "b.wav"]
        model = FinetunedSpeechClassifier(revision=_PIN)
        with pytest.raises(_StopLoadingError):
            model.fit(clips, ["podhale", "standard"])
        assert _revisions(fake_hub) == {
            "AutoFeatureExtractor": _PIN,
            "AutoModelForAudioClassification": _PIN,
        }

    def test_wav2vec2_embedding_extractor_config(self, fake_hub: list[Any]) -> None:
        Wav2Vec2EmbeddingExtractor(revision=_PIN).fit(["a.wav"])
        assert _revisions(fake_hub) == {"AutoConfig": _PIN}

    def test_unpinned_loads_ask_for_the_latest(self, fake_hub: list[Any]) -> None:
        with pytest.raises(_StopLoadingError):
            TransformerTextClassifier().fit(["a b", "c d"], ["x", "y"])
        assert set(_revisions(fake_hub).values()) == {None}

    def test_whisper_transcription(self, fake_hub: list[Any]) -> None:
        _build_whisper_asr(TranscribeConfig(revision=_PIN))
        ((name, _, kwargs),) = fake_hub
        assert name == "pipeline"
        assert kwargs["revision"] == _PIN
        assert kwargs["model"] == TranscribeConfig().checkpoint

    def test_a_revision_survives_get_params_and_clone(self) -> None:
        from sklearn.base import clone

        model = TransformerTextClassifier(revision=_PIN)
        assert model.get_params()["revision"] == _PIN
        assert clone(model).revision == _PIN


class TestTranscriptCacheKey:
    def test_no_revision_keeps_the_key_earlier_runs_wrote(self) -> None:
        import hashlib

        legacy = hashlib.sha256(b"audio" + b"ckpt" + b"pl").hexdigest()
        assert TranscriptCache.key(b"audio", checkpoint="ckpt", language="pl") == legacy

    def test_a_revision_gets_entries_of_its_own(self) -> None:
        plain = TranscriptCache.key(b"audio", checkpoint="ckpt", language="pl")
        pinned = TranscriptCache.key(b"audio", checkpoint="ckpt", language="pl", revision="abc")
        other = TranscriptCache.key(b"audio", checkpoint="ckpt", language="pl", revision="abd")
        assert len({plain, pinned, other}) == 3


class TestRawInputGuard:
    @pytest.mark.parametrize(
        "matrix", [np.zeros((2, 5)), sparse.csr_matrix(np.ones((2, 3)))], ids=["dense", "sparse"]
    )
    def test_text_classifier_refuses_a_feature_matrix(self, matrix: Any) -> None:
        with pytest.raises(ConfigurationError, match=r"features: \[\]"):
            TransformerTextClassifier().fit(matrix, ["x", "y"])

    def test_speech_classifier_refuses_a_feature_matrix(self) -> None:
        with pytest.raises(ConfigurationError, match="FinetunedSpeechClassifier"):
            FinetunedSpeechClassifier().fit(np.zeros((2, 20)), ["x", "y"])

    def test_embedding_classifier_refuses_a_feature_matrix(self) -> None:
        from tulip.models.neural_audio_embedding import EmbeddingSpeechClassifier

        with pytest.raises(ConfigurationError, match="EmbeddingSpeechClassifier"):
            EmbeddingSpeechClassifier().fit(np.zeros((2, 20)), ["x", "y"])


class TestAFreshHeadReplacesAnyShippedOne:
    def test_text_classifier(self, fake_hub: list[Any]) -> None:
        with pytest.raises(_StopLoadingError):
            TransformerTextClassifier().fit(["a b", "c d"], ["x", "y"])
        (kwargs,) = [k for name, _, k in fake_hub if name == "AutoModelForSequenceClassification"]
        assert kwargs["ignore_mismatched_sizes"] is True
        assert kwargs["num_labels"] == 2

    def test_speech_classifier(self, fake_hub: list[Any], tmp_path: Path) -> None:
        with pytest.raises(_StopLoadingError):
            FinetunedSpeechClassifier().fit([tmp_path / "a.wav", tmp_path / "b.wav"], ["x", "y"])
        (kwargs,) = [k for name, _, k in fake_hub if name == "AutoModelForAudioClassification"]
        assert kwargs["ignore_mismatched_sizes"] is True


def test_the_error_rate_report_records_the_pinned_revision() -> None:
    from tulip.evaluation.transcription import transcription_report

    pinned = transcription_report([], checkpoint="ckpt", language="pl", revision=_PIN)
    assert pinned.revision == _PIN
    assert transcription_report([], checkpoint="ckpt", language="pl").revision is None
