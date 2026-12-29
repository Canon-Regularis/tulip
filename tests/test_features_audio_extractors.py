"""Tests for the classical audio extractors and the pooling they share.

The signals are synthetic, so the right answers are known in advance: a tone has
its own pitch, and a synthetic vowel has the resonances it was built with. The
tests of pooling and of the LPC formant estimate need no optional extra.
"""

from __future__ import annotations

import wave
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy.signal import lfilter

from conftest import block_imports
from tulip.core.exceptions import ConfigurationError, DataError, MissingDependencyError
from tulip.features.audio import (
    ChromaExtractor,
    FormantExtractor,
    MelSpectrogramExtractor,
    MfccExtractor,
    PitchExtractor,
    RmsEnergyExtractor,
    SpectralCentroidExtractor,
    ZeroCrossingRateExtractor,
    lpc_formant_frames,
    pool_features,
    pooled_feature_names,
)
from tulip.features.registries import AUDIO_FEATURES
from tulip.utils import optional

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    WriteClip = Callable[[np.ndarray], Path]

SAMPLE_RATE = 16_000

#: Every registered extractor except the speech model, which needs torch.
CLASSICAL = [name for name in AUDIO_FEATURES.names() if name != "wav2vec2_embeddings"]

#: The first two resonances of the synthetic vowel, in Hz.
VOWEL_F1, VOWEL_F2 = 700.0, 1220.0


def _tone(frequency: float, *, amplitude: float = 0.5, seconds: float = 0.5) -> np.ndarray:
    times = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return amplitude * np.sin(2 * np.pi * frequency * times)


def _noise(*, amplitude: float = 0.1, seconds: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(0)
    return amplitude * rng.standard_normal(round(seconds * SAMPLE_RATE))


def _vowel(*, pitch: int = 120, seconds: float = 0.5) -> np.ndarray:
    """A pulse train through three resonators, like a voice through a mouth."""
    signal = np.zeros(round(seconds * SAMPLE_RATE))
    signal[:: SAMPLE_RATE // pitch] = 1.0
    for frequency, bandwidth in ((VOWEL_F1, 80.0), (VOWEL_F2, 90.0), (2600.0, 120.0)):
        radius = np.exp(-np.pi * bandwidth / SAMPLE_RATE)
        angle = 2 * np.pi * frequency / SAMPLE_RATE
        signal = lfilter([1.0], [1.0, -2 * radius * np.cos(angle), radius**2], signal)
    return 0.5 * signal / np.abs(signal).max()


SIGNALS = {
    "tone": _tone(220.0),
    "silence": np.zeros(SAMPLE_RATE // 2),
    "noise": _noise(),
    "shorter than a window": _tone(220.0)[:100],
    "empty": np.zeros(0),
}


@pytest.fixture
def write_clip(tmp_path: Path) -> WriteClip:
    """Write a signal as a 16-bit mono WAV; skips without a decoder for it."""
    pytest.importorskip("soundfile")

    def write(signal: np.ndarray) -> Path:
        path = tmp_path / f"clip-{len(list(tmp_path.iterdir()))}.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(SAMPLE_RATE)
            handle.writeframes(np.round(signal * 32_767).astype("<i2").tobytes())
        return path

    return write


@pytest.fixture
def librosa() -> Any:
    return pytest.importorskip("librosa")


def _named(extractor: Any, clip: Path) -> dict[str, float]:
    """One clip's features by column name."""
    (row,) = extractor.fit([clip]).transform([clip])
    return dict(zip(extractor.get_feature_names_out(), row.tolist(), strict=True))


# --- what every extractor promises ------------------------------------------------


@pytest.mark.usefixtures("librosa")
@pytest.mark.filterwarnings("ignore:n_fft=:UserWarning")
@pytest.mark.filterwarnings("ignore:Trying to estimate tuning:UserWarning")
@pytest.mark.parametrize("name", CLASSICAL)
def test_every_clip_gives_one_finite_row_as_wide_as_its_names(
    name: str, write_clip: WriteClip
) -> None:
    clips = [write_clip(signal) for signal in SIGNALS.values()]
    extractor = AUDIO_FEATURES.create(name)
    rows = extractor.fit(clips).transform(clips)
    names = extractor.get_feature_names_out()
    assert rows.shape == (len(clips), len(names))
    assert rows.dtype == np.float32
    assert len(set(names)) == len(names)
    assert np.isfinite(rows).all()
    # A clip without samples has no frames, and that pools to zeros.
    assert not rows[list(SIGNALS).index("empty")].any()


@pytest.mark.parametrize("name", CLASSICAL)
def test_no_clips_give_no_rows_of_the_usual_width(name: str) -> None:
    extractor = AUDIO_FEATURES.create(name)
    rows = extractor.fit([]).transform([])
    assert rows.shape == (0, len(extractor.get_feature_names_out()))
    assert rows.dtype == np.float32


def test_a_wrong_statistic_fails_when_the_extractor_is_fitted() -> None:
    with pytest.raises(ConfigurationError, match="unknown pooling statistic"):
        MfccExtractor(stats=("mean", "mode")).fit([])


@pytest.mark.parametrize(
    ("extractor", "module"),
    [
        (MfccExtractor(), "librosa"),
        (PitchExtractor(), "librosa"),
        (FormantExtractor(method="praat"), "parselmouth"),
    ],
    ids=["spectral", "pitch", "praat"],
)
def test_a_missing_library_names_the_extra_to_install(
    extractor: Any, module: str, write_clip: WriteClip, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = write_clip(_tone(220.0))
    block_imports(monkeypatch, module)
    with pytest.raises(MissingDependencyError, match=r"tulip-dialect\[audio\]") as excinfo:
        extractor.transform([clip])
    assert excinfo.value.module == module


# --- spectral features ------------------------------------------------------------


@pytest.mark.usefixtures("librosa")
class TestSpectralValues:
    def test_the_centroid_of_a_tone_is_its_frequency(self, write_clip: WriteClip) -> None:
        values = _named(SpectralCentroidExtractor(), write_clip(_tone(1000.0)))
        assert values["spectral_centroid_mean"] == pytest.approx(1000.0, rel=0.05)

    def test_the_energy_of_a_tone_is_its_root_mean_square(self, write_clip: WriteClip) -> None:
        # The median ignores the few frames that reach past the ends of the clip.
        values = _named(RmsEnergyExtractor(stats=("median",)), write_clip(_tone(220.0)))
        assert values == {"rms_median": pytest.approx(0.5 / np.sqrt(2), rel=0.01)}

    def test_a_tone_crosses_zero_twice_in_each_period(self, write_clip: WriteClip) -> None:
        values = _named(ZeroCrossingRateExtractor(stats=("median",)), write_clip(_tone(1000.0)))
        assert values == {"zcr_median": pytest.approx(2 * 1000.0 / SAMPLE_RATE, rel=0.05)}

    def test_the_strongest_pitch_class_of_a_tone_is_its_note(self, write_clip: WriteClip) -> None:
        # 220 Hz is an A, the tenth pitch class counting from C.
        values = _named(ChromaExtractor(stats=("mean",)), write_clip(_tone(220.0)))
        assert max(values, key=lambda name: values[name]) == "chroma_9_mean"

    def test_the_strongest_mel_band_follows_the_tone(
        self, librosa: Any, write_clip: WriteClip
    ) -> None:
        extractor = MelSpectrogramExtractor(stats=("mean",))
        # Band i peaks at centre i + 1: the first and last edges belong to no band.
        centres = librosa.mel_frequencies(n_mels=66, fmin=0.0, fmax=SAMPLE_RATE / 2)[1:-1]
        for frequency in (220.0, 1000.0):
            (row,) = extractor.transform([write_clip(_tone(frequency))])
            assert centres[row.argmax()] == pytest.approx(frequency, rel=0.1)

    def test_the_mel_scale_keeps_the_loudness_of_the_clip(self, write_clip: WriteClip) -> None:
        extractor = MelSpectrogramExtractor(stats=("mean",))
        loud, quiet = extractor.transform(
            [write_clip(_tone(1000.0)), write_clip(_tone(1000.0, amplitude=0.05))]
        )
        # A tenth of the amplitude is 20 dB less, not the same shape again.
        assert loud.max() - quiet.max() == pytest.approx(20.0, abs=0.5)

    def test_deltas_follow_the_plain_coefficients(self, write_clip: WriteClip) -> None:
        # Noise that gets steadily louder: 26 dB over the clip, or 0.83 dB a frame.
        # The first coefficient is the sum of the 128 mel bands in dB over
        # sqrt(128), so it climbs by 0.83 * sqrt(128) a frame, at a steady rate.
        ramp = np.geomspace(0.05, 1.0, SAMPLE_RATE // 2)
        clip = write_clip(_noise(amplitude=0.2) * ramp)
        plain = _named(MfccExtractor(stats=("median",)), clip)
        both = _named(MfccExtractor(add_deltas=True, stats=("median",)), clip)
        assert len(plain) == 13
        assert len(both) == 39
        assert {name: both[name] for name in plain} == plain
        climb = 20 * np.log10(ramp[-1] / ramp[0]) / (ramp.size / 256) * np.sqrt(128)
        assert both["mfcc_delta_0_median"] == pytest.approx(climb, rel=0.15)
        assert both["mfcc_delta2_0_median"] == pytest.approx(0.0, abs=climb / 5)


# --- pitch ------------------------------------------------------------------------


@pytest.mark.usefixtures("librosa")
class TestPitch:
    def test_a_tone_has_its_own_pitch(self, write_clip: WriteClip) -> None:
        values = _named(PitchExtractor(), write_clip(_tone(220.0)))
        for name in ("f0_mean", "f0_min", "f0_max"):
            assert values[name] == pytest.approx(220.0, rel=0.02)
        # librosa 0.10 takes the first frame for unvoiced.
        assert values["voiced_ratio"] > 0.95

    def test_the_statistics_describe_a_change_of_pitch(self, write_clip: WriteClip) -> None:
        clip = write_clip(np.concatenate([_tone(150.0), _tone(300.0)]))
        values = _named(PitchExtractor(), clip)
        assert values["f0_min"] == pytest.approx(150.0, rel=0.02)
        assert values["f0_max"] == pytest.approx(300.0, rel=0.02)
        assert values["f0_range"] == pytest.approx(values["f0_max"] - values["f0_min"], abs=0.01)
        assert values["f0_mean"] == pytest.approx(225.0, rel=0.1)
        assert values["f0_std"] == pytest.approx(75.0, rel=0.1)

    def test_silence_lowers_the_voiced_ratio_but_not_the_pitch(self, write_clip: WriteClip) -> None:
        clip = write_clip(np.concatenate([_tone(220.0), np.zeros(SAMPLE_RATE // 2)]))
        values = _named(PitchExtractor(), clip)
        assert values["f0_mean"] == pytest.approx(220.0, rel=0.02)
        assert values["voiced_ratio"] == pytest.approx(0.5, abs=0.1)

    def test_a_clip_without_a_voice_gives_zeros(self, write_clip: WriteClip) -> None:
        clips = [write_clip(np.zeros(SAMPLE_RATE // 2)), write_clip(_noise())]
        assert not PitchExtractor().transform(clips).any()

    def test_a_short_clip_is_padded_to_one_window(self, write_clip: WriteClip) -> None:
        extractor = PitchExtractor()
        short = _tone(220.0)[:1000]
        padded = np.pad(short, (0, extractor.frame_length - short.size))
        alone, by_hand = extractor.transform([write_clip(short), write_clip(padded)])
        assert alone[0] > 0.0
        assert np.array_equal(alone, by_hand)


# --- formants ---------------------------------------------------------------------


class TestFormantMethods:
    @pytest.mark.parametrize("method", ["praat", "lpc"])
    def test_both_methods_find_the_resonances_of_a_vowel(
        self, method: str, write_clip: WriteClip
    ) -> None:
        if method == "praat":
            pytest.importorskip("parselmouth")
        extractor = FormantExtractor(method=method, n_formants=2)
        values = _named(extractor, write_clip(_vowel()))
        assert list(values) == ["f1_mean", "f2_mean", "f1_std", "f2_std"]
        assert values["f1_mean"] == pytest.approx(VOWEL_F1, rel=0.08)
        assert values["f2_mean"] == pytest.approx(VOWEL_F2, rel=0.08)

    def test_auto_uses_praat_when_it_is_installed(self, write_clip: WriteClip) -> None:
        pytest.importorskip("parselmouth")
        clips = [write_clip(_vowel())]
        auto, praat, lpc = (
            FormantExtractor(method=method).transform(clips) for method in ("auto", "praat", "lpc")
        )
        assert np.array_equal(auto, praat)
        assert not np.array_equal(auto, lpc)

    def test_auto_falls_back_to_lpc_without_praat(
        self, write_clip: WriteClip, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clips = [write_clip(_vowel())]
        lpc = FormantExtractor(method="lpc").transform(clips)
        monkeypatch.setattr(optional, "is_available", lambda module: module != "parselmouth")
        assert np.array_equal(FormantExtractor(method="auto").transform(clips), lpc)

    def test_an_unknown_method_is_refused(self, write_clip: WriteClip) -> None:
        with pytest.raises(ConfigurationError, match="unknown formant method 'burg'"):
            FormantExtractor(method="burg").transform([write_clip(_vowel())])

    def test_praat_gets_at_least_one_window_of_samples(self, write_clip: WriteClip) -> None:
        # Praat can kill the process on a clip of one or two samples. A clip of
        # that length here would end the whole test run if the padding were lost,
        # so this checks the padding on a length that Praat survives.
        pytest.importorskip("parselmouth")
        extractor = FormantExtractor(method="praat")
        short = _tone(220.0)[:200]
        padded = np.pad(short, (0, extractor.frame_length - short.size))
        alone, by_hand = extractor.transform([write_clip(short), write_clip(padded)])
        assert np.array_equal(alone, by_hand)


class TestLpcFormants:
    def test_each_frame_of_a_vowel_shows_its_resonances(self) -> None:
        frames = lpc_formant_frames(_vowel(), SAMPLE_RATE)
        assert frames.shape == (1 + (SAMPLE_RATE // 2 - 400) // 160, 3)
        assert np.nanmedian(frames, axis=0) == pytest.approx([VOWEL_F1, VOWEL_F2, 2600.0], rel=0.08)

    def test_frames_much_quieter_than_the_loudest_are_undefined(self) -> None:
        signal = np.concatenate([_vowel(), 0.01 * _vowel()])
        frames = lpc_formant_frames(signal, SAMPLE_RATE)
        assert np.isfinite(frames[:40, :2]).all()
        assert np.isnan(frames[-40:]).all()

    def test_resonances_outside_the_range_are_dropped(self) -> None:
        frames = lpc_formant_frames(_vowel(), SAMPLE_RATE, max_formant_hz=1000.0)
        assert np.nanmax(frames) < 1000.0
        frames = lpc_formant_frames(_vowel(), SAMPLE_RATE, min_formant_hz=1000.0)
        assert np.nanmin(frames) > 1000.0

    def test_no_resonance_is_sharp_enough_for_a_tiny_bandwidth(self) -> None:
        assert np.isnan(lpc_formant_frames(_vowel(), SAMPLE_RATE, max_bandwidth_hz=1e-6)).all()

    def test_silence_has_no_formants(self) -> None:
        frames = lpc_formant_frames(np.zeros(800), SAMPLE_RATE)
        assert frames.shape == (3, 3)
        assert np.isnan(frames).all()

    def test_a_signal_without_samples_has_no_frames(self) -> None:
        assert lpc_formant_frames(np.zeros(0), SAMPLE_RATE, n_formants=2).shape == (0, 2)

    def test_a_short_signal_is_padded_to_one_frame(self) -> None:
        short = _vowel()[:200]
        frames = lpc_formant_frames(short, SAMPLE_RATE)
        assert frames.shape == (1, 3)
        padded = lpc_formant_frames(np.pad(short, (0, 200)), SAMPLE_RATE)
        assert np.array_equal(frames, padded, equal_nan=True)

    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            ({"frame_length": 0}, "frame_length and hop_length must be positive"),
            ({"hop_length": -1}, "frame_length and hop_length must be positive"),
            ({"n_formants": 0}, "n_formants must be positive"),
            ({"lpc_order": 1}, "lpc_order must be at least 2"),
        ],
    )
    def test_invalid_settings_are_refused(self, settings: dict[str, int], message: str) -> None:
        with pytest.raises(ConfigurationError, match=message):
            lpc_formant_frames(_vowel(), SAMPLE_RATE, **settings)


# --- pooling ----------------------------------------------------------------------


class TestPooling:
    def test_each_statistic_is_one_block_in_the_order_of_the_names(self) -> None:
        frames = np.array([[1.0, 10.0], [2.0, 10.0], [6.0, 40.0]])
        stats = ("max", "mean", "std", "median", "min")
        pooled = pool_features(frames, stats)
        assert pooled.dtype == np.float32
        assert dict(
            zip(pooled_feature_names(["a", "b"], stats), pooled.tolist(), strict=True)
        ) == pytest.approx(
            {
                "a_max": 6.0,
                "b_max": 40.0,
                "a_mean": 3.0,
                "b_mean": 20.0,
                "a_std": np.sqrt(14 / 3),
                "b_std": np.sqrt(200),
                "a_median": 2.0,
                "b_median": 10.0,
                "a_min": 1.0,
                "b_min": 10.0,
            }
        )

    def test_the_default_is_the_mean_and_then_the_deviation(self) -> None:
        assert pool_features(np.array([[1.0], [3.0]])).tolist() == [2.0, 1.0]
        assert pooled_feature_names(["a"]) == ["a_mean", "a_std"]

    def test_undefined_frames_are_ignored_column_by_column(self) -> None:
        frames = np.array([[1.0, np.nan], [np.nan, np.nan], [3.0, np.nan]])
        assert pool_features(frames).tolist() == [2.0, 0.0, 1.0, 0.0]

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_infinite_values_do_not_reach_a_model(self) -> None:
        frames = np.array([[np.inf, -np.inf], [1.0, 1.0]])
        assert pool_features(frames, ("max", "min")).tolist() == [0.0, 1.0, 1.0, 0.0]

    def test_no_frames_pool_to_zeros(self) -> None:
        assert pool_features(np.zeros((0, 3)), ("mean", "max")).tolist() == [0.0] * 6

    def test_a_flat_track_is_one_dimension(self) -> None:
        assert pool_features(np.array([1.0, 2.0, 6.0]), ("mean",)).tolist() == [3.0]

    def test_a_statistic_may_be_a_bare_name(self) -> None:
        assert pool_features(np.array([[1.0], [3.0]]), "max").tolist() == [3.0]
        assert pooled_feature_names(["a"], "max") == ["a_max"]

    def test_a_cube_of_frames_is_refused(self) -> None:
        with pytest.raises(DataError, match=r"1-D or 2-D, got shape \(2, 2, 2\)"):
            pool_features(np.zeros((2, 2, 2)))

    @pytest.mark.parametrize(
        ("stats", "message"),
        [((), "at least one pooling statistic"), (("mean", "mode"), r"\['mode'\]")],
    )
    def test_invalid_statistics_are_refused(self, stats: tuple[str, ...], message: str) -> None:
        with pytest.raises(ConfigurationError, match=message):
            pool_features(np.zeros((2, 2)), stats)
        with pytest.raises(ConfigurationError, match=message):
            pooled_feature_names(["a"], stats)
