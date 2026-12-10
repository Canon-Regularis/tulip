"""Generated corpora: safe to share between runs, and private to an isolated run."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tulip.config.schemas import ComponentConfig, ExperimentConfig
from tulip.data._wav import write_int16_pcm_wav
from tulip.data.registry import DATASETS
from tulip.evaluation.leaderboard import _isolated

if TYPE_CHECKING:
    from pathlib import Path

_SIGNAL = np.sin(np.linspace(0.0, 20.0, 800))


def test_rewriting_the_same_clip_leaves_the_file_alone(tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    write_int16_pcm_wav(clip, _SIGNAL, 16_000)
    os.utime(clip, ns=(1_000_000_000, 1_000_000_000))  # an old, recognisable mtime

    write_int16_pcm_wav(clip, _SIGNAL, 16_000)

    assert clip.stat().st_mtime_ns == 1_000_000_000


def test_a_changed_clip_is_replaced_without_leaving_a_temporary_file(tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    write_int16_pcm_wav(clip, _SIGNAL, 16_000)
    first = clip.read_bytes()

    write_int16_pcm_wav(clip, _SIGNAL * 0.5, 16_000)

    assert clip.read_bytes() != first
    assert [path.name for path in tmp_path.iterdir()] == ["clip.wav"]


def test_only_the_synthetic_loaders_generate_their_corpus() -> None:
    generated = {name for name in DATASETS.names() if DATASETS.get(name).generates_corpus}
    assert generated == {"synthetic", "synthetic_audio"}


def _config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "iso",
            "task": "audio",
            "data": {
                "datasets": [
                    {"name": "synthetic_audio", "params": {"seed": 7}},
                    {"name": "dialektarium"},
                ]
            },
            "features": [{"name": "mfcc"}],
            "model": {"name": "logistic_regression"},
            "output_dir": str(tmp_path / "declared"),
        }
    )


def test_an_isolated_run_generates_its_corpus_inside_the_build_tree(tmp_path: Path) -> None:
    build = tmp_path / "build"
    isolated = _isolated(_config(tmp_path), build)

    assert isolated.output_dir == build
    generated, acquired = isolated.data.datasets
    assert generated == ComponentConfig(
        name="synthetic_audio",
        params={"seed": 7, "root": str((build / "iso" / "raw" / "synthetic_audio").absolute())},
    )
    # An acquired corpus can only be read from where it was acquired.
    assert acquired == ComponentConfig(name="dialektarium")


def test_isolation_leaves_the_original_config_untouched(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _isolated(config, tmp_path / "build")
    assert config.data.datasets[0].params == {"seed": 7}


@pytest.mark.slow
def test_an_isolated_synthetic_audio_build_writes_nothing_under_data_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tulip.data.builder import DatasetBuilder

    pytest.importorskip("librosa")
    monkeypatch.chdir(tmp_path)  # the declared data root is the relative data/raw
    config = _isolated(_config(tmp_path), tmp_path / "build")
    config = config.model_copy(
        update={
            "data": config.data.model_copy(
                update={
                    "datasets": [config.data.datasets[0]],
                    "clean": False,
                    "deduplicate": False,
                    "min_text_chars": 0,
                }
            )
        }
    )
    DatasetBuilder(config.data).build(config.split, target=config.target)
    assert not (tmp_path / "data").exists()
    assert any((tmp_path / "build" / "iso" / "raw" / "synthetic_audio" / "audio").glob("*.wav"))
