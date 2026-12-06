"""Tests for the transcription bridge (fully offline; the ASR engine is faked)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import block_imports
from tulip.core.exceptions import DataError, MissingDependencyError
from tulip.core.types import DialectLabels, Sample
from tulip.data.reading import read_samples
from tulip.data.transcribe import (
    TranscribeConfig,
    TranscriptCache,
    transcribe_samples,
    write_transcribed_manifest,
)


class _FakeAsr:
    """Counts calls and returns a transcript derived from the file name."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, path: Path) -> str:
        self.calls += 1
        return f"transkrypcja {path.stem}"


def _clip(tmp_path: Path, name: str, payload: bytes = b"RIFFfake") -> Path:
    path = tmp_path / f"{name}.wav"
    path.write_bytes(payload)
    return path


def _sample(sample_id: str, audio: Path | None, dialect: str = "podhale") -> Sample:
    return Sample(
        id=sample_id,
        text=None if audio is not None else "tekst",
        audio_path=audio,
        speaker_id=f"spk-{sample_id}",
        labels=DialectLabels(dialect=dialect),
        source="test",
    )


def test_transcribes_audio_samples_and_keeps_labels(tmp_path: Path) -> None:
    asr = _FakeAsr()
    samples = [_sample("a", _clip(tmp_path, "a")), _sample("b", _clip(tmp_path, "b", b"RIFFother"))]

    out = transcribe_samples(samples, asr=asr)

    assert [s.text for s in out] == ["transkrypcja a", "transkrypcja b"]
    assert asr.calls == 2
    assert all(s.audio_path is not None for s in out)  # both modalities kept
    assert all(s.labels.dialect == "podhale" for s in out)
    assert all(s.metadata["transcribed_by"] for s in out)
    assert all(s.metadata["transcription_language"] == "pl" for s in out)


def test_samples_without_audio_are_skipped(tmp_path: Path) -> None:
    asr = _FakeAsr()
    out = transcribe_samples([_sample("t", None), _sample("a", _clip(tmp_path, "a"))], asr=asr)
    assert len(out) == 1
    assert out[0].id == "a"


def test_cache_makes_the_second_run_free(tmp_path: Path) -> None:
    config = TranscribeConfig(cache_dir=tmp_path / "cache")
    samples = [_sample("a", _clip(tmp_path, "a"))]

    first = _FakeAsr()
    transcribe_samples(samples, config, asr=first)
    assert first.calls == 1

    second = _FakeAsr()
    out = transcribe_samples(samples, config, asr=second)
    assert second.calls == 0  # served from the on-disk cache
    assert out[0].text == "transkrypcja a"


def test_cache_key_changes_with_audio_checkpoint_and_language() -> None:
    base = TranscriptCache.key(b"clip", checkpoint="c1", language="pl")
    assert TranscriptCache.key(b"other", checkpoint="c1", language="pl") != base
    assert TranscriptCache.key(b"clip", checkpoint="c2", language="pl") != base
    assert TranscriptCache.key(b"clip", checkpoint="c1", language="de") != base


def test_manifest_round_trips_through_read_samples(tmp_path: Path) -> None:
    asr = _FakeAsr()
    out = transcribe_samples([_sample("a", _clip(tmp_path, "a"))], asr=asr)
    manifest = write_transcribed_manifest(out, tmp_path / "corpus")

    loaded = list(read_samples(manifest))
    assert len(loaded) == 1
    assert loaded[0].text == "transkrypcja a"
    assert loaded[0].labels.dialect == "podhale"
    assert loaded[0].audio_path is not None
    assert loaded[0].speaker_id == "spk-a"


def test_missing_audio_file_raises_cleanly(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="cannot read audio"):
        transcribe_samples([_sample("a", tmp_path / "missing.wav")], asr=_FakeAsr())


def test_default_engine_needs_the_speech_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    block_imports(monkeypatch, "transformers")
    with pytest.raises(MissingDependencyError, match=r"tulip-dialect\[speech\]"):
        transcribe_samples([_sample("a", _clip(tmp_path, "a"))])


def test_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError):
        TranscribeConfig(bogus=1)  # type: ignore[call-arg]


def test_cli_data_transcribe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from tulip.cli.app import app

    # A tiny audio corpus as a samples JSONL.
    corpus = tmp_path / "audio.jsonl"
    samples = [_sample("a", _clip(tmp_path, "a")), _sample("b", _clip(tmp_path, "b"))]
    corpus.write_text("\n".join(s.model_dump_json() for s in samples) + "\n", encoding="utf-8")
    monkeypatch.setattr("tulip.data.transcribe._build_whisper_asr", lambda config: _FakeAsr())

    result = CliRunner().invoke(
        app,
        ["data", "transcribe", str(corpus), "--out", str(tmp_path / "out"), "--limit", "1"],
    )
    assert result.exit_code == 0, result.output
    assert "transcribed corpus" in result.output
    loaded = list(read_samples(tmp_path / "out" / "manifest.jsonl"))
    assert len(loaded) == 1
    assert loaded[0].text == "transkrypcja a"


# --------------------------------------------- audio paths that survive the move


def _transcribe_cli(*args: str) -> Any:
    from typer.testing import CliRunner

    from tulip.cli.app import app

    return CliRunner().invoke(app, ["data", "transcribe", *args])


def _bigos_style_corpus(root: Path, speakers: list[str]) -> None:
    """A manifest naming its clips as ``clips/<name>``, as an audio fetch writes it."""
    (root / "clips").mkdir(parents=True)
    rows = ["id,text,speaker_id,audio_path"]
    for index, speaker in enumerate(speakers):
        name = f"c{index}.wav"
        (root / "clips" / name).write_bytes(f"RIFF{index}".encode())
        rows.append(f"s{index},tekst,{speaker},clips/{name}")
    (root / "manifest.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_relative_audio_paths_resolve_from_the_new_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The bug: cwd-relative paths were written as they were, then resolved
    # against the new manifest's folder, naming files that do not exist.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus" / "clips").mkdir(parents=True)
    (tmp_path / "corpus" / "clips" / "a.wav").write_bytes(b"RIFFa")
    sample = _sample("a", Path("corpus/clips/a.wav")).model_copy(update={"text": "tekst"})

    manifest = write_transcribed_manifest([sample], Path("out"))

    record = json.loads(manifest.read_text(encoding="utf-8"))
    assert record["audio_path"] == "../corpus/clips/a.wav"
    loaded = list(read_samples(Path("out")))
    assert loaded[0].audio_path is not None
    assert loaded[0].audio_path.is_file()


def test_a_clip_inside_the_output_folder_is_named_from_it(tmp_path: Path) -> None:
    (tmp_path / "out" / "clips").mkdir(parents=True)
    clip = tmp_path / "out" / "clips" / "a.wav"
    clip.write_bytes(b"RIFFa")
    sample = _sample("a", clip).model_copy(update={"text": "tekst"})

    manifest = write_transcribed_manifest([sample], tmp_path / "out")

    assert json.loads(manifest.read_text(encoding="utf-8"))["audio_path"] == "clips/a.wav"


def test_a_clip_with_no_relative_path_is_written_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On Windows a clip on another drive has no path relative to the output.
    def no_relative_path(path: object, start: object = None) -> str:
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr("tulip.data.transcribe.os.path.relpath", no_relative_path)
    clip = _clip(tmp_path, "a")
    sample = _sample("a", clip).model_copy(update={"text": "tekst"})

    manifest = write_transcribed_manifest([sample], tmp_path / "out")

    written = json.loads(manifest.read_text(encoding="utf-8"))["audio_path"]
    assert written == clip.resolve().as_posix()


def test_cli_transcribes_a_fetched_manifest_named_from_its_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The documented call: tulip data transcribe data/raw/bigos/manifest.csv --out ...
    monkeypatch.chdir(tmp_path)
    _bigos_style_corpus(tmp_path / "corpus", ["s1", "s2"])
    monkeypatch.setattr("tulip.data.transcribe._build_whisper_asr", lambda config: _FakeAsr())

    result = _transcribe_cli("corpus/manifest.csv", "--out", "asr", "--limit", "5")

    assert result.exit_code == 0, result.output
    loaded = list(read_samples(Path("asr")))
    assert len(loaded) == 2
    assert all(s.audio_path is not None and s.audio_path.is_file() for s in loaded)


def test_cli_reads_a_registered_corpus_such_as_common_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A Common Voice release is not a manifest, so only its loader can read it.
    corpus = tmp_path / "raw" / "common_voice_pl"
    (corpus / "clips").mkdir(parents=True)
    rows = ["client_id\tpath\tsentence"]
    for index, speaker in enumerate(["cv-1", "cv-2"]):
        (corpus / "clips" / f"pl_{index}.mp3").write_bytes(f"mp3-{index}".encode())
        rows.append(f"{speaker}\tpl_{index}.mp3\tZdanie {index}.")
    (corpus / "validated.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setattr("tulip.data.transcribe._build_whisper_asr", lambda config: _FakeAsr())

    result = _transcribe_cli(
        "--dataset",
        "common_voice_pl",
        "--root",
        str(tmp_path / "raw"),
        "--out",
        str(tmp_path / "asr"),
    )

    assert result.exit_code == 0, result.output
    loaded = list(read_samples(tmp_path / "asr"))
    assert [s.text for s in loaded] == ["transkrypcja pl_0", "transkrypcja pl_1"]
    assert all(s.audio_path is not None and s.audio_path.is_file() for s in loaded)
    assert all(s.labels.family == "standard" for s in loaded)


def test_cli_limit_picks_across_speakers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _bigos_style_corpus(tmp_path / "corpus", ["a", "a", "a", "b"])
    monkeypatch.setattr("tulip.data.transcribe._build_whisper_asr", lambda config: _FakeAsr())

    result = _transcribe_cli(
        str(tmp_path / "corpus" / "manifest.csv"), "--out", str(tmp_path / "asr"), "--limit", "2"
    )

    assert result.exit_code == 0, result.output
    assert sorted(s.speaker_id for s in read_samples(tmp_path / "asr")) == ["a", "b"]


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["corpus.jsonl", "--dataset", "common_voice_pl"], id="both"),
        pytest.param([], id="neither"),
    ],
)
def test_cli_needs_exactly_one_way_to_name_the_corpus(args: list[str], tmp_path: Path) -> None:
    result = _transcribe_cli(*args, "--out", str(tmp_path / "asr"))

    assert result.exit_code == 1
    assert "name the audio corpus once" in result.output


def test_cli_rejects_an_unknown_corpus_name(tmp_path: Path) -> None:
    result = _transcribe_cli("--dataset", "no_such_corpus", "--out", str(tmp_path / "asr"))

    assert result.exit_code == 1
    assert "no_such_corpus" in result.output


def _link_folder(link: Path, target: Path) -> None:
    """Make ``link`` a directory junction (Windows) or symlink to ``target``, or skip.

    A junction needs no special rights on Windows, unlike a symlink.
    """
    import os

    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this platform does not let the test link a folder")


def test_an_output_folder_reached_through_a_link_still_names_real_clips(tmp_path: Path) -> None:
    # Windows drops '..' by text before following a junction, so a path made
    # relative to the link's target would climb out of the wrong folder.
    clip = tmp_path / "proj" / "data" / "c" / "x.wav"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"RIFFx")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "proj" / "deep").mkdir()
    out = tmp_path / "proj" / "deep" / "out"
    _link_folder(out, tmp_path / "elsewhere")
    sample = _sample("x", clip).model_copy(update={"text": "tekst"})

    write_transcribed_manifest([sample], out)

    loaded = list(read_samples(out))
    assert loaded[0].audio_path is not None
    assert loaded[0].audio_path.is_file()
    assert loaded[0].audio_path.read_bytes() == b"RIFFx"


def test_a_symlinked_clip_keeps_its_own_name(tmp_path: Path) -> None:
    # DVC and git-annex keep clips as symlinks into a store of hash-named
    # files; the clip's own name is what a split fingerprint reads.
    store = tmp_path / "store" / "3f9a12"
    store.parent.mkdir()
    store.write_bytes(b"RIFFx")
    (tmp_path / "corpus" / "clips").mkdir(parents=True)
    clip = tmp_path / "corpus" / "clips" / "abc.wav"
    try:
        clip.symlink_to(store)
    except OSError:
        pytest.skip("this platform does not let the test create a symlink")
    sample = _sample("x", clip).model_copy(update={"text": "tekst"})

    manifest = write_transcribed_manifest([sample], tmp_path / "out")

    written = json.loads(manifest.read_text(encoding="utf-8"))["audio_path"]
    assert written == "../corpus/clips/abc.wav"


def _common_voice_text_only(root: Path, clips: list[str]) -> None:
    """A Common Voice release TSV naming two clips, with only ``clips`` on disk."""
    corpus = root / "common_voice_pl"
    (corpus / "clips").mkdir(parents=True)
    for name in clips:
        (corpus / "clips" / name).write_bytes(b"mp3")
    (corpus / "validated.tsv").write_text(
        "client_id\tpath\tsentence\ncv-1\ta.mp3\tJeden.\ncv-2\tb.mp3\tDwa.\n", encoding="utf-8"
    )


def test_cli_skips_samples_whose_clip_was_never_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _common_voice_text_only(tmp_path / "raw", ["a.mp3"])
    monkeypatch.setattr("tulip.data.transcribe._build_whisper_asr", lambda config: _FakeAsr())

    result = _transcribe_cli(
        "--dataset",
        "common_voice_pl",
        "--root",
        str(tmp_path / "raw"),
        "--out",
        str(tmp_path / "asr"),
    )

    assert result.exit_code == 0, result.output
    assert "skipping 1 sample(s)" in result.output
    assert [s.text for s in read_samples(tmp_path / "asr")] == ["transkrypcja a"]


def test_cli_explains_a_corpus_with_no_clips_on_disk(tmp_path: Path) -> None:
    # A plain `tulip data download common_voice_pl` fetches only the TSV.
    _common_voice_text_only(tmp_path / "raw", [])

    result = _transcribe_cli(
        "--dataset",
        "common_voice_pl",
        "--root",
        str(tmp_path / "raw"),
        "--out",
        str(tmp_path / "asr"),
    )

    assert result.exit_code == 1
    assert "fetch the clips" in result.output


def test_cli_refuses_root_with_a_corpus_path(tmp_path: Path) -> None:
    result = _transcribe_cli(
        "corpus.jsonl", "--root", str(tmp_path), "--out", str(tmp_path / "asr")
    )

    assert result.exit_code == 1
    assert "--root only applies with --dataset" in result.output


# ------------------------------------------------ the reference transcript


def test_the_reference_transcript_is_kept_and_round_trips(tmp_path: Path) -> None:
    sample = _sample("a", _clip(tmp_path, "a")).model_copy(update={"text": "Baca się pyto."})

    out = transcribe_samples([sample], asr=_FakeAsr())
    write_transcribed_manifest(out, tmp_path / "asr")

    assert out[0].metadata["reference_text"] == "Baca się pyto."
    loaded = list(read_samples(tmp_path / "asr"))
    assert loaded[0].metadata["reference_text"] == "Baca się pyto."
    assert loaded[0].text == "transkrypcja a"


def test_retranscribing_keeps_the_original_human_reference(tmp_path: Path) -> None:
    sample = _sample("a", _clip(tmp_path, "a")).model_copy(update={"text": "Baca się pyto."})
    first = transcribe_samples([sample], asr=_FakeAsr())

    second = transcribe_samples(first, TranscribeConfig(checkpoint="another/model"), asr=_FakeAsr())

    assert second[0].metadata["reference_text"] == "Baca się pyto."
    assert second[0].metadata["transcribed_by"] == "another/model"


def test_an_asr_transcript_is_never_taken_as_a_reference(tmp_path: Path) -> None:
    # A sample transcribed before references were kept has ASR text only.
    sample = _sample("a", _clip(tmp_path, "a")).model_copy(
        update={"text": "old asr output", "metadata": {"transcribed_by": "old/model"}}
    )

    out = transcribe_samples([sample], asr=_FakeAsr())

    assert "reference_text" not in out[0].metadata


def test_cli_report_scores_the_transcripts_against_their_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "clips").mkdir(parents=True)
    (corpus / "clips" / "c0.wav").write_bytes(b"RIFF0")
    (corpus / "clips" / "c1.wav").write_bytes(b"RIFF1")
    (corpus / "manifest.csv").write_text(
        "id,text,speaker_id,audio_path\n"
        "s0,Transkrypcja c0.,a,clips/c0.wav\n"  # matches once normalised
        "s1,zupełnie inne słowa,b,clips/c1.wav\n",  # 3 words, all wrong
        encoding="utf-8",
    )
    monkeypatch.setattr("tulip.data.transcribe._build_whisper_asr", lambda config: _FakeAsr())
    report = tmp_path / "report.json"

    result = _transcribe_cli(
        str(corpus / "manifest.csv"), "--out", str(tmp_path / "asr"), "--report", str(report)
    )

    assert result.exit_code == 0, result.output
    assert "WER 60.0%" in result.output
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert (payload["scored"], payload["words"], payload["word_errors"]) == (2, 5, 3)
    assert [entry["id"] for entry in payload["samples"]] == ["s0", "s1"]


def test_cli_report_without_references_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "audio.jsonl"
    corpus.write_text(_sample("a", _clip(tmp_path, "a")).model_dump_json() + "\n", encoding="utf-8")
    monkeypatch.setattr("tulip.data.transcribe._build_whisper_asr", lambda config: _FakeAsr())
    report = tmp_path / "report.json"

    result = _transcribe_cli(str(corpus), "--out", str(tmp_path / "asr"), "--report", str(report))

    assert result.exit_code == 0, result.output
    assert "no sample had a reference" in result.output
    assert json.loads(report.read_text(encoding="utf-8"))["wer"] is None
