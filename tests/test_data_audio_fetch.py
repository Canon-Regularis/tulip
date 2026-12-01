"""Tests for audio fetch: materialising Hub clips for bigos and common_voice_pl.

Every test runs offline: the ``datasets`` library is stubbed with in-memory
records, and BIGOS's tarball fetch is stubbed with a local archive.

The two loaders get their clips differently, and the fakes mirror that. Common
Voice streams with decoding disabled (``Audio(decode=False)``), so each record
carries the clip's original encoded ``bytes`` and the loader writes them
verbatim, needing no audio extra. BIGOS cannot: its dataset branch is a loading
script that ``datasets>=4`` refuses to run, so the loader streams the Hub's
parquet conversion, which carries no audio column at all, and pulls the bytes
from the per-subset release tarball keyed on ``audiopath_bigos``. The
decoded-``array`` fallback is exercised directly against ``write_hub_clip``.
"""

from __future__ import annotations

import io
import sys
import wave
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from conftest import block_imports
from tulip.core.exceptions import ConfigurationError, DataError, MissingDependencyError
from tulip.data import DATASETS
from tulip.data.loaders._hub_audio import write_hub_clip
from tulip.data.loaders.bigos import DEFAULT_HF_DATASET

if TYPE_CHECKING:
    from pathlib import Path

#: BIGOS-shaped records as the Hub's parquet conversion serves them: transcript,
#: speaker, and the clip's *name*. That conversion carries no audio column, so the
#: bytes come from the release tarball keyed on ``audiopath_bigos``.
BIGOS_AUDIO_RECORDS: list[dict[str, object]] = [
    {
        "ref_orig": "Pierwsze audio.",
        "speaker_id": "spk-1",
        "dataset": "sub-a",
        "audioname": "clip0",
        "audiopath_bigos": "clip0.wav",
    },
    {
        "ref_orig": "Drugie audio.",
        "speaker_id": "spk-2",
        "dataset": "sub-a",
        "audioname": "clip1",
        "audiopath_bigos": "clip1.wav",
    },
]

#: Clip bytes the fake tarball serves, keyed by member name.
BIGOS_TAR_PAYLOAD: dict[str, bytes] = {
    "clip0.wav": b"RIFF-clip0-fake",
    "clip1.wav": b"RIFF-clip1-fake",
}

#: Common-Voice-shaped Hub records: original mp3 bytes plus transcript and accent.
CV_AUDIO_RECORDS: list[dict[str, object]] = [
    {
        "client_id": "cv-spk-1",
        "sentence": "Pierwsze zdanie.",
        "path": "common_voice_pl_1.mp3",
        "accents": "Małopolska",
        "audio": {"path": "common_voice_pl_1.mp3", "bytes": b"mp3-1"},
    },
    {
        "client_id": "",  # no speaker: skipped (splitting needs a speaker id)
        "sentence": "Bez mówcy.",
        "path": "common_voice_pl_2.mp3",
        "accents": "",
        "audio": {"path": "common_voice_pl_2.mp3", "bytes": b"mp3-2"},
    },
    {
        "client_id": "cv-spk-2",
        "sentence": "Trzecie zdanie.",
        "path": "common_voice_pl_3.mp3",
        "accents": "",
        "audio": {"path": "common_voice_pl_3.mp3", "bytes": b"mp3-3"},
    },
]


class _FakeHubStream:
    """A minimal streaming ``IterableDataset`` stand-in.

    Records the ``cast_column`` request (so a test can assert decoding was
    disabled) and yields the fixed records.
    """

    def __init__(self, records: list[dict[str, object]], calls: SimpleNamespace) -> None:
        self._records = records
        self._calls = calls

    def cast_column(self, name: str, feature: object) -> _FakeHubStream:
        self._calls.cast = (name, feature)
        return self

    def __iter__(self):
        return iter(self._records)


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch, records: list[dict[str, object]]
) -> SimpleNamespace:
    """Stub the ``datasets`` library so ``load_dataset`` streams ``records``."""
    calls = SimpleNamespace(args=None, cast=None)

    def load_dataset(name, config=None, *, split, streaming, revision=None):
        calls.args = (name, config, split, streaming)
        calls.revision = revision
        return _FakeHubStream(records, calls)

    module = ModuleType("datasets")
    module.load_dataset = load_dataset
    module.Audio = lambda **kwargs: ("Audio", kwargs)  # feature stub the cast records
    monkeypatch.setitem(sys.modules, "datasets", module)
    return calls


def _install_fake_tarball(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload: dict[str, bytes] | None = None,
    *,
    unreachable: tuple[str, ...] = (),
) -> SimpleNamespace:
    """Stub ``huggingface_hub`` so BIGOS audio comes from a local tarball.

    Mirrors the real release layout: a flat ``.tar.gz`` whose member names are
    exactly the ``audiopath_bigos`` values, which is how the loader matches
    clips to records. Every subset shares the one archive, except those named
    in ``unreachable``, whose fetch fails as a dropped connection would.
    """
    import tarfile

    payload = BIGOS_TAR_PAYLOAD if payload is None else payload
    archive = tmp_path / "fake-bigos.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, blob in payload.items():
            member = tarfile.TarInfo(name)
            member.size = len(blob)
            tar.addfile(member, io.BytesIO(blob))

    calls = SimpleNamespace(requested=[], archive=archive)

    def hf_hub_download(repo_id, filename, *, repo_type=None, revision=None):
        calls.requested.append((repo_id, filename, repo_type))
        if any(filename.startswith(f"data/{subset}/") for subset in unreachable):
            raise OSError(f"connection reset while fetching {filename}")
        return str(archive)

    module = ModuleType("huggingface_hub")
    module.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return calls


class TestWriteHubClip:
    def test_raw_bytes_are_passed_through_with_their_suffix(self, tmp_path: Path) -> None:
        payload = b"FLACblob"
        name = write_hub_clip({"bytes": payload, "path": "orig.flac"}, tmp_path, "sample-2")
        assert name == "sample-2.flac"
        assert (tmp_path / name).read_bytes() == payload

    def test_byte_suffix_is_preserved_even_when_unusual(self, tmp_path: Path) -> None:
        # The bytes are unchanged, so keeping the real container is more honest
        # than forcing .wav; a content-sniffing decoder reads it regardless.
        name = write_hub_clip({"bytes": b"blob", "path": "orig.weird"}, tmp_path, "s")
        assert name == "s.weird"

    def test_extensionless_bytes_default_to_wav(self, tmp_path: Path) -> None:
        name = write_hub_clip({"bytes": b"blob", "path": "no_extension"}, tmp_path, "s")
        assert name == "s.wav"

    def test_decoded_array_fallback_is_written_as_readable_wav(self, tmp_path: Path) -> None:
        audio = {"array": [0.0, 0.5, -0.5], "sampling_rate": 16_000, "path": "x.wav"}
        name = write_hub_clip(audio, tmp_path, "sample-1")
        assert name == "sample-1.wav"
        with wave.open(str(tmp_path / name)) as handle:
            assert handle.getnchannels() == 1
            assert handle.getsampwidth() == 2
            assert handle.getframerate() == 16_000
            assert handle.getnframes() == 3

    def test_multichannel_array_is_downmixed_not_interleaved(self, tmp_path: Path) -> None:
        # A stereo (n, 2) decode must yield n mono frames, not 2n interleaved.
        audio = {"array": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], "sampling_rate": 8_000}
        name = write_hub_clip(audio, tmp_path, "stereo")
        with wave.open(str(tmp_path / name)) as handle:
            assert handle.getnchannels() == 1
            assert handle.getnframes() == 3

    def test_stem_is_sanitised(self, tmp_path: Path) -> None:
        # A stem ending in an audio extension with odd characters must not yield
        # "id.wav.wav" or a filesystem-hostile name.
        name = write_hub_clip(
            {"array": [0.0], "sampling_rate": 8_000, "path": "a.wav"}, tmp_path, "clip 1!.wav"
        )
        assert name == "clip_1_.wav"

    def test_non_mapping_audio_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(DataError, match="datasets Audio mapping"):
            write_hub_clip(None, tmp_path, "s")

    def test_payloadless_audio_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(DataError, match="neither 'bytes' nor a decoded"):
            write_hub_clip({"path": "x.wav"}, tmp_path, "s")


class TestBigosAudioFetch:
    def test_audio_is_fetched_from_the_per_subset_release_tarball(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, BIGOS_AUDIO_RECORDS)
        tar = _install_fake_tarball(monkeypatch, tmp_path)

        DATASETS.create("bigos").download(tmp_path / "bigos", audio=True)

        # The crux: the parquet conversion the loader streams has no audio
        # column, so clips come from the release tarball for that subset/split,
        # and only the subsets actually wanted are fetched.
        assert tar.requested == [(DEFAULT_HF_DATASET, "data/sub-a/train.tar.gz", "dataset")]

    def test_audio_download_writes_clips_and_round_trips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        root = tmp_path / "bigos"

        DATASETS.create("bigos").download(root, audio=True)

        clips = sorted((root / "clips").glob("*.wav"))
        assert len(clips) == 2
        samples = list(DATASETS.create("bigos").load(root))
        assert len(samples) == 2
        assert samples[0].text == "Pierwsze audio."
        assert samples[0].audio_path is not None
        assert samples[0].audio_path.is_file()  # the manifest path resolves to a real clip
        assert samples[0].audio_path.parent == root / "clips"
        assert samples[0].audio_path.read_bytes() == b"RIFF-clip0-fake"  # tar bytes verbatim

    def test_clips_absent_from_the_tarball_are_dropped_not_dangled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A manifest row whose clip never materialised would fail validation
        # later with a missing-file error; the row must be dropped instead.
        _install_fake_hub(monkeypatch, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path, {"clip0.wav": b"RIFF-clip0-fake"})
        root = tmp_path / "bigos"

        DATASETS.create("bigos").download(root, audio=True)

        samples = list(DATASETS.create("bigos").load(root))
        assert [s.text for s in samples] == ["Pierwsze audio."]
        assert samples[0].audio_path is not None
        assert samples[0].audio_path.is_file()

    def test_text_mode_writes_no_audio_column_or_clips(
        self, fake_bigos_hub: SimpleNamespace, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        DATASETS.create("bigos").download(root)  # default: text only
        assert not (root / "clips").exists()
        header = (root / "manifest.csv").read_text(encoding="utf-8").splitlines()[0]
        assert "audio_path" not in header

    def test_audio_download_respects_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        root = tmp_path / "bigos"
        DATASETS.create("bigos").download(root, audio=True, limit=1)
        assert len(list((root / "clips").glob("*.wav"))) == 1


class TestCommonVoiceAudioFetch:
    def test_audio_download_disables_decoding(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = _install_fake_hub(monkeypatch, CV_AUDIO_RECORDS)
        DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True, limit=1)
        assert calls.args == ("fsicoli/common_voice_17_0", "pl", "train", True)
        assert calls.cast == ("audio", ("Audio", {"decode": False}))

    def test_audio_download_writes_clips_text_and_labels(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, CV_AUDIO_RECORDS)
        root = tmp_path / "cv"
        loader = DATASETS.create("common_voice_pl", accent_to_dialect={"małopolska": "podhale"})

        loader.download(root, audio=True, limit=10)

        # Original mp3 bytes are written verbatim under their real extension.
        assert len(list((root / "clips").glob("*.mp3"))) == 2
        samples = list(
            DATASETS.create("common_voice_pl", accent_to_dialect={"małopolska": "podhale"}).load(
                root
            )
        )
        # The speaker-less middle record is dropped, leaving two.
        assert [s.speaker_id for s in samples] == ["cv-spk-1", "cv-spk-2"]
        assert samples[0].text == "Pierwsze zdanie."
        assert samples[0].audio_path is not None and samples[0].audio_path.is_file()
        assert samples[0].audio_path.read_bytes() == b"mp3-1"
        assert samples[0].labels.dialect == "podhale"  # mapped accent survives the round trip
        assert samples[1].labels.dialect is None  # blank accent stays standard

    def test_audio_download_respects_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, CV_AUDIO_RECORDS)
        root = tmp_path / "cv"
        DATASETS.create("common_voice_pl").download(root, audio=True, limit=1)
        # limit counts written rows, and the first record has a speaker.
        assert len(list((root / "clips").glob("*.mp3"))) == 1

    def test_empty_audio_stream_leaves_no_partial_tsv(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, [])
        root = tmp_path / "cv"
        with pytest.raises(DataError, match="produced no samples"):
            DATASETS.create("common_voice_pl").download(root, audio=True)
        assert not (root / "validated.tsv").exists()

    def test_audio_download_rejects_unknown_options(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, CV_AUDIO_RECORDS)
        with pytest.raises(ConfigurationError, match="unknown option"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True, codec="opus")

    def test_audio_download_needs_the_hf_extra(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        block_imports(monkeypatch, "datasets")
        with pytest.raises(MissingDependencyError, match=r"tulip-dialect\[hf\]"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True)


class TestAudioFetchFailureCleanup:
    def test_midstream_error_removes_tsv_and_clips_as_a_tulip_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A record whose audio has no payload raises mid-stream (after the first
        # good clip was written). The partial TSV and the orphan clip must both
        # be cleaned, and a bare library error must surface as a TulipError so
        # download_datasets' per-corpus handler catches it.
        records = [
            dict(CV_AUDIO_RECORDS[0]),
            {
                "client_id": "cv-spk-9",
                "sentence": "x",
                "path": "bad.mp3",
                "audio": {"path": "b.mp3"},
            },
        ]
        _install_fake_hub(monkeypatch, records)
        root = tmp_path / "cv"
        with pytest.raises(DataError):
            DATASETS.create("common_voice_pl").download(root, audio=True)
        assert not (root / "validated.tsv").exists()
        assert list((root / "clips").glob("*")) == []  # the one good clip was cleaned up

    def test_bigos_failed_tarball_removes_the_clips_this_run_extracted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Same guarantee for bigos: sub-a's tarball yields a clip, then sub-b's
        # fetch fails. Neither a manifest nor that orphan clip may remain.
        records = [
            dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
            dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
        ]
        _install_fake_hub(monkeypatch, records)
        calls = _install_fake_tarball(monkeypatch, tmp_path, unreachable=("sub-b",))
        root = tmp_path / "bigos"
        with pytest.raises(DataError, match="sub-b"):
            DATASETS.create("bigos").download(root, audio=True)
        assert [filename for _, filename, _ in calls.requested] == [
            "data/sub-a/train.tar.gz",
            "data/sub-b/train.tar.gz",
        ]
        assert not (root / "manifest.csv").exists()
        assert list((root / "clips").glob("*")) == []

    def test_bigos_corrupt_tarball_is_a_tulip_error_and_leaves_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A truncated download is a library error from tarfile, which must
        # surface as a DataError so download_datasets' per-corpus handler sees it.
        _install_fake_hub(monkeypatch, BIGOS_AUDIO_RECORDS)
        calls = _install_fake_tarball(monkeypatch, tmp_path)
        calls.archive.write_bytes(b"not a gzip stream")
        root = tmp_path / "bigos"
        with pytest.raises(DataError, match="mid-stream"):
            DATASETS.create("bigos").download(root, audio=True)
        assert not (root / "manifest.csv").exists()
        assert list((root / "clips").glob("*")) == []

    def test_bigos_failed_refetch_keeps_an_earlier_fetchs_clips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A re-fetch that rewrites clip0 and then fails must not delete it: the
        # manifest from the earlier, successful fetch still names that clip.
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

        _install_fake_hub(
            monkeypatch,
            [
                dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
                dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
            ],
        )
        _install_fake_tarball(monkeypatch, tmp_path, unreachable=("sub-b",))
        with pytest.raises(DataError):
            DATASETS.create("bigos", subsets=["sub-a", "sub-b"]).download(root, audio=True)

        assert sorted(p.name for p in (root / "clips").glob("*")) == ["clip0.wav"]
        texts = [s.text for s in DATASETS.create("bigos").load(root)]
        assert texts == ["Pierwsze audio."]


class TestDownloadDatasetsAudioCapability:
    def test_audio_dropped_for_loaders_without_support(self) -> None:
        from tulip.data.download import _options_for

        class NoAudio:
            pass

        class WithAudio:
            supports_audio_fetch = True

        assert _options_for(NoAudio(), {"audio": True, "limit": 5}) == {"limit": 5}
        # Even an explicit audio=False is dropped for a non-supporting loader, so
        # a public-API caller cannot trip its unknown-option guard.
        assert _options_for(NoAudio(), {"audio": False, "limit": 5}) == {"limit": 5}
        assert _options_for(WithAudio(), {"audio": True, "limit": 5}) == {
            "audio": True,
            "limit": 5,
        }

    def test_original_options_are_not_mutated(self) -> None:
        from tulip.data.download import _options_for

        class NoAudio:
            pass

        shared = {"audio": True, "limit": 3}
        _options_for(NoAudio(), shared)
        assert shared == {"audio": True, "limit": 3}  # the per-loader copy is isolated

    def test_batch_download_materialises_audio_for_supporting_loader(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from tulip.data import DownloadStatus, download_datasets

        _install_fake_hub(monkeypatch, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        reports = download_datasets(["bigos"], tmp_path, options={"audio": True})
        assert reports[0].status is DownloadStatus.DOWNLOADED
        assert len(list((tmp_path / "bigos" / "clips").glob("*.wav"))) == 2


class TestCliDownloadAudio:
    def test_download_audio_flag_writes_clips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from typer.testing import CliRunner

        from tulip.cli.app import app

        _install_fake_hub(monkeypatch, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        result = CliRunner().invoke(
            app, ["data", "download", "bigos", "--audio", "--root", str(tmp_path)]
        )
        assert result.exit_code == 0, result.output
        assert len(list((tmp_path / "bigos" / "clips").glob("*.wav"))) == 2


class TestBigosSubsetAccumulation:
    def test_fetching_one_subset_keeps_another_subsets_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Audio ships one tarball per source corpus, so a corpus gets assembled a
        # few subsets at a time. Rewriting the whole manifest each run made every
        # fetch silently discard the previous one.
        root = tmp_path / "bigos"
        first = [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")]
        second = [dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b")]

        _install_fake_hub(monkeypatch, first)
        _install_fake_tarball(monkeypatch, tmp_path, {"clip0.wav": b"RIFF-clip0-fake"})
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

        _install_fake_hub(monkeypatch, second)
        _install_fake_tarball(monkeypatch, tmp_path, {"clip1.wav": b"RIFF-clip1-fake"})
        DATASETS.create("bigos", subsets=["sub-b"]).download(root, audio=True)

        subsets = sorted(s.metadata.get("subset") for s in DATASETS.create("bigos").load(root))
        assert subsets == ["sub-a", "sub-b"]

    def test_unscoped_fetch_still_replaces_the_manifest(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Without a subset filter the fetch is authoritative, so a re-run must
        # not accumulate stale rows forever.
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path, {"clip0.wav": b"RIFF-clip0-fake"})
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

        _install_fake_hub(monkeypatch, [dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b")])
        _install_fake_tarball(monkeypatch, tmp_path, {"clip1.wav": b"RIFF-clip1-fake"})
        DATASETS.create("bigos").download(root, audio=True)  # no subsets: replaces

        subsets = sorted(s.metadata.get("subset") for s in DATASETS.create("bigos").load(root))
        assert subsets == ["sub-b"]


class TestBigosFailedFetchKeepsTheEarlierManifest:
    """A failed subset-scoped fetch must leave an earlier, good manifest alone.

    The manifest holds every subset fetched so far, so losing it on one bad run
    would throw away all the earlier runs' work.
    """

    @staticmethod
    def _fetch_sub_a(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root: Path) -> None:
        _install_fake_hub(monkeypatch, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

    def test_a_fetch_whose_clips_are_all_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        self._fetch_sub_a(monkeypatch, tmp_path, root)

        _install_fake_hub(monkeypatch, [dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b")])
        _install_fake_tarball(monkeypatch, tmp_path, {"unrelated.wav": b"RIFF"})
        with pytest.raises(DataError, match="extracted no clips"):
            DATASETS.create("bigos", subsets=["sub-b"]).download(root, audio=True)

        assert [s.text for s in DATASETS.create("bigos").load(root)] == ["Pierwsze audio."]
        assert sorted(p.name for p in (root / "clips").glob("*")) == ["clip0.wav"]

    def test_a_failure_while_the_manifest_is_written(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The new manifest is complete but cannot be swapped in. The earlier one
        # stays, the clip this run added goes, and the clip it re-wrote stays.
        from pathlib import Path as RealPath

        root = tmp_path / "bigos"
        self._fetch_sub_a(monkeypatch, tmp_path, root)
        before = (root / "manifest.csv").read_bytes()

        real_replace = RealPath.replace

        def replace(self: RealPath, target: RealPath) -> RealPath:
            if RealPath(target).name == "manifest.csv":
                raise PermissionError("manifest.csv is open in another program")
            return real_replace(self, target)

        monkeypatch.setattr(RealPath, "replace", replace)
        _install_fake_hub(
            monkeypatch,
            [
                dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
                dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
            ],
        )
        _install_fake_tarball(monkeypatch, tmp_path)
        with pytest.raises(DataError, match="another program"):
            DATASETS.create("bigos", subsets=["sub-a", "sub-b"]).download(root, audio=True)

        assert (root / "manifest.csv").read_bytes() == before
        assert sorted(p.name for p in root.iterdir()) == ["clips", "manifest.csv"]
        assert sorted(p.name for p in (root / "clips").glob("*")) == ["clip0.wav"]

    def test_a_text_fetch_that_yields_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        DATASETS.create("bigos", subsets=["sub-a"]).download(root)
        before = (root / "manifest.csv").read_bytes()

        _install_fake_hub(monkeypatch, [])
        with pytest.raises(DataError, match="no samples"):
            DATASETS.create("bigos", subsets=["sub-c"]).download(root)

        assert (root / "manifest.csv").read_bytes() == before
        assert sorted(p.name for p in root.iterdir()) == ["manifest.csv"]


class TestRemovingOnFailure:
    def test_a_file_that_cannot_be_removed_does_not_stop_the_rest(self, tmp_path: Path) -> None:
        from tulip.data.loaders._stream import removing_on_failure

        stuck = tmp_path / "stuck"  # a non-empty directory: unlink raises OSError
        stuck.mkdir()
        (stuck / "inner").write_bytes(b"x")
        loose = tmp_path / "loose.wav"
        loose.write_bytes(b"RIFF")

        with (
            pytest.raises(DataError, match="mid-stream: boom"),
            removing_on_failure([stuck, loose], source="test"),
        ):
            raise ValueError("boom")

        assert stuck.is_dir()
        assert not loose.exists()
