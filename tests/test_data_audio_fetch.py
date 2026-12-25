"""Tests for audio fetch: materialising Hub clips for bigos and common_voice_pl.

Every test runs offline. Both corpora are loading-script datasets that
``datasets>=4`` refuses to run, so neither loader streams audio. Each reads its
transcripts first and then pulls the clips it wants out of the raw release
archives with ``huggingface_hub``, and the fakes mirror that:

* BIGOS streams the Hub's parquet conversion (``datasets`` is stubbed with
  in-memory records), which names each clip in ``audiopath_bigos``, and fetches
  one ``.tar.gz`` per source corpus (``huggingface_hub`` is stubbed with a local
  archive).
* Common Voice fetches a split's release TSV and its ``.tar`` shards from the
  mirror (``huggingface_hub`` is stubbed with an in-memory file map).
"""

from __future__ import annotations

import io
import sys
import tarfile
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from conftest import FakeBigosHub, block_imports, install_fake_bigos_hub
from tulip.core.exceptions import ConfigurationError, DataError, MissingDependencyError
from tulip.data import DATASETS
from tulip.data.loaders._hub_audio import FETCHED_LEDGER
from tulip.data.loaders.bigos import DEFAULT_HF_DATASET
from tulip.data.loaders.common_voice import CV_MIRROR_REPO, CV_MIRROR_REVISION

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

#: The columns of a real Common Voice 17 release TSV.
CV_HEADER = [
    "client_id",
    "path",
    "sentence_id",
    "sentence",
    "sentence_domain",
    "up_votes",
    "down_votes",
    "age",
    "gender",
    "accents",
    "variant",
    "locale",
    "segment",
]

#: Release-TSV rows. The middle one has no speaker, so it is skipped: splitting
#: needs a speaker id. The first sentence carries quotes, which release TSVs do
#: not escape.
CV_ROWS: list[dict[str, str]] = [
    {
        "client_id": "cv-spk-1",
        "path": "common_voice_pl_1.mp3",
        "sentence": 'Pierwsze "zdanie".',
        "age": "twenties",
        "accents": "Małopolska",
        "locale": "pl",
    },
    {"client_id": "", "path": "common_voice_pl_2.mp3", "sentence": "Bez mówcy.", "locale": "pl"},
    {
        "client_id": "cv-spk-2",
        "path": "common_voice_pl_3.mp3",
        "sentence": "Trzecie zdanie.",
        "locale": "pl",
    },
]

#: Clip bytes, keyed by the release ``path`` they belong to.
CV_CLIPS: dict[str, bytes] = {
    "common_voice_pl_1.mp3": b"mp3-1",
    "common_voice_pl_2.mp3": b"mp3-2",
    "common_voice_pl_3.mp3": b"mp3-3",
}

CV_TRAIN_SHARD = "audio/pl/train/pl_train_0.tar"


def _clip_names(clips_dir: Path) -> list[str]:
    """The clip files in a clips folder, sorted, leaving out the fetch ledger."""
    return sorted(p.name for p in clips_dir.iterdir() if p.name != FETCHED_LEDGER)


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, records: list[dict[str, object]]
) -> FakeBigosHub:
    """Serve ``records`` as BIGOS transcript TSVs from a fake ``huggingface_hub``."""
    return install_fake_bigos_hub(monkeypatch, tmp_path, records)


def _install_fake_tarball(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload: dict[str, bytes] | None = None,
    *,
    unreachable: tuple[str, ...] = (),
) -> FakeBigosHub:
    """Give the fake BIGOS repository its audio tarball.

    Mirrors the real release layout: a flat ``.tar.gz`` whose member names are
    exactly the ``audiopath_bigos`` values, which is how the loader matches
    clips to records. Every subset shares the one archive, except those named
    in ``unreachable``, whose fetch fails as a dropped connection would. The
    tarball fetch log starts afresh.
    """
    payload = BIGOS_TAR_PAYLOAD if payload is None else payload
    archive = tmp_path / "fake-bigos.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, blob in payload.items():
            member = tarfile.TarInfo(name)
            member.size = len(blob)
            tar.addfile(member, io.BytesIO(blob))
    fake = install_fake_bigos_hub(monkeypatch, tmp_path)
    fake.tarball = archive
    fake.unreachable = unreachable
    fake.requested = []
    return fake


def _tar_bytes(payload: dict[str, bytes], folder: str) -> bytes:
    """An uncompressed tar holding ``payload`` under ``folder/``, as CV shards do."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, blob in payload.items():
            member = tarfile.TarInfo(f"{folder}/{name}")
            member.size = len(blob)
            tar.addfile(member, io.BytesIO(blob))
    return buffer.getvalue()


def _release_tsv(rows: list[dict[str, str]], header: list[str]) -> bytes:
    """A release TSV: tab separated, unquoted, every column present."""
    lines = ["\t".join(header)]
    lines += ["\t".join(row.get(column, "") for column in header) for row in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _install_fake_cv_mirror(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    rows: list[dict[str, str]] | None = None,
    shards: dict[str, dict[str, bytes]] | None = None,
    header: list[str] | None = None,
    unreachable: tuple[str, ...] = (),
) -> SimpleNamespace:
    """Stub ``huggingface_hub`` as the Common Voice mirror's file tree.

    Serves the train split's release TSV and one ``.tar`` per entry in
    ``shards`` (path -> clips), next to files the loader must ignore: another
    split's shard and the loading script. A fetch of a path in ``unreachable``
    fails as a dropped connection would, and a path not in the tree fails as a
    404 does. ``calls.files`` can be edited after install to corrupt a file.
    ``calls.revisions`` records the revision each Hub call asked for.
    """
    shards = {CV_TRAIN_SHARD: CV_CLIPS} if shards is None else shards
    files: dict[str, bytes] = {
        "transcript/pl/train.tsv": _release_tsv(
            CV_ROWS if rows is None else rows, CV_HEADER if header is None else header
        ),
        "audio/pl/dev/pl_dev_0.tar": _tar_bytes({"dev-only.mp3": b"dev"}, "pl_dev_0"),
        "common_voice_17_0.py": b"# loading script",
    }
    for path, clips in shards.items():
        files[path] = _tar_bytes(clips, path.rsplit("/", 1)[-1].removesuffix(".tar"))
    calls = SimpleNamespace(requested=[], files=files, revisions=[])

    def hf_hub_download(repo_id, filename, *, repo_type=None, revision=None):
        assert (repo_id, repo_type) == (CV_MIRROR_REPO, "dataset")
        calls.requested.append(filename)
        calls.revisions.append(("download", revision))
        if filename in unreachable:
            raise OSError(f"connection reset while fetching {filename}")
        if filename not in calls.files:
            raise FileNotFoundError(f"404 Client Error: entry not found: {filename}")
        local = tmp_path / "hub-cache" / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(calls.files[filename])
        return str(local)

    def list_repo_files(repo_id, *, repo_type=None, revision=None):
        calls.revisions.append(("list", revision))
        return list(calls.files)

    module = ModuleType("huggingface_hub")
    module.hf_hub_download = hf_hub_download
    module.list_repo_files = list_repo_files
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return calls


class TestBigosAudioFetch:
    def test_audio_is_fetched_from_the_per_subset_release_tarball(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        tar = _install_fake_tarball(monkeypatch, tmp_path)

        DATASETS.create("bigos").download(tmp_path / "bigos", audio=True)

        # The crux: the parquet conversion the loader streams has no audio
        # column, so clips come from the release tarball for that subset/split,
        # and only the subsets actually wanted are fetched.
        assert tar.requested == [(DEFAULT_HF_DATASET, "data/sub-a/train.tar.gz", "dataset")]

    def test_audio_download_writes_clips_and_round_trips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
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
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path, {"clip0.wav": b"RIFF-clip0-fake"})
        root = tmp_path / "bigos"

        DATASETS.create("bigos").download(root, audio=True)

        samples = list(DATASETS.create("bigos").load(root))
        assert [s.text for s in samples] == ["Pierwsze audio."]
        assert samples[0].audio_path is not None
        assert samples[0].audio_path.is_file()

    def test_text_mode_writes_no_audio_column_or_clips(
        self, fake_bigos_hub: FakeBigosHub, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        DATASETS.create("bigos").download(root)  # default: text only
        assert not (root / "clips").exists()
        header = (root / "manifest.csv").read_text(encoding="utf-8").splitlines()[0]
        assert "audio_path" not in header

    def test_audio_download_respects_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        root = tmp_path / "bigos"
        DATASETS.create("bigos").download(root, audio=True, limit=1)
        assert len(list((root / "clips").glob("*.wav"))) == 1


class TestCommonVoiceAudioFetch:
    def test_audio_comes_from_the_release_tsv_and_tar_shard_without_datasets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The crux: the mirror is a loading-script dataset that datasets>=4
        # cannot run, so the plain release files are fetched instead and
        # datasets is never imported.
        block_imports(monkeypatch, "datasets")
        calls = _install_fake_cv_mirror(monkeypatch, tmp_path)
        DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True)
        assert calls.requested == ["transcript/pl/train.tsv", CV_TRAIN_SHARD]

    def test_every_hub_call_reads_the_pinned_mirror_commit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # main can move under a later edit of the mirror; a commit cannot.
        calls = _install_fake_cv_mirror(monkeypatch, tmp_path)
        DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True)
        assert calls.revisions == [
            ("download", CV_MIRROR_REVISION),
            ("list", CV_MIRROR_REVISION),
            ("download", CV_MIRROR_REVISION),
        ]

    def test_a_chosen_revision_reaches_every_hub_call(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = _install_fake_cv_mirror(monkeypatch, tmp_path)
        DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True, revision="abc123")
        assert {revision for _, revision in calls.revisions} == {"abc123"}
        assert len(calls.revisions) == 3

    def test_audio_download_writes_clips_text_labels_and_metadata(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_cv_mirror(monkeypatch, tmp_path)
        root = tmp_path / "cv"
        loader = DATASETS.create("common_voice_pl", accent_to_dialect={"małopolska": "podhale"})

        loader.download(root, audio=True, limit=10)

        # Clips keep their release names and bytes. The speaker-less row's clip
        # is not extracted.
        assert _clip_names(root / "clips") == [
            "common_voice_pl_1.mp3",
            "common_voice_pl_3.mp3",
        ]
        samples = list(loader.load(root))
        assert [s.speaker_id for s in samples] == ["cv-spk-1", "cv-spk-2"]
        assert samples[0].text == 'Pierwsze "zdanie".'  # unescaped quotes survive
        assert samples[0].audio_path is not None
        assert samples[0].audio_path.read_bytes() == b"mp3-1"
        assert samples[0].labels.dialect == "podhale"  # the mapped accent survives
        assert samples[0].metadata["age"] == "twenties"  # every release column is kept
        assert samples[1].labels.dialect is None  # a blank accent stays standard

    def test_audio_download_respects_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_cv_mirror(monkeypatch, tmp_path)
        root = tmp_path / "cv"
        DATASETS.create("common_voice_pl").download(root, audio=True, limit=1)
        # limit counts rows with a speaker, and the first row has one.
        assert _clip_names(root / "clips") == ["common_voice_pl_1.mp3"]

    def test_clips_absent_from_the_shards_are_dropped_not_dangled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        shards = {CV_TRAIN_SHARD: {"common_voice_pl_1.mp3": b"mp3-1"}}
        _install_fake_cv_mirror(monkeypatch, tmp_path, shards=shards)
        root = tmp_path / "cv"
        DATASETS.create("common_voice_pl").download(root, audio=True)
        samples = list(DATASETS.create("common_voice_pl").load(root))
        assert [s.speaker_id for s in samples] == ["cv-spk-1"]

    def test_clips_spread_over_several_shards_are_all_found(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        shards = {
            "audio/pl/train/pl_train_0.tar": {"common_voice_pl_1.mp3": b"mp3-1"},
            "audio/pl/train/pl_train_1.tar": {"common_voice_pl_3.mp3": b"mp3-3"},
        }
        _install_fake_cv_mirror(monkeypatch, tmp_path, shards=shards)
        root = tmp_path / "cv"
        DATASETS.create("common_voice_pl").download(root, audio=True)
        assert len(list(DATASETS.create("common_voice_pl").load(root))) == 2

    def test_no_further_shard_is_fetched_once_every_clip_is_found(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A shard is hundreds of MB, so fetching one that cannot help is waste.
        shards = {
            "audio/pl/train/pl_train_0.tar": CV_CLIPS,
            "audio/pl/train/pl_train_1.tar": {"other.mp3": b"other"},
        }
        calls = _install_fake_cv_mirror(monkeypatch, tmp_path, shards=shards)
        DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True)
        assert "audio/pl/train/pl_train_1.tar" not in calls.requested

    def test_a_split_without_shards_is_an_error_that_writes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_cv_mirror(monkeypatch, tmp_path, shards={})
        root = tmp_path / "cv"
        with pytest.raises(DataError, match="no audio shards"):
            DATASETS.create("common_voice_pl").download(root, audio=True)
        assert not (root / "validated.tsv").exists()

    def test_a_split_without_a_transcript_is_an_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_cv_mirror(monkeypatch, tmp_path)
        with pytest.raises(DataError, match=r"could not fetch 'transcript/pl/test.tsv'"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True, split="test")

    def test_a_tsv_with_no_speakers_is_an_error_that_writes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_cv_mirror(monkeypatch, tmp_path, rows=[CV_ROWS[1]])
        root = tmp_path / "cv"
        with pytest.raises(DataError, match="no rows with a speaker"):
            DATASETS.create("common_voice_pl").download(root, audio=True)
        assert not (root / "validated.tsv").exists()

    def test_a_tsv_that_is_not_a_release_tsv_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        header = [column for column in CV_HEADER if column != "client_id"]
        _install_fake_cv_mirror(monkeypatch, tmp_path, header=header)
        with pytest.raises(DataError, match="not a Common Voice release TSV"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True)

    def test_audio_download_rejects_unknown_options(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_cv_mirror(monkeypatch, tmp_path)
        with pytest.raises(ConfigurationError, match="unknown option"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True, codec="opus")

    def test_audio_download_needs_the_hf_extra(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        block_imports(monkeypatch, "huggingface_hub")
        with pytest.raises(MissingDependencyError, match=r"tulip-dialect\[hf\]"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True)


class TestAudioFetchFailureCleanup:
    def test_a_failed_shard_removes_the_tsv_and_clips_as_a_tulip_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The first shard yields a clip, then the second cannot be fetched.
        # Neither a TSV nor that orphan clip may remain, and the error must be a
        # TulipError so download_datasets' per-corpus handler catches it.
        second = "audio/pl/train/pl_train_1.tar"
        shards = {
            CV_TRAIN_SHARD: {"common_voice_pl_1.mp3": b"mp3-1"},
            second: {"common_voice_pl_3.mp3": b"mp3-3"},
        }
        _install_fake_cv_mirror(monkeypatch, tmp_path, shards=shards, unreachable=(second,))
        root = tmp_path / "cv"
        with pytest.raises(DataError, match="pl_train_1"):
            DATASETS.create("common_voice_pl").download(root, audio=True)
        assert not (root / "validated.tsv").exists()
        assert list((root / "clips").iterdir()) == []

    def test_a_corrupt_shard_is_a_tulip_error_and_leaves_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The first shard yields a clip, then the second is not a tar at all. A
        # tar cut short just reads as a shorter archive, so garbage is the case
        # that raises.
        second = "audio/pl/train/pl_train_1.tar"
        shards = {
            CV_TRAIN_SHARD: {"common_voice_pl_1.mp3": b"mp3-1"},
            second: {"common_voice_pl_3.mp3": b"mp3-3"},
        }
        calls = _install_fake_cv_mirror(monkeypatch, tmp_path, shards=shards)
        calls.files[second] = b"<html>502 Bad Gateway</html>"
        root = tmp_path / "cv"
        with pytest.raises(DataError, match="mid-stream"):
            DATASETS.create("common_voice_pl").download(root, audio=True)
        assert not (root / "validated.tsv").exists()
        assert list((root / "clips").iterdir()) == []

    def test_bigos_failed_tarball_removes_the_clips_this_run_extracted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Same guarantee for bigos: sub-a's tarball yields a clip, then sub-b's
        # fetch fails. Neither a manifest nor that orphan clip may remain.
        records = [
            dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
            dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
        ]
        _install_fake_hub(monkeypatch, tmp_path, records)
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

    def test_bigos_corrupt_tarball_is_a_tulip_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A truncated download is a library error from tarfile, which must
        # surface as a DataError so download_datasets' per-corpus handler sees it.
        # (Cleanup after a corrupt archive that follows a good one is covered by
        # test_a_corrupt_shard_is_a_tulip_error_and_leaves_nothing.)
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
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
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

        _install_fake_hub(
            monkeypatch,
            tmp_path,
            [
                dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
                dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
            ],
        )
        _install_fake_tarball(monkeypatch, tmp_path, unreachable=("sub-b",))
        with pytest.raises(DataError):
            DATASETS.create("bigos", subsets=["sub-a", "sub-b"]).download(root, audio=True)

        assert _clip_names(root / "clips") == ["clip0.wav"]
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

        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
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

        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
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

        _install_fake_hub(monkeypatch, tmp_path, first)
        _install_fake_tarball(monkeypatch, tmp_path, {"clip0.wav": b"RIFF-clip0-fake"})
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

        _install_fake_hub(monkeypatch, tmp_path, second)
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
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path, {"clip0.wav": b"RIFF-clip0-fake"})
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b")])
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
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

    def test_a_fetch_whose_clips_are_all_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        self._fetch_sub_a(monkeypatch, tmp_path, root)

        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b")])
        _install_fake_tarball(monkeypatch, tmp_path, {"unrelated.wav": b"RIFF"})
        with pytest.raises(DataError, match="extracted no clips"):
            DATASETS.create("bigos", subsets=["sub-b"]).download(root, audio=True)

        assert [s.text for s in DATASETS.create("bigos").load(root)] == ["Pierwsze audio."]
        assert _clip_names(root / "clips") == ["clip0.wav"]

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
            tmp_path,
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
        assert _clip_names(root / "clips") == ["clip0.wav"]

    def test_a_text_fetch_that_yields_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        DATASETS.create("bigos", subsets=["sub-a"]).download(root)
        before = (root / "manifest.csv").read_bytes()

        # sub-c exists but withholds its transcriptions, as BIGOS test splits do.
        withheld = dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-c", ref_orig="")
        _install_fake_hub(monkeypatch, tmp_path, [withheld])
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


class TestSubsetOption:
    """``--subset`` scopes a BIGOS fetch to some source corpora."""

    def test_subsets_are_dropped_for_loaders_without_the_filter(self) -> None:
        from tulip.data.download import _options_for

        class NoFilter:
            supports_audio_fetch = True

        class WithFilter:
            supports_audio_fetch = True
            supports_subset_filter = True

        options = {"audio": True, "subsets": ["sub-a"]}
        assert _options_for(NoFilter(), options) == {"audio": True}
        assert _options_for(WithFilter(), options) == options

    def test_the_download_option_overrides_the_constructor_and_keeps_other_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        records = [
            dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
            dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
        ]
        _install_fake_hub(monkeypatch, tmp_path, records)
        calls = _install_fake_tarball(monkeypatch, tmp_path)
        loader = DATASETS.create("bigos", subsets=["sub-a", "sub-b"])
        loader.download(root, audio=True, subsets=["sub-a"])
        loader.download(root, audio=True, subsets="sub-b")  # a lone name is one subset

        assert [filename for _, filename, _ in calls.requested] == [
            "data/sub-a/train.tar.gz",
            "data/sub-b/train.tar.gz",
        ]
        subsets = sorted(s.metadata.get("subset") for s in DATASETS.create("bigos").load(root))
        assert subsets == ["sub-a", "sub-b"]

    def test_the_cli_flag_reaches_the_loader(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from typer.testing import CliRunner

        from tulip.cli.app import app

        records = [
            dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
            dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
        ]
        _install_fake_hub(monkeypatch, tmp_path, records)
        calls = _install_fake_tarball(monkeypatch, tmp_path)
        result = CliRunner().invoke(
            app,
            ["data", "download", "bigos", "--audio", "--subset", "sub-b", "--root", str(tmp_path)],
        )
        assert result.exit_code == 0, result.output
        assert [filename for _, filename, _ in calls.requested] == ["data/sub-b/train.tar.gz"]
        assert _clip_names(tmp_path / "bigos" / "clips") == ["clip1.wav"]

    def test_the_cli_rejects_a_subset_without_bigos(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from tulip.cli.app import app

        result = CliRunner().invoke(
            app, ["data", "download", "dialektarium", "--subset", "sub-a", "--root", str(tmp_path)]
        )
        assert result.exit_code != 0
        assert "--subset only applies to bigos" in result.output
        assert "corpus acquisition" not in result.output  # nothing was attempted

    def test_a_blank_subset_is_rejected_not_widened_to_every_subset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Dropping the blank name would leave no scope, and an unscoped fetch
        # replaces the whole manifest: the opposite of what was asked.
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        with pytest.raises(ConfigurationError, match="blank"):
            DATASETS.create("bigos").download(tmp_path / "bigos", audio=True, subsets=[" "])

        from typer.testing import CliRunner

        from tulip.cli.app import app

        result = CliRunner().invoke(
            app, ["data", "download", "bigos", "--subset", "", "--root", str(tmp_path)]
        )
        assert result.exit_code != 0
        assert "--subset needs a source corpus name" in result.output

    def test_the_cli_accepts_any_spelling_the_registry_accepts(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from typer.testing import CliRunner

        from tulip.cli.app import app

        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        result = CliRunner().invoke(
            app, ["data", "download", "BIGOS", "--subset", "sub-a", "--root", str(tmp_path)]
        )
        assert result.exit_code == 0, result.output

    def test_named_corpora_are_checked_even_with_all(self, tmp_path: Path) -> None:
        # Named corpora win over --all, so the subset would be silently dropped.
        from typer.testing import CliRunner

        from tulip.cli.app import app

        result = CliRunner().invoke(
            app,
            [
                "data",
                "download",
                "dialektarium",
                "--all",
                "--subset",
                "sub-a",
                "--root",
                str(tmp_path),
            ],
        )
        assert result.exit_code != 0
        assert "--subset only applies to bigos" in result.output


class TestBigosExistingManifestIsReadSafely:
    def _write_manifest(self, root: Path, body: bytes) -> None:
        root.mkdir(parents=True)
        (root / "manifest.csv").write_bytes(body)

    def test_blank_and_ragged_lines_are_skipped(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        self._write_manifest(
            root, b"id,text,speaker_id,subset\r\nold-1,Stary.,spk-9,sub-z\r\n\r\nshort,row\r\n"
        )
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        DATASETS.create("bigos", subsets=["sub-a"]).download(root)
        subsets = sorted(s.metadata.get("subset") for s in DATASETS.create("bigos").load(root))
        assert subsets == ["sub-a", "sub-z"]

    def test_an_unreadable_manifest_is_a_tulip_error_that_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        body = b"id,text,speaker_id,subset\r\nold-1,\xff\xfe,spk-9,sub-z\r\n"
        self._write_manifest(root, body)
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        with pytest.raises(DataError, match="cannot read the existing"):
            DATASETS.create("bigos", subsets=["sub-a"]).download(root)
        assert (root / "manifest.csv").read_bytes() == body


class TestCommonVoiceFailureSafety:
    def test_a_failed_refetch_keeps_the_earlier_tsv_and_clips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "cv"
        _install_fake_cv_mirror(monkeypatch, tmp_path)
        DATASETS.create("common_voice_pl").download(root, audio=True)
        before = (root / "validated.tsv").read_bytes()

        # Fail while the new TSV is being written, after the header: the point
        # where writing in place would already have truncated the good one.
        from tulip.data.loaders import _stream as stream_module

        real_writer = stream_module._writer

        def failing_writer(*args: object) -> object:
            writer = real_writer(*args)
            rows_written = 0

            class Failing:
                def writerow(self, row: object) -> None:
                    nonlocal rows_written
                    if rows_written == 1:
                        raise OSError(28, "No space left on device")
                    rows_written += 1
                    writer.writerow(row)

            return Failing()

        monkeypatch.setattr(stream_module, "_writer", failing_writer)
        _install_fake_cv_mirror(monkeypatch, tmp_path)
        with pytest.raises(DataError, match="No space left"):
            DATASETS.create("common_voice_pl").download(root, audio=True)
        monkeypatch.setattr(stream_module, "_writer", real_writer)

        assert (root / "validated.tsv").read_bytes() == before
        assert len(list(DATASETS.create("common_voice_pl").load(root))) == 2
        assert sorted(p.name for p in root.iterdir()) == ["clips", "validated.tsv"]

    def test_a_transcript_that_is_not_utf8_is_a_tulip_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # download_datasets only catches TulipError, so a raw decode error would
        # abort a whole --all run instead of failing this one corpus.
        calls = _install_fake_cv_mirror(monkeypatch, tmp_path)
        calls.files["transcript/pl/train.tsv"] += b"cv-spk-9\t\xff\xfe.mp3\n"
        with pytest.raises(DataError, match="not a readable release TSV"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", audio=True)

    def test_a_raw_release_tsv_with_a_leading_quote_loads_as_written(self, tmp_path: Path) -> None:
        # Release TSVs are unquoted. Read with csv's default quoting, a sentence
        # that opens with a quote mark swallowed the tabs after it.
        root = tmp_path / "cv"
        root.mkdir()
        rows = [
            dict(CV_ROWS[0], sentence='"Cytat" na początku.'),
            CV_ROWS[2],
        ]
        (root / "validated.tsv").write_bytes(_release_tsv(rows, CV_HEADER))
        samples = list(DATASETS.create("common_voice_pl").load(root))
        assert [s.text for s in samples] == ['"Cytat" na początku.', "Trzecie zdanie."]
        assert samples[0].metadata["age"] == "twenties"


class TestExtractTarClips:
    def test_names_that_could_escape_the_clips_folder_are_never_written(
        self, tmp_path: Path
    ) -> None:
        from tulip.data.loaders._hub_audio import extract_tar_clips

        hostile = ["C:evil.mp3", "..", "a:stream", "sub/inner.mp3"]
        archive = tmp_path / "shard.tar"
        archive.write_bytes(_tar_bytes(dict.fromkeys([*hostile, "ok.mp3"], b"x"), "d"))
        clips = tmp_path / "clips"
        clips.mkdir()
        created: list[Path] = []

        found = extract_tar_clips(archive, [*hostile, "ok.mp3"], clips, created)

        assert found == {"ok.mp3"}
        assert _clip_names(clips) == ["ok.mp3"]
        assert (clips / FETCHED_LEDGER).read_text(encoding="utf-8") == "ok.mp3\n"


class TestLimitedFetchSpansSpeakers:
    """A limited fetch picks across speakers, not the first speaker's rows.

    Release transcripts list each speaker's recordings together, so the first
    N rows used to be one speaker: useless for speaker-disjoint splits.
    """

    def test_common_voice_audio_takes_one_clip_per_speaker_first(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        rows = [
            {"client_id": speaker, "path": f"{speaker}-{n}.mp3", "sentence": f"Zdanie {n}."}
            for speaker, n in [("a", 1), ("a", 2), ("a", 3), ("b", 4), ("b", 5), ("c", 6)]
        ]
        clips = {row["path"]: b"mp3" for row in rows}
        _install_fake_cv_mirror(monkeypatch, tmp_path, rows=rows, shards={CV_TRAIN_SHARD: clips})
        root = tmp_path / "cv"
        DATASETS.create("common_voice_pl").download(root, audio=True, limit=3)
        samples = list(DATASETS.create("common_voice_pl").load(root))
        assert [s.speaker_id for s in samples] == ["a", "b", "c"]
        assert _clip_names(root / "clips") == [
            "a-1.mp3",
            "b-4.mp3",
            "c-6.mp3",
        ]

    def test_bigos_spreads_within_a_subset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        records = [
            dict(BIGOS_AUDIO_RECORDS[0], speaker_id="s1", audioname=f"c{n}", ref_orig=f"Z{n}.")
            for n in range(3)
        ] + [dict(BIGOS_AUDIO_RECORDS[1], speaker_id="s2")]
        _install_fake_hub(monkeypatch, tmp_path, records)
        root = tmp_path / "bigos"
        DATASETS.create("bigos").download(root, limit=2)
        samples = list(DATASETS.create("bigos").load(root))
        assert [s.speaker_id for s in samples] == ["s1", "s2"]

    def test_bigos_fills_subsets_in_order_and_never_touches_later_ones(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Spreading across subsets would pull one whole tarball per subset, so
        # a limit met inside the first subset must not read the second.
        records = [
            dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a", speaker_id="s1"),
            dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-a", speaker_id="s2"),
            dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b", speaker_id="s3"),
        ]
        hub = _install_fake_hub(monkeypatch, tmp_path, records)
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos").download(tmp_path / "bigos", audio=True, limit=2)
        assert hub.read == ["data/sub-a/train.tsv"]
        assert [filename for _, filename, _ in hub.requested] == ["data/sub-a/train.tar.gz"]

    def test_bigos_hub_mode_load_spreads_the_same_way(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        records = [
            dict(BIGOS_AUDIO_RECORDS[0], speaker_id="s1", audioname=f"c{n}", ref_orig=f"Z{n}.")
            for n in range(3)
        ] + [dict(BIGOS_AUDIO_RECORDS[1], speaker_id="s2")]
        _install_fake_hub(monkeypatch, tmp_path, records)
        loader = DATASETS.create("bigos", from_hub=True, limit=2)
        assert [s.speaker_id for s in loader.load(tmp_path)] == ["s1", "s2"]

    def test_bigos_carries_the_limit_into_the_next_subset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # sub-a runs out, so the rest of the limit is spread across sub-b's
        # speakers, and sub-c is never read.
        def record(subset: str, speaker: str, n: int) -> dict[str, object]:
            return dict(
                BIGOS_AUDIO_RECORDS[0],
                dataset=subset,
                speaker_id=speaker,
                audioname=f"{subset}-{n}",
                ref_orig=f"Zdanie {n}.",
            )

        records = [record("sub-a", "s1", 0)]
        records += [record("sub-b", speaker, n) for n, speaker in enumerate("xxxyz")]
        records += [record("sub-c", "q", 0)]
        hub = _install_fake_hub(monkeypatch, tmp_path, records)
        root = tmp_path / "bigos"
        DATASETS.create("bigos").download(root, limit=3)
        speakers = [s.speaker_id for s in DATASETS.create("bigos").load(root)]
        assert speakers == ["s1", "x", "y"]
        assert hub.read == ["data/sub-a/train.tsv", "data/sub-b/train.tsv"]

    def test_bigos_audio_skips_rows_without_a_clip_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A row with text but no clip cannot become an audio sample, so it must
        # not take one of the limited slots.
        nameless = dict(BIGOS_AUDIO_RECORDS[0], speaker_id="s0", audiopath_bigos="")
        _install_fake_hub(monkeypatch, tmp_path, [nameless, BIGOS_AUDIO_RECORDS[1]])
        _install_fake_tarball(monkeypatch, tmp_path)
        root = tmp_path / "bigos"
        DATASETS.create("bigos").download(root, audio=True, limit=1)
        assert _clip_names(root / "clips") == ["clip1.wav"]

    def test_bigos_fallback_ids_do_not_depend_on_the_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Without an audioname, a sample is named by its row in its subset's
        # transcript, so the same row keeps its id across fetches.
        rows = [
            {"dataset": "sub-a", "speaker_id": "s1", "ref_orig": ""},  # no text
            {"dataset": "sub-a", "speaker_id": "s1", "ref_orig": "Pierwsze."},
            {"dataset": "sub-a", "speaker_id": "s2", "ref_orig": "Drugie."},
        ]
        _install_fake_hub(monkeypatch, tmp_path, rows)
        everything = DATASETS.create("bigos", from_hub=True).load(tmp_path)
        limited = DATASETS.create("bigos", from_hub=True, limit=1).load(tmp_path)
        assert [s.id for s in everything] == ["bigos-sub-a-1", "bigos-sub-a-2"]
        assert [s.id for s in limited] == ["bigos-sub-a-1"]
        assert all("_tulip_row" not in s.metadata for s in everything)

    def test_common_voice_picks_only_from_the_shards_it_needs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The mirror cuts shards in transcript order. Spreading over the whole
        # transcript would need a clip from every shard, each hundreds of MB.
        first = [("a", 1), ("a", 2), ("b", 3), ("b", 4)]
        second = [("c", 5), ("c", 6), ("d", 7), ("d", 8)]
        rows = [
            {"client_id": speaker, "path": f"{speaker}{n}.mp3", "sentence": "Zdanie."}
            for speaker, n in first + second
        ]
        shard_2 = "audio/pl/train/pl_train_2.tar"
        shard_10 = "audio/pl/train/pl_train_10.tar"
        shards = {
            shard_2: {f"{s}{n}.mp3": b"mp3" for s, n in first},
            shard_10: {f"{s}{n}.mp3": b"mp3" for s, n in second},
        }
        calls = _install_fake_cv_mirror(monkeypatch, tmp_path, rows=rows, shards=shards)
        root = tmp_path / "cv"
        DATASETS.create("common_voice_pl").download(root, audio=True, limit=3)
        # pl_train_2 comes before pl_train_10 (number order, not name order).
        # Three rows fit in it, so they are spread across its speakers only;
        # spreading over the whole transcript would have reached c in pl_train_10.
        speakers = [s.speaker_id for s in DATASETS.create("common_voice_pl").load(root)]
        assert speakers == ["a", "a", "b"]
        assert shard_10 not in calls.requested

        # A limit the first shard's rows cannot meet widens to the next shard,
        # and is spread across both shards' speakers.
        DATASETS.create("common_voice_pl").download(root, audio=True, limit=6)
        speakers = sorted({s.speaker_id for s in DATASETS.create("common_voice_pl").load(root)})
        assert speakers == ["a", "b", "c", "d"]
        assert shard_10 in calls.requested


class TestRefetchRemovesUnusedClips:
    """A re-fetch leaves exactly the clips its manifests name, and nothing else of its own.

    Only clips tulip fetched (listed in the folder's ledger) are ever removed, and
    only after the new manifest is in place.
    """

    @staticmethod
    def _fetch_cv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root: Path, limit: int) -> None:
        _install_fake_cv_mirror(monkeypatch, tmp_path)
        DATASETS.create("common_voice_pl").download(root, audio=True, limit=limit)

    @staticmethod
    def _tsv_clips(root: Path) -> list[str]:
        lines = (root / "validated.tsv").read_text(encoding="utf-8").splitlines()[1:]
        return sorted(line.split("\t")[CV_HEADER.index("path")] for line in lines)

    def test_a_smaller_common_voice_refetch_leaves_only_its_clips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "cv"
        self._fetch_cv(monkeypatch, tmp_path, root, limit=2)
        assert _clip_names(root / "clips") == ["common_voice_pl_1.mp3", "common_voice_pl_3.mp3"]

        self._fetch_cv(monkeypatch, tmp_path, root, limit=1)

        assert _clip_names(root / "clips") == self._tsv_clips(root) == ["common_voice_pl_1.mp3"]
        ledger = (root / "clips" / FETCHED_LEDGER).read_text(encoding="utf-8")
        assert ledger == "common_voice_pl_1.mp3\n"

    def test_a_smaller_bigos_refetch_leaves_only_its_clips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos").download(root, audio=True)
        assert _clip_names(root / "clips") == ["clip0.wav", "clip1.wav"]

        DATASETS.create("bigos").download(root, audio=True, limit=1)

        named = sorted(
            s.audio_path.name for s in DATASETS.create("bigos").load(root) if s.audio_path
        )
        assert _clip_names(root / "clips") == named == ["clip0.wav"]

    def test_a_subset_refetch_keeps_the_clips_of_other_subsets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)
        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b")])
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos", subsets=["sub-b"]).download(root, audio=True)

        assert _clip_names(root / "clips") == ["clip0.wav", "clip1.wav"]

        # An unscoped fetch replaces the whole manifest, so sub-a's clip goes.
        DATASETS.create("bigos").download(root, audio=True)
        assert _clip_names(root / "clips") == ["clip1.wav"]

    def test_a_failed_refetch_changes_neither_the_clips_nor_the_ledger(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos").download(root, audio=True)
        before = {p.name: p.read_bytes() for p in (root / "clips").iterdir()}

        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-b")])
        _install_fake_tarball(monkeypatch, tmp_path, unreachable=("sub-b",))
        with pytest.raises(DataError):
            DATASETS.create("bigos").download(root, audio=True)

        assert {p.name: p.read_bytes() for p in (root / "clips").iterdir()} == before

    def test_a_clip_placed_by_hand_is_never_removed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The Common Voice docs say to unpack a release into clips/ by hand.
        # Those files are not in the ledger, so a fetch must leave them alone,
        # even one the fetch rewrote with the same bytes.
        root = tmp_path / "cv"
        (root / "clips").mkdir(parents=True)
        (root / "clips" / "hand-placed.mp3").write_bytes(b"mine")
        (root / "clips" / "common_voice_pl_3.mp3").write_bytes(b"mp3-3")
        self._fetch_cv(monkeypatch, tmp_path, root, limit=2)

        self._fetch_cv(monkeypatch, tmp_path, root, limit=1)

        assert _clip_names(root / "clips") == [
            "common_voice_pl_1.mp3",
            "common_voice_pl_3.mp3",
            "hand-placed.mp3",
        ]

    def test_a_clip_another_release_tsv_names_is_kept(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "cv"
        self._fetch_cv(monkeypatch, tmp_path, root, limit=2)
        (root / "dev.tsv").write_bytes(_release_tsv([CV_ROWS[2]], CV_HEADER))

        self._fetch_cv(monkeypatch, tmp_path, root, limit=1)

        assert _clip_names(root / "clips") == ["common_voice_pl_1.mp3", "common_voice_pl_3.mp3"]

    def test_a_text_only_fetch_removes_no_audio(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos").download(root, audio=True)

        DATASETS.create("bigos").download(root)  # text only: no audio_path column

        assert _clip_names(root / "clips") == ["clip0.wav", "clip1.wav"]

    def test_a_leftover_partial_file_is_removed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "cv"
        (root / "clips").mkdir(parents=True)
        (root / "clips" / "common_voice_pl_9.mp3.partial").write_bytes(b"cut short")

        self._fetch_cv(monkeypatch, tmp_path, root, limit=1)

        assert _clip_names(root / "clips") == ["common_voice_pl_1.mp3"]


class TestPruneUnreferencedClips:
    @staticmethod
    def _folder(tmp_path: Path, *names: str, ledger: str | None = None) -> Path:
        clips = tmp_path / "clips"
        clips.mkdir()
        for name in names:
            (clips / name).write_bytes(b"x")
        if ledger is not None:
            (clips / FETCHED_LEDGER).write_text(ledger, encoding="utf-8")
        return clips

    def test_unknown_references_remove_nothing(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import prune_unreferenced_clips

        clips = self._folder(tmp_path, "a.wav", ledger="a.wav\n")

        assert prune_unreferenced_clips(clips, None) == 0
        assert _clip_names(clips) == ["a.wav"]

    def test_names_that_differ_only_in_case_are_the_same_clip(self, tmp_path: Path) -> None:
        # Windows and macOS treat Clip.wav and clip.wav as one file, so a manifest
        # naming either keeps it.
        from tulip.data.loaders._hub_audio import prune_unreferenced_clips

        clips = self._folder(tmp_path, "Clip.wav", ledger="Clip.wav\n")

        assert prune_unreferenced_clips(clips, {"clip.wav"}) == 0
        assert _clip_names(clips) == ["Clip.wav"]

    def test_a_clip_that_cannot_be_removed_stays_in_the_ledger(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from pathlib import Path as RealPath

        from tulip.data.loaders._hub_audio import prune_unreferenced_clips

        clips = self._folder(tmp_path, "held.wav", "free.wav", ledger="free.wav\nheld.wav\n")
        real_unlink = RealPath.unlink

        def unlink(self: RealPath, missing_ok: bool = False) -> None:
            if self.name == "held.wav":
                raise PermissionError("held open by another program")
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(RealPath, "unlink", unlink)

        assert prune_unreferenced_clips(clips, set()) == 1
        assert _clip_names(clips) == ["held.wav"]
        assert (clips / FETCHED_LEDGER).read_text(encoding="utf-8") == "held.wav\n"
        assert "held open by another program" in caplog.text

    def test_a_clip_that_cannot_be_checked_does_not_fail_the_fetch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pathlib import Path as RealPath

        from tulip.data.loaders._hub_audio import prune_unreferenced_clips

        clips = self._folder(tmp_path, "pending.wav", ledger="pending.wav\n")
        real_is_symlink = RealPath.is_symlink

        def is_symlink(self: RealPath) -> bool:
            if self.name == "pending.wav":
                raise PermissionError("delete pending")
            return real_is_symlink(self)

        monkeypatch.setattr(RealPath, "is_symlink", is_symlink)

        assert prune_unreferenced_clips(clips, set()) == 0
        assert (clips / FETCHED_LEDGER).read_text(encoding="utf-8") == "pending.wav\n"

    def test_an_unreadable_ledger_removes_nothing(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import prune_unreferenced_clips

        clips = self._folder(tmp_path, "old.wav")
        (clips / FETCHED_LEDGER).write_bytes(b"\xff\xfe not utf-8")

        assert prune_unreferenced_clips(clips, set()) == 0
        assert _clip_names(clips) == ["old.wav"]

    def test_a_ledger_name_that_escapes_the_folder_is_ignored(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import prune_unreferenced_clips

        clips = self._folder(tmp_path, ledger="../outside.wav\n")
        outside = tmp_path / "outside.wav"
        outside.write_bytes(b"keep")

        prune_unreferenced_clips(clips, set())

        assert outside.read_bytes() == b"keep"

    def test_a_symlink_is_never_removed(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import prune_unreferenced_clips

        clips = self._folder(tmp_path, ledger="link.wav\n")
        target = tmp_path / "target.wav"
        target.write_bytes(b"keep")
        try:
            (clips / "link.wav").symlink_to(target)
        except OSError:
            pytest.skip("this platform does not let the test create a symlink")

        prune_unreferenced_clips(clips, set())

        assert (clips / "link.wav").is_symlink()
        assert target.read_bytes() == b"keep"

    def test_extraction_records_only_the_clips_it_adds(self, tmp_path: Path) -> None:
        # Recorded before each clip lands, so even a run killed outright leaves
        # no clip of its own that a later fetch cannot recognise.
        from tulip.data.loaders._hub_audio import extract_tar_clips

        archive = tmp_path / "shard.tar"
        archive.write_bytes(_tar_bytes({"new.mp3": b"n", "mine.mp3": b"m"}, "d"))
        clips = self._folder(tmp_path, "mine.mp3")

        extract_tar_clips(archive, ["new.mp3", "mine.mp3"], clips, [])

        assert (clips / FETCHED_LEDGER).read_text(encoding="utf-8") == "new.mp3\n"


class TestClipNamesMentioned:
    def test_any_field_of_any_row_counts(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import clip_names_mentioned

        manifest = tmp_path / "labelled.csv"
        manifest.write_text('id,sound\nx,"recordings\\A.wav"\n', encoding="utf-8")

        assert "a.wav" in (clip_names_mentioned([manifest]) or set())

    def test_json_lines_are_parsed_so_escaped_names_match(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import clip_names_mentioned

        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            '{"audio_path": "clips/\\u017c\\u00f3\\u0142w.wav"}\n', encoding="utf-8"
        )

        assert "żółw.wav" in (clip_names_mentioned([manifest]) or set())

    def test_an_unreadable_manifest_means_unknown(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import clip_names_mentioned

        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("{not json\n", encoding="utf-8")

        assert clip_names_mentioned([manifest]) is None

    def test_a_missing_file_is_skipped(self, tmp_path: Path) -> None:
        from tulip.data.loaders._hub_audio import clip_names_mentioned

        assert clip_names_mentioned([tmp_path / "absent.csv"]) == set()


class TestPruningKeepsWhatLoadCanStillRead:
    """Regressions found in review: each is a way a clip still in use could go."""

    def test_common_voice_with_a_custom_tsv_name_keeps_its_clips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "cv"
        _install_fake_cv_mirror(monkeypatch, tmp_path)

        DATASETS.create("common_voice_pl", tsv="train.txt").download(root, audio=True, limit=2)

        assert _clip_names(root / "clips") == ["common_voice_pl_1.mp3", "common_voice_pl_3.mp3"]
        loaded = DATASETS.create("common_voice_pl", tsv="train.txt").load(root)
        assert all(s.audio_path is not None and s.audio_path.is_file() for s in loaded)

    def test_bigos_keeps_clips_another_manifest_in_the_root_names(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "bigos"
        _install_fake_hub(monkeypatch, tmp_path, BIGOS_AUDIO_RECORDS)
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos").download(root, audio=True)
        labelled = (root / "manifest.csv").read_text(encoding="utf-8")
        (root / "labelled.csv").write_text(labelled, encoding="utf-8")

        DATASETS.create("bigos").download(root, audio=True, limit=1)

        assert _clip_names(root / "clips") == ["clip0.wav", "clip1.wav"]

    def test_a_subset_fetch_that_cannot_merge_keeps_the_other_subsets_clips(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The merge drops other subsets' rows when the columns differ (with a
        # warning); their audio, possibly many GB, must not go with them.
        root = tmp_path / "bigos"
        _install_fake_hub(
            monkeypatch,
            tmp_path,
            [
                dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a"),
                dict(BIGOS_AUDIO_RECORDS[1], dataset="sub-b"),
            ],
        )
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos").download(root, audio=True)
        manifest = root / "manifest.csv"
        lines = manifest.read_text(encoding="utf-8").splitlines()
        manifest.write_text(
            "\n".join([lines[0] + ",dialect", *(line + "," for line in lines[1:])]) + "\n",
            encoding="utf-8",
        )

        _install_fake_hub(monkeypatch, tmp_path, [dict(BIGOS_AUDIO_RECORDS[0], dataset="sub-a")])
        _install_fake_tarball(monkeypatch, tmp_path)
        DATASETS.create("bigos", subsets=["sub-a"]).download(root, audio=True)

        assert _clip_names(root / "clips") == ["clip0.wav", "clip1.wav"]


def test_a_clip_name_with_a_line_break_is_never_extracted_or_recorded(tmp_path: Path) -> None:
    # Such a name would split into two ledger lines, and one could be a
    # hand-placed file that a later prune would then remove.
    from tulip.data.loaders._hub_audio import extract_tar_clips

    archive = tmp_path / "shard.tar"
    archive.write_bytes(_tar_bytes({"a\u2028mine.mp3": b"x", "ok.mp3": b"y"}, "d"))
    clips = tmp_path / "clips"
    clips.mkdir()

    found = extract_tar_clips(archive, ["a\u2028mine.mp3", "ok.mp3"], clips, [])

    assert found == {"ok.mp3"}
    assert (clips / FETCHED_LEDGER).read_text(encoding="utf-8") == "ok.mp3\n"
