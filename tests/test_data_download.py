"""Tests for corpus acquisition (tulip.data.download + loader downloaders)."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import socket
import threading
import urllib.request
from typing import TYPE_CHECKING, Any

import pytest

from conftest import BIGOS_HUB_RECORDS, FakeBigosHub, install_fake_bigos_hub
from tulip.core.exceptions import ConfigurationError, DataError, UnknownComponentError
from tulip.data import DATASETS, DownloadStatus, catalog, download_datasets
from tulip.data import download as download_module
from tulip.data.download import DEFAULT_TIMEOUT_SECONDS, fetch_file
from tulip.data.loaders import common_voice as common_voice_module
from tulip.data.loaders import nkjp as nkjp_module
from tulip.data.loaders.bigos import DEFAULT_HF_DATASET
from tulip.data.loaders.common_voice import CV_MIRROR_REPO, CV_MIRROR_REVISION
from tulip.data.loaders.nkjp import NKJP_1M_SHA256, NKJP_1M_URL

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _RecordedFetch:
    """Stands in for ``fetch_file`` in a loader, recording how it was called."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, destination: Path, **kwargs: Any) -> Path:
        self.calls.append({"url": url, **kwargs})
        raise DataError("stopped after recording the fetch")


class TestBigosDownload:
    def test_download_materialises_manifest_and_round_trips(
        self, fake_bigos_hub: FakeBigosHub, tmp_path: Path
    ) -> None:
        loader = DATASETS.create("bigos")
        assert loader.auto_downloadable

        loader.download(tmp_path / "bigos")

        # BIGOS is a loading-script dataset that datasets>=4 cannot run, and the
        # Hub makes no parquet conversion of it. The loader reads each subset's
        # plain transcript TSV instead, from the main branch.
        assert fake_bigos_hub.read == ["data/sub-a/train.tsv", "data/sub-b/train.tsv"]
        assert set(fake_bigos_hub.revisions) == {None}
        # The manifest mode (default) must now work fully offline.
        samples = list(DATASETS.create("bigos").load(tmp_path / "bigos"))
        assert len(samples) == 3  # empty-text record skipped
        assert samples[0].text == "Pierwsze zdanie testowe."
        assert samples[0].speaker_id == "spk-1"
        assert samples[2].text == "Trzecie, z przecinkiem w tekście."  # CSV quoting held
        assert samples[2].speaker_id  # surrogate synthesised for missing speaker

    def test_download_respects_limit_option(
        self, fake_bigos_hub: FakeBigosHub, tmp_path: Path
    ) -> None:
        DATASETS.create("bigos").download(tmp_path / "bigos", limit=1)
        samples = list(DATASETS.create("bigos").load(tmp_path / "bigos"))
        assert len(samples) == 1

    def test_download_rejects_unknown_options(
        self, fake_bigos_hub: FakeBigosHub, tmp_path: Path
    ) -> None:
        with pytest.raises(ConfigurationError, match="unknown option"):
            DATASETS.create("bigos").download(tmp_path / "bigos", codec="flac")

    def test_empty_stream_raises_and_leaves_no_partial_manifest(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Every row withholds its transcription, as BIGOS test splits do.
        install_fake_bigos_hub(
            monkeypatch, tmp_path, [{"ref_orig": "", "speaker_id": "s", "dataset": "sub-a"}]
        )
        with pytest.raises(DataError, match="no samples"):
            DATASETS.create("bigos").download(tmp_path / "bigos")
        assert not (tmp_path / "bigos" / "manifest.csv").exists()

    def test_gated_failure_leaves_no_partial_manifest(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Regression: the records are a generator, so the Hub call raises on
        # FIRST ITERATION, after the CSV header was already written. The
        # header-only file must not survive to masquerade as a present corpus.
        fake = install_fake_bigos_hub(monkeypatch, tmp_path, BIGOS_HUB_RECORDS)
        fake.error = RuntimeError(
            "403 Forbidden: Access to dataset amu-cai/pl-asr-bigos-v2 is restricted"
        )
        with pytest.raises(DataError, match="hf auth login"):
            DATASETS.create("bigos").download(tmp_path / "bigos")
        assert not (tmp_path / "bigos" / "manifest.csv").exists()


_TEI_DOC = """<?xml version="1.0" encoding="UTF-8"?>
<teiCorpus xmlns:xi="http://www.w3.org/2001/XInclude" xmlns="http://www.tei-c.org/ns/1.0">
 <TEI>
  <text xml:id="txt_text" xml:lang="pl">
   <body xml:id="txt_body">
    <div xml:id="txt_1-div">
     <ab xml:id="txt_1.1-ab">Pierwszy akapit dokumentu.</ab>
     <ab xml:id="txt_1.2-ab">Akapit z <hi rend="italic">zagnieżdżonym</hi> tekstem.</ab>
     <ab xml:id="txt_1.3-ab">  </ab>
    </div>
   </body>
  </text>
 </TEI>
</teiCorpus>
"""

_TEI_DOC_P = _TEI_DOC.replace("<ab ", "<p ").replace("</ab>", "</p>")


def _make_nkjp_archive(path: Path) -> Path:
    """Build a miniature NKJP-1M-shaped tar.gz (real member layout)."""
    import io
    import tarfile

    def add(tar: tarfile.TarFile, name: str, content: str) -> None:
        data = content.encode("utf-8")
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    with tarfile.open(path, "w:gz") as tar:
        add(tar, "./doc-A/text.xml", _TEI_DOC)
        add(tar, "./doc-A/ann_words.xml", "<ignored/>")  # annotation layers skipped
        add(tar, "./doc-B/text.xml", _TEI_DOC_P)
        add(tar, "./doc-C/text.xml", "<broken><xml")  # malformed: skipped, not fatal
    return path


class TestNkjpDownload:
    def test_download_parses_tei_into_manifest(self, tmp_path: Path) -> None:
        archive = _make_nkjp_archive(tmp_path / "mini-nkjp.tar.gz")
        loader = DATASETS.create("nkjp")
        assert loader.auto_downloadable

        loader.download(tmp_path / "nkjp", url=archive.as_uri(), sha256=_sha256(archive))

        samples = list(DATASETS.create("nkjp").load(tmp_path / "nkjp"))
        texts = [sample.text for sample in samples]
        assert "Pierwszy akapit dokumentu." in texts
        assert "Akapit z zagnieżdżonym tekstem." in texts  # inline markup flattened
        assert len(samples) == 4  # blank <ab> dropped; malformed doc skipped
        assert {sample.speaker_id for sample in samples} == {"doc-A", "doc-B"}
        assert {sample.labels.family for sample in samples} == {"standard"}

    def test_download_respects_limit(self, tmp_path: Path) -> None:
        archive = _make_nkjp_archive(tmp_path / "mini-nkjp.tar.gz")
        DATASETS.create("nkjp").download(
            tmp_path / "nkjp", url=archive.as_uri(), limit=1, sha256=None
        )
        assert len(list(DATASETS.create("nkjp").load(tmp_path / "nkjp"))) == 1

    def test_corrupt_archive_raises_and_leaves_no_manifest(self, tmp_path: Path) -> None:
        bogus = tmp_path / "bogus.tar.gz"
        bogus.write_bytes(b"definitely not a tarball")
        with pytest.raises(DataError, match="tar"):
            DATASETS.create("nkjp").download(tmp_path / "nkjp", url=bogus.as_uri(), sha256=None)
        assert not (tmp_path / "nkjp" / "manifest.csv").exists()

    def test_unknown_options_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="unknown option"):
            DATASETS.create("nkjp").download(tmp_path / "nkjp", codec="flac")

    def test_the_default_source_is_https(self) -> None:
        assert NKJP_1M_URL.startswith("https://")

    @pytest.mark.parametrize("url", [None, "https://mirror.example/nkjp-1m.tar.gz"])
    def test_the_pinned_digest_is_checked_on_any_source(
        self, url: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A true mirror serves the same bytes, so it gets the same check.
        recorded = _RecordedFetch()
        monkeypatch.setattr(nkjp_module, "fetch_file", recorded)
        options = {} if url is None else {"url": url}
        with pytest.raises(DataError, match="stopped after recording"):
            DATASETS.create("nkjp").download(tmp_path / "nkjp", **options)
        assert recorded.calls == [
            {"url": url or NKJP_1M_URL, "description": "NKJP-1M", "sha256": NKJP_1M_SHA256}
        ]

    def test_an_archive_that_is_not_the_pinned_one_is_refused(self, tmp_path: Path) -> None:
        archive = _make_nkjp_archive(tmp_path / "mini-nkjp.tar.gz")
        with pytest.raises(DataError, match=f"{NKJP_1M_SHA256} was expected"):
            DATASETS.create("nkjp").download(tmp_path / "nkjp", url=archive.as_uri())
        assert not (tmp_path / "nkjp" / "manifest.csv").exists()

    def test_skipping_the_check_is_possible_on_purpose(self, tmp_path: Path) -> None:
        archive = _make_nkjp_archive(tmp_path / "mini-nkjp.tar.gz")
        DATASETS.create("nkjp").download(tmp_path / "nkjp", url=archive.as_uri(), sha256=None)
        assert (tmp_path / "nkjp" / "manifest.csv").is_file()


class TestCommonVoiceDownload:
    HEADER = "client_id\tpath\tsentence\tup_votes\tdown_votes\tage\tgender\taccents\tlocale"

    def _mirror_tsv(self, path: Path, rows: int = 5) -> Path:
        lines = [self.HEADER] + [
            f"spk{i}\tclip{i}.mp3\tZdanie numer {i}.\t2\t0\t\t\t\tpl" for i in range(rows)
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_download_places_tsv_and_round_trips(self, tmp_path: Path) -> None:
        mirror = self._mirror_tsv(tmp_path / "mirror.tsv")
        loader = DATASETS.create("common_voice_pl")
        assert loader.auto_downloadable

        loader.download(tmp_path / "cv", url=mirror.as_uri())

        samples = list(DATASETS.create("common_voice_pl").load(tmp_path / "cv"))
        assert len(samples) == 5
        assert samples[0].speaker_id == "spk0"
        assert samples[0].labels.family == "standard"

    def test_download_limit_truncates_rows(self, tmp_path: Path) -> None:
        mirror = self._mirror_tsv(tmp_path / "mirror.tsv", rows=10)
        DATASETS.create("common_voice_pl").download(tmp_path / "cv", url=mirror.as_uri(), limit=3)
        assert len(list(DATASETS.create("common_voice_pl").load(tmp_path / "cv"))) == 3

    def test_download_limit_picks_across_speakers_byte_for_byte(self, tmp_path: Path) -> None:
        # Release TSVs list each speaker's clips together, so the first N lines
        # used to be one speaker. A speaker-less line is unusable and skipped.
        mirror = tmp_path / "mirror.tsv"
        lines = [
            self.HEADER,
            'a\ta1.mp3\t"Cytat" pierwszy.\t2\t0\t\t\t\tpl',
            "a\ta2.mp3\tDrugie.\t2\t0\t\t\t\tpl",
            "\tnone.mp3\tBez mówcy.\t2\t0\t\t\t\tpl",
            "b\tb1.mp3\tTrzecie.\t2\t0\t\t\t\tpl",
        ]
        mirror.write_text("\n".join(lines) + "\n", encoding="utf-8")
        DATASETS.create("common_voice_pl").download(tmp_path / "cv", url=mirror.as_uri(), limit=2)
        written = (tmp_path / "cv" / "validated.tsv").read_text(encoding="utf-8").splitlines()
        assert written == [lines[0], lines[1], lines[4]]

    def test_a_limited_download_that_is_not_utf8_is_a_tulip_error(self, tmp_path: Path) -> None:
        mirror = self._mirror_tsv(tmp_path / "mirror.tsv", rows=3)
        mirror.write_bytes(mirror.read_bytes() + bytes([0xFF, 0xFE]))
        with pytest.raises(DataError, match="not a UTF-8 Common Voice release TSV"):
            DATASETS.create("common_voice_pl").download(
                tmp_path / "cv", url=mirror.as_uri(), limit=2
            )
        assert not (tmp_path / "cv" / "validated.tsv").exists()

    def test_non_cv_content_raises_and_cleans_up(self, tmp_path: Path) -> None:
        bogus = tmp_path / "bogus.tsv"
        bogus.write_text("<html>rate limited</html>\n", encoding="utf-8")
        with pytest.raises(DataError, match="not a Common Voice release TSV"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", url=bogus.as_uri())
        assert not (tmp_path / "cv" / "validated.tsv").exists()

    def test_unknown_options_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="unknown option"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", codec="flac")

    def test_the_tsv_is_read_at_the_pinned_mirror_commit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        recorded = _RecordedFetch()
        monkeypatch.setattr(common_voice_module, "fetch_file", recorded)
        with pytest.raises(DataError, match="stopped after recording"):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv")
        [call] = recorded.calls
        assert call["url"] == (
            f"https://huggingface.co/datasets/{CV_MIRROR_REPO}/resolve/"
            f"{CV_MIRROR_REVISION}/transcript/pl/validated.tsv"
        )
        assert call["sha256"] is None

    def test_a_chosen_revision_and_digest_are_used(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        recorded = _RecordedFetch()
        monkeypatch.setattr(common_voice_module, "fetch_file", recorded)
        with pytest.raises(DataError, match="stopped after recording"):
            DATASETS.create("common_voice_pl").download(
                tmp_path / "cv", revision="abc123", sha256="ab" * 32
            )
        [call] = recorded.calls
        assert "/resolve/abc123/transcript/pl/validated.tsv" in call["url"]
        assert call["sha256"] == "ab" * 32

    def test_another_mirror_reads_its_own_main_with_a_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        # The pinned commit exists only in the default mirror's history.
        recorded = _RecordedFetch()
        monkeypatch.setattr(common_voice_module, "fetch_file", recorded)
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(DataError, match="stopped after recording"),
        ):
            DATASETS.create("common_voice_pl").download(tmp_path / "cv", repo="someone/cv-copy")
        [call] = recorded.calls
        assert call["url"].startswith(
            "https://huggingface.co/datasets/someone/cv-copy/resolve/main/"
        )
        assert "revision=<commit>" in caplog.text

    def test_a_url_with_another_mirror_does_not_warn_about_main(
        self, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        # The TSV comes from url, so no revision of the repo is ever read.
        mirror = self._mirror_tsv(tmp_path / "mirror.tsv")
        with caplog.at_level(logging.WARNING):
            DATASETS.create("common_voice_pl").download(
                tmp_path / "cv", repo="someone/cv-copy", url=mirror.as_uri()
            )
        assert (tmp_path / "cv" / "validated.tsv").is_file()
        assert "revision=<commit>" not in caplog.text

    def test_another_mirror_can_be_pinned_too(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        recorded = _RecordedFetch()
        monkeypatch.setattr(common_voice_module, "fetch_file", recorded)
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(DataError, match="stopped after recording"),
        ):
            DATASETS.create("common_voice_pl").download(
                tmp_path / "cv", repo="someone/cv-copy", revision="def456"
            )
        [call] = recorded.calls
        assert "/someone/cv-copy/resolve/def456/" in call["url"]
        assert "revision=<commit>" not in caplog.text

    def test_a_tsv_that_does_not_match_its_digest_is_not_kept(self, tmp_path: Path) -> None:
        mirror = self._mirror_tsv(tmp_path / "mirror.tsv")
        with pytest.raises(DataError, match="was expected"):
            DATASETS.create("common_voice_pl").download(
                tmp_path / "cv", url=mirror.as_uri(), sha256="0" * 64
            )
        assert not (tmp_path / "cv" / "validated.tsv").exists()


class TestFetchFileSchemeGuard:
    """`fetch_file` opens only allow-listed URL schemes."""

    @pytest.mark.parametrize("url", ["ftp://example.invalid/x.tsv", "gopher://x/1", "x.tsv"])
    def test_disallowed_schemes_are_refused(self, url: str, tmp_path: Path) -> None:
        from tulip.data.download import fetch_file

        with pytest.raises(DataError, match="is not allowed"):
            fetch_file(url, tmp_path / "out.tsv", description="fixture")

    def test_rejection_happens_before_any_file_is_created(self, tmp_path: Path) -> None:
        from tulip.data.download import fetch_file

        destination = tmp_path / "nested" / "out.tsv"
        with pytest.raises(DataError, match="is not allowed"):
            fetch_file("ftp://example.invalid/x", destination, description="fixture")
        assert not destination.parent.exists()

    def test_file_urls_remain_supported_for_mirrors_and_fixtures(self, tmp_path: Path) -> None:
        from tulip.data.download import fetch_file

        source = tmp_path / "src.tsv"
        source.write_text("hello\n", encoding="utf-8")
        destination = fetch_file(source.as_uri(), tmp_path / "dst.tsv", description="fixture")
        assert destination.read_text(encoding="utf-8") == "hello\n"


class _StubResponse:
    """A response whose reads come from a list; an exception in it is raised."""

    def __init__(
        self, reads: list[bytes | BaseException], headers: dict[str, str] | None = None
    ) -> None:
        self._reads = list(reads)
        self.headers = headers if headers is not None else {}

    def __enter__(self) -> _StubResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self, _size: int = -1) -> bytes:
        item = self._reads.pop(0) if self._reads else b""
        if isinstance(item, BaseException):
            raise item
        return item


class _StubOpener:
    """Stands in for ``urllib.request.urlopen``, recording each call."""

    def __init__(
        self, reads: list[bytes | BaseException], headers: dict[str, str] | None = None
    ) -> None:
        self.reads = reads
        self.headers = headers
        self.calls: list[tuple[str, float | None]] = []

    def __call__(self, url: str, *, timeout: float | None = None) -> _StubResponse:
        self.calls.append((url, timeout))
        return _StubResponse(self.reads, self.headers)


@contextlib.contextmanager
def _one_shot_server(
    monkeypatch: pytest.MonkeyPatch, reply: Callable[[socket.socket], None]
) -> Iterator[str]:
    """Serve one HTTP connection on localhost, answering it with ``reply``.

    Proxies are bypassed, so a proxy set in the environment (or, on Windows,
    the system settings) cannot stand between the test and its server. The
    listener times out, so its thread ends even if no client connects.
    """
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("NO_PROXY", "*")
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(5)
    done = threading.Event()

    def serve() -> None:
        with contextlib.suppress(OSError):
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)  # the request
                reply(connection)
                done.wait(5)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}/corpus.bin"
    finally:
        done.set()
        listener.close()
        thread.join(5)


class TestFetchFileIntegrity:
    """`fetch_file` checks a digest while it copies, and never waits forever."""

    def _source(self, tmp_path: Path, content: bytes = b"corpus bytes\n") -> Path:
        source = tmp_path / "src.bin"
        source.write_bytes(content)
        return source

    def test_a_matching_digest_keeps_the_file(self, tmp_path: Path) -> None:
        source = self._source(tmp_path)
        digest = _sha256(source).upper()  # case does not matter
        destination = fetch_file(
            source.as_uri(), tmp_path / "out.bin", description="fixture", sha256=digest
        )
        assert destination.read_bytes() == source.read_bytes()

    def test_a_wrong_digest_leaves_nothing_behind(self, tmp_path: Path) -> None:
        source = self._source(tmp_path)
        destination = tmp_path / "out.bin"
        with pytest.raises(DataError) as caught:
            fetch_file(source.as_uri(), destination, description="fixture", sha256="0" * 64)
        message = str(caught.value)
        assert _sha256(source) in message
        assert "0" * 64 in message
        assert "could not download" not in message  # reported as itself
        assert sorted(path.name for path in tmp_path.iterdir()) == ["src.bin"]

    def test_a_wrong_digest_does_not_replace_an_earlier_file(self, tmp_path: Path) -> None:
        source = self._source(tmp_path)
        destination = tmp_path / "out.bin"
        destination.write_bytes(b"the good copy")
        with pytest.raises(DataError, match="was expected"):
            fetch_file(source.as_uri(), destination, description="fixture", sha256="0" * 64)
        assert destination.read_bytes() == b"the good copy"
        assert not (tmp_path / "out.bin.part").exists()

    def test_the_digest_covers_every_chunk(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"first ", b"second ", b"third"])
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        digest = hashlib.sha256(b"first second third").hexdigest()
        destination = fetch_file(
            "https://example.invalid/x", tmp_path / "out.bin", description="fixture", sha256=digest
        )
        assert destination.read_bytes() == b"first second third"

    @pytest.mark.parametrize("digest", ["abc", "g" * 64, "0" * 63, "0" * 65, ""])
    def test_a_malformed_digest_is_refused_before_anything_is_opened(
        self, digest: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"data"])
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        destination = tmp_path / "nested" / "out.bin"
        with pytest.raises(ConfigurationError, match="64 hexadecimal"):
            fetch_file(
                "https://example.invalid/x", destination, description="fixture", sha256=digest
            )
        assert opener.calls == []
        assert not destination.parent.exists()

    def test_the_default_timeout_reaches_the_opener(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"data"])
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        fetch_file("https://example.invalid/x", tmp_path / "out.bin", description="fixture")
        assert opener.calls == [("https://example.invalid/x", DEFAULT_TIMEOUT_SECONDS)]
        assert download_module.DEFAULT_TIMEOUT_SECONDS == 60.0

    def test_a_chosen_timeout_reaches_the_opener(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"data"])
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        fetch_file(
            "https://example.invalid/x", tmp_path / "out.bin", description="fixture", timeout=5.0
        )
        assert opener.calls == [("https://example.invalid/x", 5.0)]

    def test_a_stalled_server_fails_cleanly(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"partial ", TimeoutError("timed out")])
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        destination = tmp_path / "out.bin"
        with pytest.raises(DataError, match=r"could not download fixture .*timed out"):
            fetch_file("https://example.invalid/x", destination, description="fixture")
        assert sorted(path.name for path in tmp_path.iterdir()) == []

    def test_a_non_string_digest_is_a_configuration_error(self, tmp_path: Path) -> None:
        source = self._source(tmp_path)
        digest: Any = b"0" * 64  # as an untyped caller might pass it
        with pytest.raises(ConfigurationError, match="hex string"):
            fetch_file(source.as_uri(), tmp_path / "out.bin", description="fixture", sha256=digest)

    def test_a_body_shorter_than_announced_is_discarded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"only part"], headers={"Content-Length": "1000"})
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        with pytest.raises(DataError, match="closed after 9 of 1000 bytes"):
            fetch_file("https://example.invalid/x", tmp_path / "out.bin", description="fixture")
        assert list(tmp_path.iterdir()) == []

    def test_a_body_of_the_announced_size_is_kept(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"whole body"], headers={"Content-Length": "10"})
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        destination = fetch_file(
            "https://example.invalid/x", tmp_path / "out.bin", description="fixture"
        )
        assert destination.read_bytes() == b"whole body"

    def test_a_real_connection_closed_early_is_discarded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def reply(connection: socket.socket) -> None:
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n" + b"x" * 100)
            connection.shutdown(socket.SHUT_WR)

        with (
            _one_shot_server(monkeypatch, reply) as url,
            pytest.raises(DataError, match="closed after 100 of 1000 bytes"),
        ):
            fetch_file(url, tmp_path / "out.bin", description="fixture")
        assert list(tmp_path.iterdir()) == []

    def test_a_real_stalled_server_times_out(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        answered = threading.Event()

        def reply(connection: socket.socket) -> None:
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\npartial")
            answered.set()

        with (
            _one_shot_server(monkeypatch, reply) as url,
            pytest.raises(DataError, match="timed out"),
        ):
            fetch_file(url, tmp_path / "out.bin", description="fixture", timeout=0.5)
        assert answered.is_set()  # the timeout hit while reading, not while connecting
        assert list(tmp_path.iterdir()) == []

    def test_a_real_chunked_response_ignores_its_content_length(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Sending both headers is wrong, but http.client then trusts the chunks.
        def reply(connection: socket.socket) -> None:
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 20\r\n\r\n"
                b"5\r\nhello\r\n0\r\n\r\n"
            )

        with _one_shot_server(monkeypatch, reply) as url:
            destination = fetch_file(url, tmp_path / "out.bin", description="fixture")
        assert destination.read_bytes() == b"hello"

    @pytest.mark.parametrize("announced", ["\u00b2", "abc", "", "1e3", "+999"])
    def test_a_content_length_that_is_not_a_plain_number_is_ignored(
        self, announced: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opener = _StubOpener([b"whole body"], headers={"Content-Length": announced})
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        destination = fetch_file(
            "https://example.invalid/x", tmp_path / "out.bin", description="fixture"
        )
        assert destination.read_bytes() == b"whole body"


class TestLoaderContract:
    def test_manual_loaders_refuse_download_with_guidance(self, tmp_path: Path) -> None:
        loader = DATASETS.create("dialektarium")
        assert not loader.auto_downloadable
        with pytest.raises(DataError, match=r"dialektarium\.pl"):
            loader.download(tmp_path / "dialektarium")

    def test_every_manual_loader_documents_acquisition(self) -> None:
        for info in catalog():
            loader = DATASETS.create(info.name)
            if not loader.auto_downloadable:
                assert loader.acquisition, info.name
                assert "docs/datasets.md" in loader.acquisition, info.name


class TestDownloadDatasets:
    def test_mixed_request_reports_each_outcome(
        self, fake_bigos_hub: FakeBigosHub, tmp_path: Path
    ) -> None:
        reports = download_datasets(["bigos", "dgp"], tmp_path)
        by_name = {report.name: report for report in reports}
        assert by_name["bigos"].status is DownloadStatus.DOWNLOADED
        assert by_name["dgp"].status is DownloadStatus.MANUAL
        assert "przewodnik.tmjp.pl" in by_name["dgp"].detail
        assert by_name["dgp"].destination == tmp_path / "dgp"

    def test_present_corpus_skipped_unless_forced(
        self, fake_bigos_hub: FakeBigosHub, tmp_path: Path
    ) -> None:
        first = download_datasets(["bigos"], tmp_path)
        assert first[0].status is DownloadStatus.DOWNLOADED
        again = download_datasets(["bigos"], tmp_path)
        assert again[0].status is DownloadStatus.ALREADY_PRESENT
        forced = download_datasets(["bigos"], tmp_path, force=True)
        assert forced[0].status is DownloadStatus.DOWNLOADED

    def test_none_means_the_whole_catalog(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Stub every auto downloader: a catalog-wide run must never reach the
        # network in tests.
        from tulip.data.loaders.bigos import BigosLoader
        from tulip.data.loaders.common_voice import CommonVoiceLoader
        from tulip.data.loaders.nkjp import NkjpLoader

        def fake_download(self, root: Path, **options) -> None:
            root.mkdir(parents=True, exist_ok=True)
            (root / "downloaded.marker").write_text("ok", encoding="utf-8")

        for loader_cls in (BigosLoader, CommonVoiceLoader, NkjpLoader):
            monkeypatch.setattr(loader_cls, "download", fake_download)

        reports = download_datasets(None, tmp_path)
        assert [report.name for report in reports] == [info.name for info in catalog()]
        statuses = {report.name: report.status for report in reports}
        automatic = {"bigos", "common_voice_pl", "nkjp"}
        # The synthetic corpora are a third kind: they need no acquisition at
        # all, because they are generated in-process. Always already present.
        generated = {"synthetic", "synthetic_audio"}
        for name in automatic:
            assert statuses[name] is DownloadStatus.DOWNLOADED, name
        for name in generated:
            assert statuses[name] is DownloadStatus.ALREADY_PRESENT, name
        for name, status in statuses.items():
            if name not in automatic | generated:
                assert status is DownloadStatus.MANUAL, name

    def test_unknown_corpus_raises_with_suggestions(self, tmp_path: Path) -> None:
        with pytest.raises(UnknownComponentError, match="bigos"):
            download_datasets(["bigoss"], tmp_path)

    def test_gated_hub_failure_reports_failed_and_continues(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Regression: a gated BIGOS must not abort the rest of an --all run,
        # and the failure detail must carry the authentication remediation.
        fake = install_fake_bigos_hub(monkeypatch, tmp_path, BIGOS_HUB_RECORDS)
        fake.error = RuntimeError(
            "Access to dataset amu-cai/pl-asr-bigos-v2 is restricted. You must have "
            "access to it and be authenticated to access it. Please log in."
        )

        reports = download_datasets(["bigos", "dgp"], tmp_path)
        by_name = {report.name: report for report in reports}
        assert by_name["bigos"].status is DownloadStatus.FAILED
        assert "hf auth login" in by_name["bigos"].detail
        assert f"huggingface.co/datasets/{DEFAULT_HF_DATASET}" in by_name["bigos"].detail
        assert by_name["dgp"].status is DownloadStatus.MANUAL  # run continued
