"""Tests for corpus acquisition (tulip.data.download + loader downloaders)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from conftest import BIGOS_HUB_RECORDS, FakeBigosHub, install_fake_bigos_hub
from tulip.core.exceptions import ConfigurationError, DataError, UnknownComponentError
from tulip.data import DATASETS, DownloadStatus, catalog, download_datasets
from tulip.data.loaders.bigos import DEFAULT_HF_DATASET

if TYPE_CHECKING:
    from pathlib import Path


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

        loader.download(tmp_path / "nkjp", url=archive.as_uri())

        samples = list(DATASETS.create("nkjp").load(tmp_path / "nkjp"))
        texts = [sample.text for sample in samples]
        assert "Pierwszy akapit dokumentu." in texts
        assert "Akapit z zagnieżdżonym tekstem." in texts  # inline markup flattened
        assert len(samples) == 4  # blank <ab> dropped; malformed doc skipped
        assert {sample.speaker_id for sample in samples} == {"doc-A", "doc-B"}
        assert {sample.labels.family for sample in samples} == {"standard"}

    def test_download_respects_limit(self, tmp_path: Path) -> None:
        archive = _make_nkjp_archive(tmp_path / "mini-nkjp.tar.gz")
        DATASETS.create("nkjp").download(tmp_path / "nkjp", url=archive.as_uri(), limit=1)
        assert len(list(DATASETS.create("nkjp").load(tmp_path / "nkjp"))) == 1

    def test_corrupt_archive_raises_and_leaves_no_manifest(self, tmp_path: Path) -> None:
        bogus = tmp_path / "bogus.tar.gz"
        bogus.write_bytes(b"definitely not a tarball")
        with pytest.raises(DataError, match="tar"):
            DATASETS.create("nkjp").download(tmp_path / "nkjp", url=bogus.as_uri())
        assert not (tmp_path / "nkjp" / "manifest.csv").exists()

    def test_unknown_options_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="unknown option"):
            DATASETS.create("nkjp").download(tmp_path / "nkjp", codec="flac")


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
