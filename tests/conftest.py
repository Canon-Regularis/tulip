"""Shared fixtures, helpers, and corpus builders for the tulip test suite."""

from __future__ import annotations

import csv
import importlib
import os
import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tulip.config.schemas import ComponentConfig, DataConfig, ExperimentConfig, SplitConfig
from tulip.core.types import DialectLabels, Sample

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence
    from pathlib import Path

    from _pytest.reports import CollectReport, TestReport

#: Set to "1" by the Extras CI workflow, which installs every optional extra the
#: tests use. There a skip from ``pytest.importorskip`` means a dependency is
#: missing or broken, so it fails the run instead of passing quietly.
FORBID_IMPORT_SKIPS_ENV = "TULIP_FORBID_IMPORT_SKIPS"

#: The reason ``pytest.importorskip`` gives when the import fails.
_IMPORT_SKIP = re.compile(r"could not import '([^']+)'")


def _missing_module(longrepr: object) -> str | None:
    """The module an import skip names, or ``None`` for any other kind of skip.

    A skip report's ``longrepr`` is a ``(path, lineno, reason)`` tuple; a plain
    string is accepted too.
    """
    reason = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else longrepr
    match = _IMPORT_SKIP.search(str(reason))
    return match.group(1) if match else None


def _fail_import_skip(report: CollectReport | TestReport) -> None:
    """Turn an import skip into a failure when the strict mode is on."""
    if os.environ.get(FORBID_IMPORT_SKIPS_ENV) != "1" or not report.skipped:
        return
    module = _missing_module(report.longrepr)
    if module is None:
        return
    report.outcome = "failed"
    report.longrepr = (
        f"{FORBID_IMPORT_SKIPS_ENV}=1, but the test skipped because it could not import "
        f"{module!r}. This run installs every optional extra the tests use, so the "
        "dependency is missing or fails to import."
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, TestReport, TestReport]:
    report = yield
    _fail_import_skip(report)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(
    collector: pytest.Collector,
) -> Generator[None, CollectReport, CollectReport]:
    # A module-level importorskip skips the whole file at collection time.
    report = yield
    _fail_import_skip(report)
    return report


#: Records shaped like the BIGOS Hub schema (see loaders/bigos.py field probes).
BIGOS_HUB_RECORDS: list[dict[str, str]] = [
    {"ref_orig": "Pierwsze zdanie testowe.", "speaker_id": "spk-1", "dataset": "sub-a"},
    {"ref_orig": "Drugie zdanie testowe.", "speaker_id": "spk-2", "dataset": "sub-a"},
    {"ref_orig": "", "speaker_id": "spk-3", "dataset": "sub-a"},  # empty text: skipped
    {"ref_orig": "Trzecie, z przecinkiem w tekście.", "dataset": "sub-b"},  # no speaker
]


#: The columns of a real BIGOS v2 transcript TSV (``data/<subset>/<split>.tsv``).
BIGOS_TSV_HEADER = [
    "audioname",
    "split",
    "dataset",
    "speaker_id",
    "samplingrate_orig",
    "sampling_rate",
    "ref_orig",
    "audiopath_bigos",
    "spk_sex_source",
    "spk_age_source",
]


class FakeBigosHub:
    """A stand-in for ``huggingface_hub`` serving a BIGOS-shaped repository.

    Mirrors the real layout: each subset (the records' ``dataset`` value) has a
    ``data/<subset>/train.tsv`` transcript, unquoted and tab separated, and a
    ``data/<subset>/train.tar.gz`` of clips. Every subset's tarball is the one
    ``tarball`` archive, except subsets in ``unreachable``, whose tarball fetch
    fails as a dropped connection would. ``error`` makes every call fail.
    ``requested`` logs tarball fetches and ``read`` logs transcript fetches.
    """

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.records: list[dict[str, object]] = []
        self.tarball: Path | None = None
        self.unreachable: tuple[str, ...] = ()
        self.error: Exception | None = None
        self.requested: list[tuple[str, str, str | None]] = []
        self.read: list[str] = []
        self.revisions: list[str | None] = []

    @property
    def archive(self) -> Path | None:
        return self.tarball

    def _subsets(self) -> list[str]:
        return sorted({str(record.get("dataset") or "") for record in self.records})

    def list_repo_files(self, repo_id, *, repo_type=None, revision=None, token=None):
        if self.error is not None:
            raise self.error
        self.revisions.append(revision)
        files = [".gitattributes", "README.md", "pl-asr-bigos-v2.py"]
        for subset in self._subsets():
            files += [f"data/{subset}/train.tsv", f"data/{subset}/train.tar.gz"]
        return files

    def hf_hub_download(self, repo_id, filename, *, repo_type=None, revision=None, **_):
        if self.error is not None:
            raise self.error
        self.revisions.append(revision)
        subset = filename.split("/")[1] if filename.count("/") == 2 else ""
        if filename.endswith(".tsv"):
            self.read.append(filename)
            rows = [r for r in self.records if str(r.get("dataset") or "") == subset]
            if not rows:
                raise FileNotFoundError(f"404 Client Error: entry not found: {filename}")
            lines = ["\t".join(BIGOS_TSV_HEADER)]
            lines += [
                "\t".join(str(row.get(column, "")) for column in BIGOS_TSV_HEADER) for row in rows
            ]
            local = self.workdir / "hub-cache" / filename
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return str(local)
        self.requested.append((repo_id, filename, repo_type))
        if subset in self.unreachable:
            raise OSError(f"connection reset while fetching {filename}")
        if self.tarball is None:
            raise FileNotFoundError(f"404 Client Error: entry not found: {filename}")
        return str(self.tarball)


def install_fake_bigos_hub(
    monkeypatch: pytest.MonkeyPatch, workdir: Path, records: list[dict[str, object]] | None = None
) -> FakeBigosHub:
    """Install (or reuse, within one test) the fake ``huggingface_hub`` for BIGOS.

    Calling it again in the same test replaces the records but keeps the
    tarball, so a test can stage several fetches against one repository.
    """
    import sys

    current = sys.modules.get("huggingface_hub")
    fake = current if isinstance(current, FakeBigosHub) else FakeBigosHub(workdir)
    if records is not None:
        fake.records = [dict(record) for record in records]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    return fake


@pytest.fixture(autouse=True)
def _no_real_hugging_face_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any test that reaches the real Hub fail loudly instead.

    The corpus loaders fetch with ``huggingface_hub``, which is installed in a
    full dev environment and may hold the developer's login. A test that
    forgets to install a fake would otherwise download gated data for real
    (and pass or fail depending on the machine). Tests that install a fake
    replace the module in ``sys.modules`` and never reach these stubs.
    """
    try:
        import huggingface_hub
    except ImportError:
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError(
            "tests must not reach the Hugging Face Hub; install a fake "
            "(see install_fake_bigos_hub in tests/conftest.py)"
        )

    for name in ("hf_hub_download", "list_repo_files", "snapshot_download"):
        if hasattr(huggingface_hub, name):
            monkeypatch.setattr(huggingface_hub, name, refuse)


@pytest.fixture
def fake_bigos_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeBigosHub:
    """Serve BIGOS_HUB_RECORDS from a fake ``huggingface_hub``.

    Guarantees hub-touching tests never reach the network, even on machines
    where the real ``huggingface_hub`` library is installed.
    """
    return install_fake_bigos_hub(monkeypatch, tmp_path, BIGOS_HUB_RECORDS)


def block_imports(monkeypatch: pytest.MonkeyPatch, *blocked: str) -> None:
    """Make ``importlib.import_module`` fail for the given module trees.

    Lets optional-dependency failure paths be exercised even on machines where
    the dependency IS installed.
    """
    real_import_module = importlib.import_module

    def fake_import_module(name: str, package: str | None = None):
        if any(name == root or name.startswith(root + ".") for root in blocked):
            raise ImportError(f"blocked for test: {name}")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)


def ensure_features_importable() -> None:
    """Make ``tulip.features`` importable before its audio subpackage is built.

    Importing ``tulip.features`` can pull in the sibling ``tulip.features.audio``
    package, which is absent in a text-only checkout. Stub it so the text feature
    tests import cleanly regardless of build order. Call this at a test module's
    top level, before importing anything under ``tulip.features``.
    """
    import sys
    import types

    try:
        import tulip.features
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on build order
        if exc.name != "tulip.features.audio":
            raise
        sys.modules["tulip.features.audio"] = types.ModuleType("tulip.features.audio")
        import tulip.features  # noqa: F401


# Tiny synthetic corpus: crude dialect-flavoured Polish, multiple speakers per
# dialect so speaker-disjoint splitting is exercisable. Not linguistically
# faithful; only the statistical shape matters for tests.
_DIALECT_SENTENCES: dict[str, list[str]] = {
    "podhale": [
        "Hej, baca się pyto, kaj się owce pasą na holi.",
        "Juhas poseł na grań i widzioł cołkiem piykne hole.",
        "Kie góral idzie ku dolinie, to se śpiywo po naszymu.",
        "Baca wzion ciupagę i poseł ku sałasowi na wiyrchu.",
    ],
    "silesia": [
        "Jo żech je z Katowic i godom po naszymu cołki czos.",
        "Kaj żeś boł wczorej, bo cie żech nie widzioł na placu?",
        "Dej pozór na bajtla, bo lecie po drodze ku familokowi.",
        "Niy ma co godać, trza robić, pado starzik.",
    ],
    "kurpie": [
        "U nos w boru to psiwo warzą jesce po staremu.",
        "Chłopoki poślo do lasu na jagody i grziby zbzierać.",
        "Kobziety śpsiewajo w kościele w niedziele rano.",
        "Na Kurpsiach bursztyn kopalo się od dawna w psiochach.",
    ],
    "standard": [
        "Wczoraj pojechałem do Warszawy na spotkanie służbowe.",
        "Prognoza pogody zapowiada deszcz w całym kraju.",
        "Nowa ustawa wejdzie w życie od pierwszego stycznia.",
        "Dzieci wróciły ze szkoły i odrobiły lekcje przed kolacją.",
    ],
}


def make_samples(*, repeats: int = 3) -> list[Sample]:
    """Build a small deterministic corpus with several speakers per dialect."""
    samples: list[Sample] = []
    for dialect, sentences in _DIALECT_SENTENCES.items():
        for speaker_index in range(repeats):
            speaker = f"{dialect}-spk{speaker_index}"
            for sentence_index, sentence in enumerate(sentences):
                samples.append(
                    Sample(
                        id=f"{speaker}-{sentence_index}",
                        text=f"{sentence} (wariant {speaker_index})",
                        speaker_id=speaker,
                        labels=DialectLabels(
                            dialect=dialect if dialect != "standard" else None,
                            family="standard" if dialect == "standard" else None,
                        ),
                        source="synthetic",
                    )
                )
    return samples


def make_noisy_samples(
    *, speakers: int = 8, texts: int = 3, sources: Sequence[str] = ("corpus_a", "corpus_b")
) -> list[Sample]:
    """A corpus no model gets fully right, its speakers dealt out over ``sources``.

    Each word comes from the text's own dialect about half the time and from any
    dialect otherwise, so scores land strictly between 0 and 1 and their intervals
    have some width.
    """
    words = {
        dialect: sorted({word for sentence in sentences for word in sentence.lower().split()})
        for dialect, sentences in _DIALECT_SENTENCES.items()
        if dialect != "standard"
    }
    everything = sorted({word for own in words.values() for word in own})
    rng = np.random.default_rng(7)
    samples = []
    for dialect, own in words.items():
        for speaker in range(speakers):
            for index in range(texts):
                chosen = [
                    str(rng.choice(own if rng.random() < 0.35 else everything)) for _ in range(5)
                ]
                samples.append(
                    Sample(
                        id=f"{dialect}-{speaker}-{index}",
                        text=" ".join(chosen),
                        speaker_id=f"{dialect}-{speaker}",
                        labels=DialectLabels(dialect=dialect),
                        source=sources[speaker % len(sources)],
                    )
                )
    return samples


def write_noisy_corpus(directory: Path) -> Path:
    """Write :func:`make_noisy_samples` as a manifest corpus, for code that loads its own."""
    directory.mkdir(parents=True)
    with (directory / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        rows = csv.writer(handle)
        rows.writerow(["id", "text", "speaker_id", "dialect"])
        rows.writerows(
            (sample.id, sample.text, sample.speaker_id, sample.labels.dialect)
            for sample in make_noisy_samples()
        )
    return directory


@pytest.fixture
def synthetic_samples() -> list[Sample]:
    """A small labelled corpus spanning four classes and twelve speakers."""
    return make_samples()


@pytest.fixture
def synthetic_texts_and_labels(synthetic_samples: list[Sample]) -> tuple[list[str], list[str]]:
    """Parallel lists of texts and dialect-or-standard labels."""
    texts = [s.text or "" for s in synthetic_samples]
    labels = [s.labels.dialect or s.labels.family or "unknown" for s in synthetic_samples]
    return texts, labels


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded numpy random generator for deterministic tests."""
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def trained_text_artifact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small trained + saved text classifier, shared by the CLI/serve tests.

    Session-scoped: training even this tiny model dominates those tests'
    runtime, and every consumer only reads the artifact.
    """
    from tulip.pipeline import DialectClassifier

    artifact = tmp_path_factory.mktemp("trained-model") / "model"
    classifier = DialectClassifier(model="logistic_regression", features=["char_tfidf"], seed=42)
    classifier.fit(make_samples())
    classifier.save(artifact)
    return artifact


# Deliberately comma-free sentence templates: corpus builders below write
# naive (unquoted) CSV rows.
DIALECT_TEMPLATES: dict[str, str] = {
    "podhale": "Hej baca się pyto kaj się owce pasą na holi wariant {i}.",
    "silesia": "Jo żech je z Katowic i godom po naszymu cołki czos wariant {i}.",
    "kurpie": "U nos w boru psiwo warzą jesce po staremu wariant {i}.",
}


def write_manifest_corpus(
    directory: Path,
    *,
    speakers: int = 5,
    variants: int = 3,
    extra_rows: tuple[str, ...] = (),
) -> Path:
    """Write a small on-disk CSV manifest corpus and return its directory.

    Produces ``len(DIALECT_TEMPLATES) * speakers * variants`` labelled rows
    with several speakers per dialect, so speaker-disjoint splitting is
    exercisable. ``extra_rows`` appends raw CSV lines (e.g. duplicates or
    degenerate rows) for tests that need them.
    """
    rows = ["id,text,speaker_id,dialect"]
    for dialect, template in DIALECT_TEMPLATES.items():
        for speaker in range(speakers):
            for i in range(variants):
                text = template.format(i=f"{speaker}-{i}")
                rows.append(f"{dialect}-{speaker}-{i},{text},{dialect}-spk{speaker},{dialect}")
    rows.extend(extra_rows)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return directory


def make_manifest_experiment_config(
    corpus: Path,
    output_dir: Path,
    *,
    name: str = "mini-text",
    **overrides: object,
) -> ExperimentConfig:
    """Build a complete, runnable text-experiment config over a manifest corpus.

    Deduplication is off because the corpus's "wariant N" texts are
    intentionally near-identical; keyword ``overrides`` replace any
    ExperimentConfig field.
    """
    fields: dict[str, object] = {
        "name": name,
        "seed": 42,
        "data": DataConfig(
            datasets=[ComponentConfig(name="manifest", params={"root": str(corpus)})],
            root=corpus.parent,
            deduplicate=False,
            min_text_chars=10,
        ),
        "features": [ComponentConfig(name="char_tfidf")],
        "model": ComponentConfig(name="logistic_regression"),
        "split": SplitConfig(seed=42),
        "output_dir": output_dir,
    }
    fields.update(overrides)
    return ExperimentConfig.model_validate(fields)
