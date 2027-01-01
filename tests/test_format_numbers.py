"""A file in a format this tulip does not know is refused, and never guessed at.

docs/public-api.md promises this. A release without the check could not be told apart
from one with it later, so every reader has it from the start.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import pytest
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

from tulip._jsonio import require_known_format
from tulip.cli.app import app
from tulip.core.exceptions import DataError
from tulip.core.types import TaskType
from tulip.data.synthetic import SyntheticSpec, generate_corpus
from tulip.deploy import ModelRegistry, hub_readme
from tulip.evaluation import ModelCardSpec
from tulip.labels import LabelLevel
from tulip.models import load_model, save_model
from tulip.models.persistence import read_sidecar
from tulip.pipeline import (
    DialectClassifier,
    HierarchicalDialectClassifier,
    MultimodalClassifier,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tulip.core.types import Sample


def _edit(path: Path, **changes: Any) -> None:
    """Set keys of a JSON file; ``None`` removes one."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            del payload[key]
        else:
            payload[key] = value
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    model = LogisticRegression().fit([[0.0], [1.0]], ["podhale", "kurpie"])
    return save_model(model, tmp_path / "model", metadata={"target": "dialect", "task": "text"})


@pytest.fixture(scope="module")
def corpus() -> list[Sample]:
    spec = SyntheticSpec(
        n_speakers_per_dialect=2,
        samples_per_speaker=3,
        dialects=("podhale", "silesia"),
        include_standard=False,
    )
    return generate_corpus(spec)


def _save_fusion(corpus: list[Sample], target: Path) -> Path:
    def fitted() -> DialectClassifier:
        return DialectClassifier(model="naive_bayes", features=["char_tfidf"]).fit(corpus)

    # Only saving needs the audio half, so a text model stands in for it.
    audio = fitted()
    audio.task = TaskType.AUDIO
    return MultimodalClassifier(text=fitted(), audio=audio).save(target)


def _save_hierarchical(corpus: list[Sample], target: Path) -> Path:
    classifier = HierarchicalDialectClassifier(
        levels=(LabelLevel.DIALECT, LabelLevel.FAMILY),
        model="naive_bayes",
        features=["char_tfidf"],
    )
    return classifier.fit(corpus).save(target)


# ------------------------------------------------------------------- the check


@pytest.mark.parametrize("found", [1, 2])
def test_every_number_up_to_the_newest_is_accepted(tmp_path: Path, found: int) -> None:
    require_known_format({"format_version": found}, tmp_path, what="thing", known=2)


def test_a_file_without_a_number_counts_as_format_1(tmp_path: Path) -> None:
    require_known_format({}, tmp_path, what="thing", known=1)


@pytest.mark.parametrize("found", [3, 0, -1, "1", 1.0, True, None, [1]])
def test_anything_else_is_refused(tmp_path: Path, found: object) -> None:
    with pytest.raises(DataError, match=r"thing at .* has format_version .* only up to 2"):
        require_known_format({"format_version": found}, tmp_path, what="thing", known=2)


# ------------------------------------------------------------------ the readers


def test_a_model_in_an_unknown_format_is_refused_before_it_is_unpickled(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _edit(model_dir / "metadata.json", format_version=2)
    unpickled: list[object] = []
    monkeypatch.setattr("tulip.models.persistence.joblib.load", unpickled.append)
    with pytest.raises(DataError, match="format_version 2"):
        load_model(model_dir)
    assert unpickled == []


def test_a_model_without_a_format_number_still_loads(model_dir: Path) -> None:
    _edit(model_dir / "metadata.json", format_version=None)
    model, _ = load_model(model_dir)
    assert list(model.classes_) == ["kurpie", "podhale"]


def test_a_missing_sidecar_is_named(tmp_path: Path) -> None:
    with pytest.raises(DataError, match=r"model sidecar not found: .*metadata\.json"):
        read_sidecar(tmp_path)


def test_a_model_in_an_unknown_format_cannot_be_registered(model_dir: Path, tmp_path: Path) -> None:
    _edit(model_dir / "metadata.json", format_version=2)
    registry = ModelRegistry(tmp_path / "registry")
    with pytest.raises(DataError, match="format_version 2"):
        registry.add(model_dir, name="dialect", version="1")
    assert registry.entries() == []


def test_a_model_in_an_unknown_format_gets_no_hub_readme(model_dir: Path, tmp_path: Path) -> None:
    entry = ModelRegistry(tmp_path / "registry").add(model_dir, name="dialect", version="1")
    _edit(model_dir / "metadata.json", format_version=2)
    spec = ModelCardSpec(
        license="cc-by-nc-4.0",
        intended_use="Research on dialect texts.",
        training_data="Forty made-up texts.",
        evaluation_data="Ten made-up texts by other speakers.",
        limitations="It knows two classes.",
    )
    with pytest.raises(DataError, match="format_version 2"):
        hub_readme(entry, model_dir, spec, repo_id="someone/model")


def test_a_model_in_an_unknown_format_gets_no_card(model_dir: Path) -> None:
    _edit(model_dir / "metadata.json", format_version=2)
    result = CliRunner().invoke(app, ["card", "model", str(model_dir)])
    assert result.exit_code == 1
    # Rich colours the number on its own when FORCE_COLOR is set.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "format_version 2" in " ".join(plain.split())


def test_a_registry_in_an_unknown_format_is_refused(model_dir: Path, tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry")
    registry.add(model_dir, name="dialect", version="1")
    index = tmp_path / "registry" / "registry.json"
    _edit(index, schema_version=2, entries=None)
    before = index.read_bytes()

    with pytest.raises(DataError, match="schema_version 2"):
        registry.entries()
    with pytest.raises(DataError, match="schema_version 2"):
        registry.add(model_dir, name="dialect", version="2")
    assert index.read_bytes() == before


def test_a_registry_is_saved_with_the_current_number(
    model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ModelRegistry(tmp_path / "registry")
    registry.add(model_dir, name="dialect", version="1")
    monkeypatch.setattr("tulip.deploy.registry_store.INDEX_SCHEMA_VERSION", 2)
    registry.promote("dialect", "1")

    index = json.loads((tmp_path / "registry" / "registry.json").read_text(encoding="utf-8"))
    assert index["schema_version"] == 2


def test_a_registry_without_a_format_number_still_loads(model_dir: Path, tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry")
    registry.add(model_dir, name="dialect", version="1")
    _edit(tmp_path / "registry" / "registry.json", schema_version=None)
    assert [entry.version for entry in registry.entries()] == ["1"]


@pytest.mark.parametrize(
    ("save", "load", "sidecar"),
    [
        pytest.param(_save_fusion, MultimodalClassifier.load, "fusion.json", id="fusion"),
        pytest.param(
            _save_hierarchical,
            HierarchicalDialectClassifier.load,
            "hierarchical.json",
            id="hierarchical",
        ),
    ],
)
def test_composite_models_carry_a_format_number(
    save: Callable[[list[Sample], Path], Path],
    load: Callable[[Path], Any],
    sidecar: str,
    corpus: list[Sample],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = save(corpus, tmp_path / "composite")
    assert json.loads((saved / sidecar).read_text(encoding="utf-8"))["format_version"] == 1

    # Saved before the number existed.
    _edit(saved / sidecar, format_version=None)
    assert load(saved).predict_samples(corpus[:1])[0].label

    _edit(saved / sidecar, format_version=2)
    loaded: list[object] = []
    monkeypatch.setattr(DialectClassifier, "load", loaded.append)
    with pytest.raises(DataError, match="format_version 2"):
        load(saved)
    assert loaded == []
