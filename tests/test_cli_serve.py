"""CLI tests for the serve command.

Binding a socket would hang a unit test, so ``uvicorn`` is replaced by a fake
module whose ``run`` records what it was given. That covers what the command
does before a server starts: which artifact it loads, which version and digest
it reports, and that a registry artifact whose bytes no longer match its digest
is refused before anything is unpickled. The last test checks the clean failure
when the serve extra is absent, and is skipped when the extra is installed.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from tulip.cli.app import app
from tulip.deploy import ModelRegistry, artifact_digest
from tulip.utils import optional

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

runner = CliRunner()


class _FakeUvicorn(types.ModuleType):
    """A ``uvicorn`` module whose ``run`` is the given callable."""

    def __init__(self, run: Callable[..., None]) -> None:
        super().__init__("uvicorn")
        self.run = run


class _Recorder:
    """Stands in for ``create_app`` and ``uvicorn.run``, keeping each call."""

    def __init__(self) -> None:
        self.apps: list[dict[str, Any]] = []
        self.runs: list[dict[str, Any]] = []

    def create_app(self, model_path: Path, **kwargs: Any) -> object:
        self.apps.append({"model_path": model_path, **kwargs})
        return self

    def run(self, app_instance: object, **kwargs: Any) -> None:
        self.runs.append({"app": app_instance, **kwargs})


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()
    monkeypatch.setitem(sys.modules, "uvicorn", _FakeUvicorn(recorder.run))
    monkeypatch.setattr("tulip.serve.app.create_app", recorder.create_app)
    return recorder


@pytest.fixture
def registry(trained_text_artifact: Path, tmp_path: Path) -> ModelRegistry:
    store = ModelRegistry(tmp_path / "registry")
    store.add(trained_text_artifact, name="dialect", version="3")
    store.promote("dialect", "3")
    return store


def test_a_model_directory_is_served_with_its_digest(
    recorder: _Recorder, trained_text_artifact: Path
) -> None:
    result = runner.invoke(
        app, ["serve", str(trained_text_artifact), "--host", "127.0.0.2", "--port", "9001"]
    )
    assert result.exit_code == 0, result.output
    assert recorder.apps == [
        {
            "model_path": trained_text_artifact,
            "model_version": None,
            "model_digest": artifact_digest(trained_text_artifact),
        }
    ]
    assert recorder.runs == [{"app": recorder, "host": "127.0.0.2", "port": 9001}]


def test_a_registry_reference_is_served_from_its_verified_artifact(
    recorder: _Recorder, registry: ModelRegistry
) -> None:
    entry = registry.resolve("dialect@production")
    result = runner.invoke(app, ["serve", "dialect@production", "--registry", str(registry.root)])
    assert result.exit_code == 0, result.output
    assert recorder.apps == [
        {
            "model_path": registry.path_for(entry),
            "model_version": "3",
            "model_digest": entry.digest,
        }
    ]
    assert recorder.runs[0]["host"] == "127.0.0.1" and recorder.runs[0]["port"] == 8000


def test_a_tampered_registry_artifact_is_refused_before_loading(
    recorder: _Recorder, registry: ModelRegistry
) -> None:
    entry = registry.resolve("dialect@production")
    stored = registry.path_for(entry) / "model.joblib"
    stored.write_bytes(stored.read_bytes() + b"tampered")
    result = runner.invoke(app, ["serve", "dialect", "--registry", str(registry.root)])
    assert result.exit_code == 1
    # Rich wraps the message, and where depends on the temporary path's length.
    assert "not the registered digest" in " ".join(result.output.split())
    assert recorder.apps == [] and recorder.runs == []


def test_an_unknown_registry_reference_fails_cleanly(
    recorder: _Recorder, registry: ModelRegistry
) -> None:
    result = runner.invoke(app, ["serve", "ghost@production", "--registry", str(registry.root)])
    assert result.exit_code == 1
    assert "error:" in result.output
    assert recorder.apps == [] and recorder.runs == []


def test_the_real_app_reports_the_registry_version_and_digest(
    monkeypatch: pytest.MonkeyPatch, registry: ModelRegistry
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    served: list[Any] = []

    def run(app_instance: Any, **kwargs: Any) -> None:
        served.append(app_instance)

    monkeypatch.setitem(sys.modules, "uvicorn", _FakeUvicorn(run))
    result = runner.invoke(app, ["serve", "dialect@3", "--registry", str(registry.root)])
    assert result.exit_code == 0, result.output
    response = TestClient(served[0]).post("/predict/text", json={"text": "Dzień dobry"})
    assert response.status_code == 200, response.text
    entry = registry.resolve("dialect@3")
    assert response.headers["X-Model-Version"] == "3"
    assert response.headers["X-Model-Digest"] == entry.digest


@pytest.mark.skipif(
    optional.is_available("fastapi") and optional.is_available("uvicorn"),
    reason="serve extra installed; invoking serve would bind a socket and block",
)
def test_serve_without_the_extra_fails_cleanly(tmp_path: Path) -> None:
    from conftest import make_manifest_experiment_config, write_manifest_corpus
    from tulip.data import DatasetBuilder
    from tulip.pipeline import DialectClassifier

    corpus = write_manifest_corpus(tmp_path / "corpus", speakers=6, variants=2)
    config = make_manifest_experiment_config(corpus, tmp_path / "artifacts", name="serve-cli")
    splits = DatasetBuilder(config.data).build(config.split, target=config.target)
    model_dir = tmp_path / "model"
    DialectClassifier(model="logistic_regression", features=["char_tfidf"], seed=42).fit(
        splits.train
    ).save(model_dir)

    result = runner.invoke(app, ["serve", str(model_dir)])
    # No server started; the missing serve extra surfaces as a non-zero exit.
    assert result.exit_code != 0
