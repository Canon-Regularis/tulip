"""Every documented way to load a model warns that artifacts are pickles.

Loading a saved model unpickles it, which can run any code the file contains.
The load functions, the serve command and the docs must say so, and the check
the serving guide describes for a downloaded model must really happen before
anything is unpickled. The README pushed to the Hub is covered in
``test_deploy_hub.py``.
"""

from __future__ import annotations

import inspect
import os
import re
import shutil
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from tulip.cli.app import app
from tulip.deploy import ModelRegistry
from tulip.models import load_model, save_model
from tulip.pipeline import (
    DialectClassifier,
    HierarchicalDialectClassifier,
    MultimodalClassifier,
)
from tulip.serve import create_app

if TYPE_CHECKING:
    from collections.abc import Callable

runner = CliRunner()

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_GUIDE = _ROOT / "docs" / "guide" / "serving.md"
_ANCHOR = "only-load-models-you-trust"


def _words(text: str) -> str:
    """``text`` in lower case on one line, without comment or box markers."""
    return " ".join(re.sub(r"[#│|]", " ", text).lower().split())


def _assert_warns(text: str) -> None:
    words = _words(text)
    assert "pickle" in words
    assert "run" in words and "code" in words
    assert re.search(r"only (load|serve|mount)\b[^.]*\btrust", words), words


@pytest.mark.parametrize(
    "loader",
    [
        load_model,
        DialectClassifier.load,
        MultimodalClassifier.load,
        HierarchicalDialectClassifier.load,
        create_app,
    ],
    ids=lambda loader: loader.__qualname__,
)
def test_every_load_function_warns_in_its_docstring(loader: Callable[..., Any]) -> None:
    _assert_warns(inspect.getdoc(loader) or "")


def test_the_serve_command_warns_in_its_help() -> None:
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0, result.output
    _assert_warns(result.output)


@pytest.mark.parametrize(
    "document", ["docs/guide/serving.md", "docs/reference/deploy.md", "Dockerfile.serve"]
)
def test_the_docs_warn(document: str) -> None:
    text = (_ROOT / document).read_text(encoding="utf-8")
    # The section's own title, and links to it, are not the warning itself.
    _assert_warns(text.replace("Only load models you trust", ""))


def test_the_guide_says_to_compare_the_digest_before_serving() -> None:
    # Pasting one block must never both register and serve an unchecked model.
    guide = _GUIDE.read_text(encoding="utf-8")
    section = guide[guide.index("## Only load models you trust") : guide.index("## Endpoints")]
    check, serve = re.findall(r"```bash\n(.*?)```", section, flags=re.DOTALL)
    assert "registry add" in check and "registry resolve" in check
    assert "tulip serve" not in check
    assert "tulip serve" in serve
    assert "If they differ, stop" in section[: section.index("tulip serve dialect@3")]


def test_the_links_to_the_warning_match_its_heading() -> None:
    guide = _GUIDE.read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", guide, flags=re.MULTILINE)
    assert _ANCHOR in [heading.lower().replace(" ", "-") for heading in headings]
    assert guide.count(f"(#{_ANCHOR})") == 2  # the Hub and Docker sections
    deploy = (_ROOT / "docs/reference/deploy.md").read_text(encoding="utf-8")
    assert f"(../guide/serving.md#{_ANCHOR})" in deploy
    policy = (_ROOT / ".github/SECURITY.md").read_text(encoding="utf-8")
    assert f"/guide/serving/#{_ANCHOR})" in policy


class _RunsCode:
    """An estimator stand-in whose unpickling creates the ``marker`` folder."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Callable[..., None], tuple[str]]:
        return os.mkdir, (str(self.marker),)


@pytest.fixture
def marker(tmp_path: Path) -> Path:
    return tmp_path / "code-ran"


@pytest.fixture
def hostile_model(tmp_path: Path, marker: Path) -> Path:
    return save_model(_RunsCode(marker), tmp_path / "download", metadata={"task": "text"})


def test_loading_an_artifact_runs_the_code_in_it(hostile_model: Path, marker: Path) -> None:
    # The reason for the warnings, and proof that the marker detects unpickling.
    load_model(hostile_model)
    assert marker.is_dir()


def test_the_guides_digest_check_never_unpickles(
    hostile_model: Path, marker: Path, tmp_path: Path
) -> None:
    root = str(tmp_path / "registry")
    options = ["--name", "dialect", "--version", "3", "--registry", root]
    added = runner.invoke(app, ["registry", "add", str(hostile_model), *options])
    assert added.exit_code == 0, added.output
    resolved = runner.invoke(app, ["registry", "resolve", "dialect@3", "--registry", root])
    assert resolved.exit_code == 0, resolved.output
    # The reader compares the full digest, so it must be printed whole.
    assert ModelRegistry(root).resolve("dialect@3").digest in resolved.output
    assert not marker.exists()


def test_serving_a_swapped_registry_model_never_unpickles_it(
    hostile_model: Path,
    marker: Path,
    trained_text_artifact: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # If the check broke, the command must reach these assertions, not start a
    # real server and block.
    uvicorn: Any = types.ModuleType("uvicorn")
    uvicorn.run = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    store = ModelRegistry(tmp_path / "registry")
    entry = store.add(trained_text_artifact, name="dialect", version="3")
    shutil.copy2(hostile_model / "model.joblib", store.path_for(entry) / "model.joblib")
    result = runner.invoke(app, ["serve", "dialect@3", "--registry", str(store.root)])
    assert result.exit_code == 1
    assert "not the registered digest" in " ".join(result.output.split())
    assert not marker.exists()
