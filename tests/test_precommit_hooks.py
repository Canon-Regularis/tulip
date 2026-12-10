"""Keep the pre-commit mypy hook seeing what CI's type check sees.

The hook runs mypy in pre-commit's own isolated env, which holds only the
packages listed under its ``additional_dependencies``. CI installs the package
with its dev extra instead. When a typed core dependency is missing from the
hook, mypy reports it as a missing module and every decorator it provides as
untyped, so the hook fails locally while CI stays green. These tests read the
committed files, so a new core dependency that the hook does not install fails
here first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import tomllib
import yaml
from packaging.requirements import Requirement

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]

_MYPY_MIRROR = "https://github.com/pre-commit/mirrors-mypy"

#: Distributions whose import name is not their normalised distribution name.
_IMPORT_NAMES = {"scikit-learn": "sklearn", "pyyaml": "yaml"}


def _pyproject() -> dict[str, Any]:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        data: dict[str, Any] = tomllib.load(handle)
    return data


@pytest.fixture(scope="module")
def mypy_repo() -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load(
        (_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    (repo,) = (repo for repo in config["repos"] if repo["repo"] == _MYPY_MIRROR)
    return repo


@pytest.fixture(scope="module")
def mypy_hook(mypy_repo: dict[str, Any]) -> dict[str, Any]:
    (hook,) = (hook for hook in mypy_repo["hooks"] if hook["id"] == "mypy")
    return hook


def _import_name(distribution: str) -> str:
    normalised = distribution.lower()
    return _IMPORT_NAMES.get(normalised, normalised.replace("-", "_"))


def _untyped_modules() -> set[str]:
    """Top-level modules mypy is told to treat as untyped when absent."""
    overrides = _pyproject()["tool"]["mypy"].get("overrides", [])
    return {
        module.removesuffix(".*")
        for override in overrides
        if override.get("ignore_missing_imports")
        for module in override["module"]
    }


def _dev_requirements() -> list[Requirement]:
    return [Requirement(spec) for spec in _pyproject()["project"]["optional-dependencies"]["dev"]]


def test_every_typed_core_dependency_is_installed_in_the_hook(
    mypy_hook: dict[str, Any],
) -> None:
    installed = set(mypy_hook.get("additional_dependencies", []))
    untyped = _untyped_modules()
    missing = [
        spec
        for spec in _pyproject()["project"]["dependencies"]
        if _import_name(Requirement(spec).name) not in untyped and spec not in installed
    ]
    assert not missing, (
        f"the pre-commit mypy hook does not install {missing}; add each to its "
        "additional_dependencies with the same specifier as pyproject.toml"
    )


def test_every_dev_stub_package_is_installed_in_the_hook(mypy_hook: dict[str, Any]) -> None:
    installed = set(mypy_hook.get("additional_dependencies", []))
    stubs = [str(req) for req in _dev_requirements() if req.name.lower().startswith("types-")]
    assert stubs, "the dev extra lists no stub packages; this check would prove nothing"
    missing = [spec for spec in stubs if spec not in installed]
    assert not missing, f"the pre-commit mypy hook does not install the stubs {missing}"


def test_the_hook_runs_the_mypy_version_dev_installs(mypy_repo: dict[str, Any]) -> None:
    (mypy,) = (req for req in _dev_requirements() if req.name == "mypy")
    floors = [spec.version for spec in mypy.specifier if spec.operator == ">="]
    assert floors == [mypy_repo["rev"].removeprefix("v")], (
        f"the hook pins mypy {mypy_repo['rev']} but the dev extra asks for {mypy}"
    )


def test_the_hook_reads_mypys_own_config(mypy_hook: dict[str, Any]) -> None:
    # A file list would make mypy resolve imports from the files it is handed,
    # not from [tool.mypy] packages and mypy_path.
    assert mypy_hook["pass_filenames"] is False
    assert mypy_hook["args"] == []
