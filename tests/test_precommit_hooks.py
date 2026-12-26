"""Keep the pre-commit hooks running what CI runs.

The ruff and mypy hooks take their versions from ``uv.lock`` through uv. A version
of their own would fall behind the lock, because Dependabot moves the two in
separate pull requests, and a commit that passes an old hook can still fail CI.
These tests read the committed files, so a hook that goes back to its own version,
or that checks with other packages than CI, fails here first.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import tomllib
import yaml

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]

#: Each hook that runs a tool from uv.lock, with its command and arguments.
_LOCKED_HOOKS: dict[str, tuple[str, list[str]]] = {
    "ruff-check": ("ruff check --force-exclude", ["--fix"]),
    "ruff-format": ("ruff format --force-exclude", []),
    "mypy": ("mypy", []),
}

_EXTRA_FLAG = re.compile(r"--extra (\S+)")


def _yaml(*parts: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(_ROOT.joinpath(*parts).read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def repos() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = _yaml(".pre-commit-config.yaml")["repos"]
    return entries


@pytest.fixture(scope="module")
def local_hooks(repos: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {hook["id"]: hook for repo in repos if repo["repo"] == "local" for hook in repo["hooks"]}


@pytest.fixture(scope="module")
def typecheck_steps() -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = _yaml(".github", "workflows", "ci.yml")["jobs"]["typecheck"][
        "steps"
    ]
    return steps


def test_the_local_hooks_are_the_ones_checked_here(local_hooks: dict[str, Any]) -> None:
    assert set(local_hooks) == set(_LOCKED_HOOKS)


@pytest.mark.parametrize("hook_id", _LOCKED_HOOKS)
def test_the_hook_runs_the_locked_tool(local_hooks: dict[str, Any], hook_id: str) -> None:
    # --active uses pre-commit's environment, not .venv. It lasts between commits;
    # with --isolated, mypy would lose its cache each time and take many times longer.
    # --python overrides UV_PYTHON and .python-version: a version other than
    # pre-commit's own would make uv delete the environment it is running from.
    # --frozen never edits uv.lock.
    command, args = _LOCKED_HOOKS[hook_id]
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    uv_run = f"uv run --active --python '{project['requires-python']}' --frozen --extra dev"
    assert local_hooks[hook_id]["entry"] == f"{uv_run} {command}"
    assert local_hooks[hook_id].get("args", []) == args


def test_only_the_generic_hooks_come_from_another_repository(repos: list[dict[str, Any]]) -> None:
    # A repository that supplies ruff or mypy brings its own version of it.
    remote = [repo["repo"] for repo in repos if repo["repo"] != "local"]
    assert remote == ["https://github.com/pre-commit/pre-commit-hooks"]


@pytest.mark.parametrize("hook_id", _LOCKED_HOOKS)
def test_the_hook_installs_only_the_uv_release_ci_uses(
    local_hooks: dict[str, Any], typecheck_steps: list[dict[str, Any]], hook_id: str
) -> None:
    (setup_uv,) = (step for step in typecheck_steps if "setup-uv@" in str(step.get("uses", "")))
    hook = local_hooks[hook_id]
    assert hook["language"] == "python"
    assert hook["additional_dependencies"] == [f"uv=={setup_uv['with']['version']}"]


@pytest.mark.parametrize("hook_id", _LOCKED_HOOKS)
def test_the_hook_installs_the_extras_the_typecheck_job_does(
    local_hooks: dict[str, Any], typecheck_steps: list[dict[str, Any]], hook_id: str
) -> None:
    # Without a typed dependency, mypy reports a missing module and every decorator
    # it provides as untyped, so the hook would fail while CI stays green.
    (sync,) = (str(step["run"]) for step in typecheck_steps if "uv sync" in str(step.get("run")))
    assert _EXTRA_FLAG.findall(local_hooks[hook_id]["entry"]) == _EXTRA_FLAG.findall(sync)


def test_the_mypy_hook_reads_mypys_own_config(local_hooks: dict[str, Any]) -> None:
    # A file list would make mypy resolve imports from the files it is handed,
    # not from [tool.mypy] packages and mypy_path.
    assert local_hooks["mypy"]["pass_filenames"] is False


@pytest.mark.parametrize("tool", ["ruff", "mypy"])
def test_the_lock_holds_one_version_of_the_tool(tool: str) -> None:
    # With two, one per Python range, the hook and CI could pick different ones.
    lock = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = [package["version"] for package in lock["package"] if package["name"] == tool]
    assert len(versions) == 1, versions


def test_dependabot_updates_the_remaining_hooks() -> None:
    entries = [
        entry
        for entry in _yaml(".github", "dependabot.yml")["updates"]
        if entry["package-ecosystem"] == "pre-commit"
    ]
    assert [entry["directory"] for entry in entries] == ["/"]
