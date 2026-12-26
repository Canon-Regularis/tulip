"""Pin what CI installs: uv.lock in the blocking jobs, the newest in the canary.

A blocking job that resolves dependencies on the day it runs can turn red on a
pull request that changed nothing about them, and it tests versions the lock and
the committed boards do not name. So every job that installs tulip takes its
versions from uv.lock, except the minimum job, which stops at a fixed date
instead (tests/test_minimum_versions.py). One scheduled canary installs the
newest releases. These tests read the committed files, so a job that slips back to open
ranges fails here.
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
_WORKFLOWS = _ROOT / ".github" / "workflows"

#: The extras each locked job installs. The docker jobs install inside their
#: images, which tests/test_docker_images.py covers.
_LOCKED_JOBS: dict[tuple[str, str], set[str]] = {
    ("ci.yml", "lint"): {"dev"},
    ("ci.yml", "typecheck"): {"dev"},
    ("ci.yml", "test"): {"dev", "boosting", "viz", "explain", "serve", "hf", "audio"},
    ("ci.yml", "repro"): {"audio"},
    ("ci.yml", "docs"): {"docs"},
    ("ci.yml", "metadata"): set(),
    ("docs.yml", "deploy"): {"docs"},
}
_JOB_IDS = [f"{workflow}:{job}" for workflow, job in _LOCKED_JOBS]

_EXTRA_FLAG = re.compile(r"--extra (\S+)")
_UV_RELEASE = re.compile(r'"uv==(\d+\.\d+\.\d+)"')


def _load(name: str) -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))
    return data


def _steps(workflow: str, job: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = _load(workflow)["jobs"][job]["steps"]
    return steps


def _runs(steps: list[dict[str, Any]]) -> list[str]:
    return [str(step["run"]) for step in steps if "run" in step]


def _action(steps: list[dict[str, Any]], action: str) -> dict[str, Any]:
    """The ``with`` block of the one step that uses ``action``."""
    (step,) = (step for step in steps if str(step.get("uses", "")).startswith(f"{action}@"))
    inputs: dict[str, Any] = step["with"]
    return inputs


def _uv_jobs() -> list[tuple[str, str]]:
    return [
        (path.name, name)
        for path in sorted(_WORKFLOWS.glob("*.yml"))
        for name, job in _load(path.name)["jobs"].items()
        if any("astral-sh/setup-uv@" in str(step.get("uses", "")) for step in job.get("steps", []))
    ]


@pytest.mark.parametrize(("workflow", "job"), _LOCKED_JOBS, ids=_JOB_IDS)
def test_the_job_installs_exactly_the_locked_versions(workflow: str, job: str) -> None:
    steps = _steps(workflow, job)
    runs = _runs(steps)
    assert not [run for run in runs if "pip install" in run], "pip ignores uv.lock"
    (sync,) = (run for run in runs if "uv sync" in run)
    assert sync.startswith("uv sync --locked")
    assert set(_EXTRA_FLAG.findall(sync)) == _LOCKED_JOBS[workflow, job]
    assert runs.index(sync) == 0, "a command ran before the locked install"
    # Without this, the later steps would not find the tools uv installed.
    assert _action(steps, "astral-sh/setup-uv")["activate-environment"] is True


def test_no_other_ci_job_installs_the_project() -> None:
    # Outside the locked jobs, pip may install only packaging tools and the wheel
    # that the test below checks, whatever form the command takes.
    for name, job in _load("ci.yml")["jobs"].items():
        if ("ci.yml", name) in _LOCKED_JOBS:
            continue
        for line in "\n".join(_runs(job["steps"])).splitlines():
            if "pip install" in line or "uv sync" in line:
                if name == "minimum" and line.startswith("uv pip install "):
                    continue  # tests/test_minimum_versions.py checks these
                allowed = line == "pip install build twine" or "--constraint" in line
                assert allowed, f"{name}: {line}: list the job in _LOCKED_JOBS and use `uv sync`"


def test_the_built_wheel_is_checked_with_the_locked_versions() -> None:
    (smoke,) = (run for run in _runs(_steps("ci.yml", "build")) if "dist/*.whl" in run)
    export = re.search(r"^uv export --locked .*--output-file (\S+)$", smoke, flags=re.MULTILINE)
    assert export
    install = next(line for line in smoke.splitlines() if "pip install" in line)
    assert f"--constraint {export.group(1)} dist/*.whl" in install
    assert smoke.index("uv export") < smoke.index(install)


@pytest.mark.parametrize(("workflow", "job"), _uv_jobs())
def test_setup_uv_matches_the_rest_of_the_job(workflow: str, job: str) -> None:
    steps = _steps(workflow, job)
    uv = _action(steps, "astral-sh/setup-uv")
    release = _UV_RELEASE.search((_WORKFLOWS / "audit.yml").read_text(encoding="utf-8"))
    assert release and uv["version"] == release.group(1), "every workflow runs one uv release"
    # uv would otherwise pick a Python by itself, and every matrix entry could
    # quietly test the same one.
    assert uv["python-version"] == _action(steps, "actions/setup-python")["python-version"]
    if uv.get("enable-cache") is not False:
        assert uv["cache-dependency-glob"] == "uv.lock"
        assert uv["cache-suffix"] == job, "two jobs sharing a cache keep only the first one's"


def test_the_canary_installs_the_newest_releases_of_what_ci_tests() -> None:
    runs = _runs(_steps("canary.yml", "canary"))
    assert not [run for run in runs if "uv" in run.split() or "lock" in run]
    install = next(run for run in runs if "pip install" in run)
    extras = re.fullmatch(r'pip install -e "\.\[([^\]]+)\]"', install)
    assert extras, install
    assert set(extras.group(1).split(",")) == _LOCKED_JOBS["ci.yml", "test"] | {"docs"}


def test_the_canary_runs_the_checks_ci_gates_on() -> None:
    canary = _runs(_steps("canary.yml", "canary"))
    for command in (
        "ruff format --check src tests .github/scripts",
        "ruff check src tests .github/scripts",
        "lint-imports",
        "mypy",
        "mkdocs build --strict",
    ):
        assert command in canary
        assert any(command in _runs(_steps("ci.yml", job)) for job in ("lint", "typecheck", "docs"))
    assert 'pytest -q -m "not slow"' in canary


def test_the_canary_blocks_nothing_and_says_what_it_is() -> None:
    canary = _load("canary.yml")
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers = canary.get("on", canary.get(True))
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert "canary" in canary["name"].lower() and "latest dependencies" in canary["name"]
    for path in _WORKFLOWS.glob("*.yml"):
        for job in _load(path.name)["jobs"].values():
            assert "canary.yml" not in str(job.get("uses", "")), path.name


def test_just_install_matches_the_ci_test_job() -> None:
    justfile = (_ROOT / "justfile").read_text(encoding="utf-8")
    extras = re.search(r'^extras := "(.+)"$', justfile, flags=re.MULTILINE)
    assert extras
    assert set(_EXTRA_FLAG.findall(extras.group(1))) == _LOCKED_JOBS["ci.yml", "test"]
    recipe = justfile.split("\ninstall:\n", 1)[1].split("\n\n", 1)[0]
    assert "uv sync --locked --inexact {{ extras }}" in recipe


def test_the_extras_exist() -> None:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        declared = set(tomllib.load(handle)["project"]["optional-dependencies"])
    assert set().union(*_LOCKED_JOBS.values()) <= declared
