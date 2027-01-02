"""Pin the Extras workflow, which runs the slow tests and the newest heavy extras.

The CI test job leaves both out to keep pull requests fast, and the minimum job
runs the heavy extras only at their oldest versions. The Extras workflow runs
everything weekly, and it fails on any import skip, so a green run proves those
tests passed. These tests keep its install line in step with the optional modules
the suite imports, and keep it off the pull request path.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from conftest import FORBID_IMPORT_SKIPS_ENV, _missing_module

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = _ROOT / ".github" / "workflows"

#: The extra that provides each module a test imports with ``importorskip``.
#: ``None`` marks a core dependency. A gated test on a new module fails
#: ``test_every_gated_module_is_installed_by_the_job`` until it is listed here.
_EXTRA_FOR_MODULE: dict[str, str | None] = {
    "fastapi": "serve",
    "fasttext": "fasttext",
    "folium": "viz",
    "griffe": "docs",
    "huggingface_hub": "hf",
    "librosa": "audio",
    "lightgbm": "boosting",
    "lime": "explain",
    "matplotlib": "viz",
    "mkdocstrings": "docs",
    "parselmouth": "audio",
    "plotly": "viz",
    "scipy": None,
    "shap": "explain",
    "soundfile": "audio",
    "torch": "transformers",
    "transformers": "transformers",
    "umap": "umap",
    "uvicorn": "serve",
    "xgboost": "boosting",
}

_IMPORTORSKIP = re.compile(r"""importorskip\(\s*["']([\w.]+)["']""")
_EDITABLE_EXTRAS = re.compile(r'pip install -e "\.\[([^\]]+)\]"')


def _load(name: str) -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))
    return data


def _triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers: dict[str, Any] = workflow.get("on", workflow.get(True)) or {}
    return triggers


@pytest.fixture(scope="module")
def steps() -> list[dict[str, Any]]:
    job_steps: list[dict[str, Any]] = _load("extras.yml")["jobs"]["extras"]["steps"]
    return job_steps


def _runs(steps: list[dict[str, Any]]) -> list[str]:
    return [str(step["run"]) for step in steps if "run" in step]


def _gated_modules() -> set[str]:
    """Top-level modules the test suite imports through ``importorskip``."""
    found: set[str] = set()
    for path in (_ROOT / "tests").glob("test_*.py"):
        text = path.read_text(encoding="utf-8")
        found.update(name.split(".")[0] for name in _IMPORTORSKIP.findall(text))
    return found


class TestMissingModule:
    def test_reads_the_reason_of_a_test_skip(self) -> None:
        longrepr = ("tests/x.py", 3, "Skipped: could not import 'torch': No module named 'torch'")
        assert _missing_module(longrepr) == "torch"

    def test_reads_a_plain_reason(self) -> None:
        assert _missing_module("could not import 'umap': No module named 'umap'") == "umap"

    def test_keeps_a_dotted_module_name(self) -> None:
        reason = ("t.py", 1, "could not import 'scipy.sparse': boom")
        assert _missing_module(reason) == "scipy.sparse"

    @pytest.mark.parametrize(
        "longrepr",
        [
            ("t.py", 9, "Skipped: this platform does not let the test create a symlink"),
            "serve extra installed; invoking serve would bind a socket and block",
            None,
        ],
    )
    def test_ignores_every_other_skip(self, longrepr: object) -> None:
        assert _missing_module(longrepr) is None


def test_the_job_never_runs_on_pull_requests_or_releases() -> None:
    assert set(_triggers(_load("extras.yml"))) == {"schedule", "workflow_dispatch"}
    release = (_WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert "extras.yml" not in release


def test_cpu_torch_is_installed_before_the_extras(steps: list[dict[str, Any]]) -> None:
    runs = _runs(steps)
    torch = next(i for i, run in enumerate(runs) if run.startswith("pip install torch"))
    extras = next(i for i, run in enumerate(runs) if _EDITABLE_EXTRAS.search(run))
    assert "--index-url https://download.pytorch.org/whl/cpu" in runs[torch]
    assert torch < extras


def test_every_gated_module_is_installed_by_the_job(steps: list[dict[str, Any]]) -> None:
    gated = _gated_modules()
    assert gated, "found no importorskip calls; this check would prove nothing"
    unmapped = sorted(gated - set(_EXTRA_FOR_MODULE))
    assert not unmapped, f"add {unmapped} to _EXTRA_FOR_MODULE with the extra providing it"
    (match,) = (m for run in _runs(steps) if (m := _EDITABLE_EXTRAS.search(run)))
    installed = {extra.strip() for extra in match.group(1).split(",")}
    needed = {_EXTRA_FOR_MODULE[module] for module in gated} - {None}
    assert needed <= installed, f"the Extras job does not install {sorted(needed - installed)}"


def test_pytest_runs_everything_and_fails_on_import_skips(steps: list[dict[str, Any]]) -> None:
    (step,) = (step for step in steps if str(step.get("run", "")).startswith("pytest"))
    assert " -m " not in f" {step['run']} ", "a marker filter would leave the slow tests out"
    assert step.get("env", {}).get(FORBID_IMPORT_SKIPS_ENV) == "1"


def test_the_run_records_shows_and_uploads_its_coverage(steps: list[dict[str, Any]]) -> None:
    runs = _runs(steps)
    (tests,) = (run for run in runs if run.startswith("pytest"))
    assert "--cov=tulip" in tests and "--cov-report=xml" in tests
    assert any("coverage report" in run and "$GITHUB_STEP_SUMMARY" in run for run in runs)
    (upload,) = (s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@"))
    assert upload["with"]["path"] == "coverage.xml"


def test_pull_requests_still_skip_the_slow_tests() -> None:
    steps = _load("ci.yml")["jobs"]["test"]["steps"]
    (pytest_run,) = (
        str(step["run"]) for step in steps if str(step.get("run", "")).startswith("pytest")
    )
    assert '-m "not slow"' in pytest_run
