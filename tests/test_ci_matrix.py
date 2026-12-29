"""Pin the CI test matrix: a Windows entry, and coverage from every entry.

tulip is developed on Windows and has Windows-only code paths, so the test job
runs one Windows entry beside the Linux ones. Every entry uploads a coverage
artifact, and upload-artifact fails on a duplicate name, so the name must tell
the operating systems apart as well as the Python versions. The coverage job
combines them and shows the result in the run summary.
"""

from __future__ import annotations

import fnmatch
import itertools
import re
from pathlib import Path
from typing import Any

import pytest
import tomllib
import yaml

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_CI = _ROOT / ".github" / "workflows" / "ci.yml"

_EXPRESSION = re.compile(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}")


@pytest.fixture(scope="module")
def test_job() -> dict[str, Any]:
    workflow: dict[str, Any] = yaml.safe_load(_CI.read_text(encoding="utf-8"))
    job: dict[str, Any] = workflow["jobs"]["test"]
    return job


@pytest.fixture(scope="module")
def coverage_job() -> dict[str, Any]:
    workflow: dict[str, Any] = yaml.safe_load(_CI.read_text(encoding="utf-8"))
    job: dict[str, Any] = workflow["jobs"]["coverage"]
    return job


def _entries(matrix: dict[str, Any]) -> list[dict[str, str]]:
    """Expand a GitHub Actions matrix: the cross product, then its `include` rows."""
    axes = {key: values for key, values in matrix.items() if key not in ("include", "exclude")}
    entries = [
        {key: str(value) for key, value in zip(axes, combination, strict=True)}
        for combination in itertools.product(*axes.values())
    ]
    excluded = [{k: str(v) for k, v in row.items()} for row in matrix.get("exclude", [])]
    entries = [e for e in entries if not any(row.items() <= e.items() for row in excluded)]
    entries.extend({k: str(v) for k, v in row.items()} for row in matrix.get("include", []))
    return entries


def _render(template: str, entry: dict[str, str]) -> str:
    return _EXPRESSION.sub(lambda match: entry[match.group(1)], template)


def test_the_job_runs_on_the_matrix_os(test_job: dict[str, Any]) -> None:
    assert test_job["runs-on"] == "${{ matrix.os }}"


def test_windows_runs_on_the_newest_python_tested(test_job: dict[str, Any]) -> None:
    entries = _entries(test_job["strategy"]["matrix"])
    newest = max(
        (entry["python-version"] for entry in entries), key=lambda v: tuple(map(int, v.split(".")))
    )
    assert {"os": "windows-latest", "python-version": newest} in entries


def test_every_entry_uploads_a_distinct_coverage_artifact(test_job: dict[str, Any]) -> None:
    (upload,) = (
        step
        for step in test_job["steps"]
        if str(step.get("uses", "")).startswith("actions/upload-artifact")
    )
    names = [
        _render(upload["with"]["name"], entry) for entry in _entries(test_job["strategy"]["matrix"])
    ]
    assert len(names) == len(set(names)), f"duplicate artifact names: {sorted(names)}"


def _step(job: dict[str, Any], action: str) -> dict[str, Any]:
    (step,) = (s for s in job["steps"] if str(s.get("uses", "")).startswith(f"actions/{action}@"))
    return step


def test_the_coverage_job_combines_what_every_entry_uploads(
    test_job: dict[str, Any], coverage_job: dict[str, Any]
) -> None:
    (tests,) = (s for s in test_job["steps"] if str(s.get("run", "")).startswith("pytest"))
    upload, download = _step(test_job, "upload-artifact"), _step(coverage_job, "download-artifact")
    assert upload["with"]["path"] == tests["env"]["COVERAGE_FILE"]
    entries = _entries(test_job["strategy"]["matrix"])
    for entry in entries:
        assert fnmatch.fnmatch(_render(upload["with"]["name"], entry), download["with"]["pattern"])
    # The files land in one folder, so two with one name would overwrite each other.
    assert download["with"]["merge-multiple"] is True
    assert len({_render(upload["with"]["path"], entry) for entry in entries}) == len(entries)
    commands = coverage_job["steps"][-1]["run"]
    assert f"coverage combine {download['with']['path']}/*" in commands
    assert "$GITHUB_STEP_SUMMARY" in commands
    # Combining deletes the files, so the summary must read their names before that.
    assert commands.index("jobs=$(basename") < commands.index("coverage combine")


def test_the_coverage_job_reports_even_when_a_test_entry_failed(
    coverage_job: dict[str, Any],
) -> None:
    assert coverage_job["needs"] == "test"
    assert coverage_job["if"] == "${{ !cancelled() }}"
    # The test entries check the floor, so one drop does not fail two jobs.
    reports = re.findall(r"coverage report\b.*", coverage_job["steps"][-1]["run"])
    assert reports and all("--fail-under=0" in report for report in reports)
    # Without the parent commit there is nothing to compare the change with.
    assert _step(coverage_job, "checkout")["with"]["fetch-depth"] == 2


def test_the_coverage_floor_stays_near_the_measured_figure() -> None:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        settings = tomllib.load(handle)["tool"]["coverage"]
    assert settings["report"]["fail_under"] >= 90
    assert settings["report"]["precision"] >= 1, "90.6 would round up and pass a floor of 91"
    assert settings["run"]["relative_files"] is True, "Linux and Windows paths would not combine"


def test_the_expansion_matches_github_for_a_known_matrix() -> None:
    # Guards the helper above: the cross product, minus excludes, plus includes.
    matrix = {
        "os": ["ubuntu-latest"],
        "python-version": ["3.11", "3.14"],
        "exclude": [{"python-version": "3.11"}],
        "include": [{"os": "windows-latest", "python-version": "3.14"}],
    }
    assert _entries(matrix) == [
        {"os": "ubuntu-latest", "python-version": "3.14"},
        {"os": "windows-latest", "python-version": "3.14"},
    ]
