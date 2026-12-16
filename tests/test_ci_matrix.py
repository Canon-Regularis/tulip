"""Pin the CI test matrix: a Windows entry, and one coverage artifact per entry.

tulip is developed on Windows and has Windows-only code paths, so the test job
runs one Windows entry beside the Linux ones. Every entry uploads a coverage
artifact, and upload-artifact fails on a duplicate name, so the name must tell
the operating systems apart as well as the Python versions.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

# tests/ sits directly under the repository root.
_CI = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"

_EXPRESSION = re.compile(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}")


@pytest.fixture(scope="module")
def test_job() -> dict[str, Any]:
    workflow: dict[str, Any] = yaml.safe_load(_CI.read_text(encoding="utf-8"))
    job: dict[str, Any] = workflow["jobs"]["test"]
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
