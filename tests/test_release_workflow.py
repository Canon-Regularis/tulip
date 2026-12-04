"""Pin the release workflow's order: test, build, publish to PyPI, then Release.

PyPI never accepts the same version twice, and a GitHub Release can mint a
Zenodo DOI, so the order of these jobs is a guarantee, not a style choice. These
tests read the committed workflow files, so an edit that runs the jobs in
parallel again, or publishes without testing the tag, fails here first.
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


def _load(name: str) -> dict[str, Any]:
    data: dict[Any, Any] = yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))
    return data


def _triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers: dict[str, Any] = workflow.get("on", workflow.get(True)) or {}
    return triggers


def _needs(job: dict[str, Any]) -> set[str]:
    needs = job.get("needs", [])
    return {needs} if isinstance(needs, str) else set(needs)


@pytest.fixture(scope="module")
def release_jobs() -> dict[str, Any]:
    jobs: dict[str, Any] = _load("release.yml")["jobs"]
    return jobs


def test_ci_can_be_called_by_another_workflow() -> None:
    assert "workflow_call" in _triggers(_load("ci.yml"))


def test_release_runs_the_full_ci_suite_first(release_jobs: dict[str, Any]) -> None:
    assert release_jobs["ci"]["uses"] == "./.github/workflows/ci.yml"
    assert _needs(release_jobs["build"]) == {"ci"}


def test_pypi_publishes_only_a_built_and_tested_distribution(
    release_jobs: dict[str, Any],
) -> None:
    assert _needs(release_jobs["pypi"]) == {"build"}


def test_github_release_waits_for_the_pypi_upload(release_jobs: dict[str, Any]) -> None:
    assert _needs(release_jobs["github-release"]) == {"build", "pypi"}


def test_every_release_job_is_gated(release_jobs: dict[str, Any]) -> None:
    # Only the CI call may start on its own; anything else would skip the tests.
    ungated = {name for name, job in release_jobs.items() if not _needs(job)}
    assert ungated == {"ci"}


def test_strict_docs_build_runs_on_a_release() -> None:
    condition = _load("ci.yml")["jobs"]["docs"]["if"]
    assert "github.ref_type == 'tag'" in condition


# The awk program release.yml uses to cut this version's notes out of
# CHANGELOG.md. The port below must stay in step with it.
_NOTES_AWK = (
    r"""'$0 ~ "^## \\[" ver "\\]" {flag=1; next} /^## \[/ {flag=0} /^\[[^]]*\]: / {flag=0} flag'"""
)


def _release_notes(changelog: str, version: str) -> str:
    """Cut a version's notes out of the CHANGELOG exactly as the awk does."""
    notes: list[str] = []
    taking = False
    for line in changelog.splitlines():
        if re.match(rf"## \[{re.escape(version)}\]", line):
            taking = True
            continue
        if line.startswith("## ["):
            taking = False
        if re.match(r"\[[^]]*\]: ", line):
            taking = False
        if taking:
            notes.append(line)
    return "\n".join(notes)


def test_release_notes_awk_is_the_one_ported_here() -> None:
    assert _NOTES_AWK in (_WORKFLOWS / "release.yml").read_text(encoding="utf-8")


def test_this_version_has_release_notes() -> None:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    notes = _release_notes((_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    assert "### Added" in notes
    # The notes stop before the next version heading and the link definitions.
    assert "## [" not in notes
    assert "]: https://" not in notes
