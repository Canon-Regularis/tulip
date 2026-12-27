"""Pin the security hardening that every GitHub Actions workflow keeps.

A tag such as ``actions/checkout@v7`` can be moved to new code at any time, so
every action is pinned to a full commit SHA, with its release named in a comment
for Dependabot and for readers. Checkouts never leave the job token in
``.git/config``, every job has a timeout, the jobs that publish restore no
cache, and write permissions are granted job by job, never to a whole workflow.
CI also audits the workflows with zizmor. These tests read the committed files,
so an edit that quietly undoes any of this fails here first, even before zizmor
runs in CI.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = sorted((_ROOT / ".github" / "workflows").glob("*.yml"))
_USES = re.compile(r"^\s*(?:- )?uses:\s*(?P<ref>\S+)(?P<rest>.*)$")
_PINNED = re.compile(r"^(?P<action>[\w.-]+/[\w./-]+)@(?P<sha>[0-9a-f]{40})$")
_VERSION_COMMENT = re.compile(r"^ # (?P<version>v\d+\.\d+\.\d+)$")
# Workflows whose jobs publish what they build: their setup must not restore a
# cache that any other run on main could have written.
_PUBLISHING = ("release.yml", "docs.yml")


def _load(path: Path) -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def _jobs(path: Path) -> dict[str, Any]:
    jobs: dict[str, Any] = _load(path)["jobs"]
    return jobs


def _steps(path: Path) -> list[dict[str, Any]]:
    return [step for job in _jobs(path).values() for step in job.get("steps", [])]


def _uses_lines(path: Path) -> list[tuple[str, str]]:
    """Every ``uses:`` reference with the rest of its line (comments included)."""
    found = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _USES.match(line)
        if match:
            found.append((match.group("ref"), match.group("rest")))
    return found


def _workflow_id(path: Path) -> str:
    return path.name


def test_the_workflows_are_found() -> None:
    names = {path.name for path in _WORKFLOWS}
    assert {"ci.yml", "release.yml", "docs.yml", "extras.yml", "codeql.yml", "canary.yml"} <= names


@pytest.mark.parametrize("path", _WORKFLOWS, ids=_workflow_id)
def test_every_action_is_pinned_to_a_commit_sha_with_its_release(path: Path) -> None:
    for ref, rest in _uses_lines(path):
        if ref.startswith("$/"):
            # Same-repository syntax: always the commit that is running.
            assert "@" not in ref, ref
            continue
        assert _PINNED.match(ref), f"{path.name}: {ref} is not pinned to a full commit SHA"
        assert _VERSION_COMMENT.match(rest), f"{path.name}: {ref} lacks a '# vX.Y.Z' comment"


def test_same_repository_references_use_the_dollar_form() -> None:
    # A step-level `./path` action loads from the runner's workspace, which an
    # earlier step can rewrite. `$/` always resolves at the running commit, so
    # every same-repository reference uses it, reusable workflow calls included.
    for path in _WORKFLOWS:
        for ref, _ in _uses_lines(path):
            assert not ref.startswith("./"), f"{path.name}: use $/ for {ref}"


def test_an_action_has_one_pin_everywhere() -> None:
    pins: dict[str, set[tuple[str, str]]] = {}
    for path in _WORKFLOWS:
        for ref, rest in _uses_lines(path):
            pinned = _PINNED.match(ref)
            version = _VERSION_COMMENT.match(rest)
            if pinned and version:
                # The codeql-action subpaths (init, analyze) are one repository.
                repo = "/".join(pinned.group("action").split("/")[:2])
                pins.setdefault(repo, set()).add((pinned.group("sha"), version.group("version")))
    assert pins, "no pinned actions found"
    split = {repo: found for repo, found in pins.items() if len(found) > 1}
    assert not split, f"actions pinned to more than one release: {split}"


@pytest.mark.parametrize("path", _WORKFLOWS, ids=_workflow_id)
def test_every_job_has_a_timeout(path: Path) -> None:
    for name, job in _jobs(path).items():
        if "steps" not in job:
            # A reusable workflow call cannot take one; its own jobs carry theirs.
            assert "uses" in job, name
            continue
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int) and 0 < timeout <= 120, f"{path.name}: {name}"


@pytest.mark.parametrize("path", _WORKFLOWS, ids=_workflow_id)
def test_no_checkout_keeps_the_job_token(path: Path) -> None:
    checkouts = [s for s in _steps(path) if str(s.get("uses", "")).startswith("actions/checkout@")]
    for step in checkouts:
        assert (step.get("with") or {}).get("persist-credentials") is False, path.name


@pytest.mark.parametrize("name", _PUBLISHING)
def test_publishing_workflows_restore_no_cache(name: str) -> None:
    path = _ROOT / ".github" / "workflows" / name
    for step in _steps(path):
        uses = str(step.get("uses", ""))
        assert not uses.startswith("actions/cache"), f"{name}: {uses} restores a cache"
        with_ = dict(step.get("with") or {})
        if uses.startswith("astral-sh/setup-uv@"):
            # Its cache is on unless a step turns it off.
            enable_cache = with_.pop("enable-cache", None)
            assert enable_cache is False, f"{name}: {uses} restores a cache"
        # setup-python's `cache` and the like.
        cache_keys = [key for key in with_ if "cache" in str(key)]
        assert not cache_keys, f"{name}: {uses} sets {cache_keys}"


@pytest.mark.parametrize("path", _WORKFLOWS, ids=_workflow_id)
def test_workflow_level_permissions_are_read_only(path: Path) -> None:
    permissions = _load(path).get("permissions")
    assert isinstance(permissions, dict), f"{path.name} must declare its permissions"
    assert set(permissions.values()) <= {"read", "none"}, f"{path.name}: {permissions}"


def test_only_the_pages_job_can_deploy_the_docs() -> None:
    deploy = _jobs(_ROOT / ".github" / "workflows" / "docs.yml")["deploy"]
    assert deploy["permissions"] == {"contents": "read", "pages": "write", "id-token": "write"}


def test_ci_audits_the_workflows_with_a_pinned_zizmor() -> None:
    lint = _jobs(_ROOT / ".github" / "workflows" / "ci.yml")["lint"]
    audit = next(step for step in lint["steps"] if "zizmor" in str(step.get("run", "")))
    match = re.fullmatch(r"uvx zizmor@(\d+\.\d+\.\d+) --format=github \.github/", audit["run"])
    assert match, audit["run"]
    guide = (_ROOT / "docs" / "development.md").read_text(encoding="utf-8")
    assert f"uvx zizmor@{match.group(1)} .github/" in guide
    justfile = (_ROOT / "justfile").read_text(encoding="utf-8")
    assert f"uv tool run zizmor@{match.group(1)} .github/\n" in justfile
    assert audit["env"] == {"GH_TOKEN": "${{ github.token }}"}


def test_dependabot_waits_a_week_before_proposing_a_release() -> None:
    config = _load(_ROOT / ".github" / "dependabot.yml")
    for update in config["updates"]:
        assert update["cooldown"]["default-days"] >= 7, update["package-ecosystem"]


def test_dependabot_keeps_the_action_pins_current() -> None:
    config = _load(_ROOT / ".github" / "dependabot.yml")
    ecosystems = {update["package-ecosystem"] for update in config["updates"]}
    assert "github-actions" in ecosystems
