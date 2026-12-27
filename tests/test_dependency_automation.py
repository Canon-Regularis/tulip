"""Keep dependency automation and the committed boards in step.

Dependabot updates ``uv.lock`` through its uv ecosystem. The committed boards'
``provenance.json`` records the locked versions of the packages that can move a
metric, so a bump to one of them leaves those boards stale until they are
regenerated. ``tulip repro verify`` would catch that, but nothing in CI runs it
against the committed boards: the repro job checks that two fresh runs agree,
because matching the committed bytes depends on the platform. These tests read
the committed files and catch it fast.

They also keep ``dependabot.yml`` honest about what Dependabot cannot handle on
its own: packages ``uv.lock`` holds at more than one version, dev tools that would
otherwise arrive one PR each, and a Docker base image that should be refreshed
without moving to a newer Python.
"""

from __future__ import annotations

import json
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import pytest
import tomllib
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tulip.evaluation._provenance_env import KEY_DEPENDENCIES, environment_provenance

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_RESULTS = _ROOT / "benchmarks" / "results"
_REPRODUCIBILITY_GROUP = "reproducibility"

_REGENERATE = (
    "regenerate the committed boards on this branch: "
    "`tulip leaderboard benchmarks/suite.yaml --out benchmarks/results` and "
    "`tulip leaderboard benchmarks/tracked_suite.yaml --tracks --out benchmarks/results`, "
    "then check them with `tulip repro verify` (see docs/development.md)"
)


def _matches(name: str, pattern: str) -> bool:
    """Dependabot's group pattern match, ignoring case on every platform."""
    return fnmatchcase(name.lower(), pattern.lower())


def _committed_provenance() -> list[Path]:
    return sorted(_RESULTS.rglob("provenance.json"))


def _project() -> dict[str, Any]:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        project: dict[str, Any] = tomllib.load(handle)["project"]
    return project


def _direct_dependencies() -> set[str]:
    """Every package pyproject.toml names, core and extras, without tulip itself."""
    project = _project()
    specs = [*project["dependencies"]]
    for extra in project.get("optional-dependencies", {}).values():
        specs.extend(extra)
    names = {canonicalize_name(Requirement(spec).name) for spec in specs}
    return names - {canonicalize_name(project["name"])}


def _locked_more_than_once() -> set[str]:
    with (_ROOT / "uv.lock").open("rb") as handle:
        lock: dict[str, Any] = tomllib.load(handle)
    counts = Counter(canonicalize_name(package["name"]) for package in lock["package"])
    return {name for name, count in counts.items() if count > 1}


@pytest.fixture(scope="module")
def updates() -> list[dict[str, Any]]:
    config: dict[str, Any] = yaml.safe_load(
        (_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )
    entries: list[dict[str, Any]] = config["updates"]
    return entries


@pytest.fixture(scope="module")
def uv_entry(updates: list[dict[str, Any]]) -> dict[str, Any]:
    entries = [
        entry
        for entry in updates
        if entry["package-ecosystem"] == "uv" and entry["directory"] == "/"
    ]
    assert len(entries) == 1, (
        f"expected one uv ecosystem entry for '/' in dependabot.yml, found {len(entries)}"
    )
    return entries[0]


def test_there_are_committed_boards_to_check() -> None:
    # Guards the parametrised check below from passing over an empty list.
    assert _committed_provenance()


@pytest.mark.parametrize(
    "provenance", _committed_provenance(), ids=lambda path: path.relative_to(_RESULTS).as_posix()
)
def test_committed_provenance_matches_the_lock(provenance: Path) -> None:
    committed = json.loads(provenance.read_text(encoding="utf-8"))["environment"][
        "key_dependencies"
    ]
    locked = environment_provenance([], root=_ROOT)["key_dependencies"]
    moved = {
        name: f"{committed.get(name)} -> {locked.get(name)}"
        for name in sorted(set(committed) | set(locked))
        if committed.get(name) != locked.get(name)
    }
    assert not moved, f"uv.lock moved {moved} since this board was generated; {_REGENERATE}"


def test_the_lock_is_kept_by_the_uv_ecosystem(
    updates: list[dict[str, Any]], uv_entry: dict[str, Any]
) -> None:
    # The pip ecosystem bumps pyproject.toml without touching uv.lock, so its
    # PRs fail CI's `uv lock --check`.
    assert not [entry for entry in updates if entry["package-ecosystem"] == "pip"]
    assert uv_entry["versioning-strategy"] == "lockfile-only"


def test_the_reproducibility_group_is_exactly_the_provenance_pins(
    uv_entry: dict[str, Any],
) -> None:
    groups: dict[str, Any] = uv_entry["groups"]
    patterns = groups[_REPRODUCIBILITY_GROUP]["patterns"]
    assert sorted(patterns) == sorted(KEY_DEPENDENCIES)


def test_no_earlier_group_claims_a_provenance_pin(uv_entry: dict[str, Any]) -> None:
    # Dependabot puts a dependency in the first group that matches it.
    for name, group in uv_entry["groups"].items():
        if name == _REPRODUCIBILITY_GROUP:
            return
        claimed = [
            pin
            for pin in KEY_DEPENDENCIES
            for pattern in group.get("patterns", [])
            if _matches(pin, pattern)
        ]
        assert not claimed, f"group {name!r} comes first and would take {claimed}"
    pytest.fail(f"no {_REPRODUCIBILITY_GROUP!r} group in the uv entry")


def test_packages_locked_twice_are_left_to_hand_bumps(uv_entry: dict[str, Any]) -> None:
    # Dependabot pins `uv lock --upgrade-package name==version` across the whole
    # resolution, which collapses a package uv.lock holds at one version per
    # Python range onto the older one. Version updates only touch direct
    # dependencies, so those are the ones it must ignore.
    ignored = {canonicalize_name(rule["dependency-name"]) for rule in uv_entry.get("ignore", [])}
    split = _locked_more_than_once() & _direct_dependencies()
    assert ignored == split, (
        f"dependabot.yml ignores {sorted(ignored)}, but the direct dependencies uv.lock "
        f"holds at more than one version are {sorted(split)}"
    )


def test_every_dev_tool_is_grouped(uv_entry: dict[str, Any]) -> None:
    patterns = uv_entry["groups"]["dev-tooling"]["patterns"]
    dev = [Requirement(spec).name for spec in _project()["optional-dependencies"]["dev"]]
    loose = [name for name in dev if not any(_matches(name, pattern) for pattern in patterns)]
    assert not loose, f"the dev-tooling group does not cover {loose}"


def test_docker_updates_refresh_the_base_image_but_keep_its_python(
    updates: list[dict[str, Any]],
) -> None:
    (entry,) = (entry for entry in updates if entry["package-ecosystem"] == "docker")
    assert entry["directory"] == "/"
    # Without this, Dependabot would move 3.12-slim to the newest Python's tag.
    assert entry["ignore"] == [
        {
            "dependency-name": "python",
            "update-types": ["version-update:semver-major", "version-update:semver-minor"],
        }
    ]


def test_no_workflow_needs_the_old_lock_sync_token() -> None:
    workflows = (_ROOT / ".github" / "workflows").glob("*.yml")
    users = [
        path.name for path in workflows if "DEPENDABOT_UV_LOCK_TOKEN" in path.read_text("utf-8")
    ]
    assert not users
