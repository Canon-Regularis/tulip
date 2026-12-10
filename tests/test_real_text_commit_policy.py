"""The documents describing the real-text board state one commit policy.

The real-text board is produced locally (its corpora are not redistributable),
and only its digests and aggregates are committed, under
``benchmarks/results/real-text-leaderboard/``. Its README holds the policy. These
tests keep every other place that talks about the board from contradicting it,
and keep each config's split lock under its own name so two configs never write
the same file.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tulip.config import load_experiment_config

_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIR = "benchmarks/results/real-text-leaderboard"
_POLICY = _ROOT / _RESULTS_DIR / "README.md"
_SUITE = _ROOT / "benchmarks" / "real_text_suite.yaml"

#: Every place that describes what the real-text board commits.
_DOCUMENTS = (
    "benchmarks/results/real-text-leaderboard/README.md",
    "benchmarks/README.md",
    "benchmarks/real_text_suite.yaml",
    "benchmarks/configs/real_text_char.yaml",
    "benchmarks/configs/real_text_lexical.yaml",
    "docs/datasets.md",
    "docs/guide/real-corpus.md",
)

#: Wording that says the board commits nothing, which the policy rules out.
_NOTHING_COMMITTED = re.compile(
    r"board\s+is\s+not\s+committed|nothing\b[^.]*?\bis\s+committed", re.IGNORECASE
)

_COMMENT_MARKER = re.compile(r"^[ \t]*#+", re.MULTILINE)

#: A copy of a config's build lock into the committed directory.
_LOCK_COPY = re.compile(
    r"artifacts/benchmarks/(?P<config>[\w-]+)/splits/split_lock\.json\s*\\?\s*"
    rf"{re.escape(_RESULTS_DIR)}/(?P<target>split_lock[\w.-]*\.json)"
)

#: A verify-lock check of a config against a committed lock.
_LOCK_CHECK = re.compile(
    r"tulip repro verify-lock\s+(?P<config>benchmarks/configs/[\w-]+\.yaml)\s*\\?\s*"
    rf"{re.escape(_RESULTS_DIR)}/(?P<target>split_lock[\w.-]*\.json)"
)

#: The documents that spell out the copy and verify-lock steps.
_RUNBOOKS = (
    "benchmarks/results/real-text-leaderboard/README.md",
    "docs/guide/real-corpus.md",
)


def _suite_configs() -> dict[str, str]:
    """Each suite config's path, mapped to its experiment name."""
    suite = yaml.safe_load(_SUITE.read_text(encoding="utf-8"))
    return {path: load_experiment_config(_ROOT / path).name for path in suite["configs"]}


def _suite_config_names() -> list[str]:
    return list(_suite_configs().values())


def _lock_name(config_name: str) -> str:
    return f"split_lock-{config_name}.json"


def test_each_config_commits_its_own_lock_name() -> None:
    names = _suite_config_names()
    assert len(names) > 1  # the case where a shared name would collide
    locks = [_lock_name(name) for name in names]
    assert len(set(locks)) == len(locks)
    policy = _POLICY.read_text(encoding="utf-8")
    for lock in locks:
        assert lock in policy, f"{_POLICY.name} does not name {lock}"


@pytest.mark.parametrize("relative", _RUNBOOKS)
def test_the_copy_steps_rename_each_lock_after_its_config(relative: str) -> None:
    text = (_ROOT / relative).read_text(encoding="utf-8")
    copies = {match["config"]: match["target"] for match in _LOCK_COPY.finditer(text)}
    assert copies == {name: _lock_name(name) for name in _suite_config_names()}


@pytest.mark.parametrize("relative", _RUNBOOKS)
def test_each_config_is_verified_against_its_own_committed_lock(relative: str) -> None:
    text = (_ROOT / relative).read_text(encoding="utf-8")
    configs = _suite_configs()
    checks = {
        configs.get(match["config"], match["config"]): match["target"]
        for match in _LOCK_CHECK.finditer(text)
    }
    assert checks == {name: _lock_name(name) for name in configs.values()}


@pytest.mark.parametrize("relative", _DOCUMENTS)
def test_no_document_says_the_board_commits_nothing(relative: str) -> None:
    text = (_ROOT / relative).read_text(encoding="utf-8")
    # Join wrapped lines, dropping YAML comment markers, so a phrase split over
    # two comment lines still reads as one sentence.
    flat = " ".join(_COMMENT_MARKER.sub("", text).split())
    match = _NOTHING_COMMITTED.search(flat)
    assert match is None, f"{relative} contradicts the commit policy: {match[0]!r}"


@pytest.mark.parametrize("relative", _DOCUMENTS[1:])
def test_every_document_points_at_the_committed_directory(relative: str) -> None:
    text = (_ROOT / relative).read_text(encoding="utf-8")
    # The directory path, not the bare board name: the suite file names the board
    # and the runbook's local output paths contain it too.
    assert "results/real-text-leaderboard" in text, f"{relative} does not point at {_RESULTS_DIR}"
