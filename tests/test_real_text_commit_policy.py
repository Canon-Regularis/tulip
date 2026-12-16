"""The documents describing the real-text board state one commit policy.

The real-text board is produced locally (its corpora are not redistributable),
and only its digests and aggregates are committed, under
``benchmarks/results/real-text-leaderboard/``. Its README holds the policy. These
tests keep every other place that talks about the board from contradicting it,
and keep each config's split lock under its own name so two configs never write
the same file.
"""

from __future__ import annotations

import json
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
    matches = [(match["config"], match["target"]) for match in _LOCK_CHECK.finditer(text)]
    own = {configs[path]: target for path, target in matches if path in configs}
    assert own == {name: _lock_name(name) for name in configs.values()}
    # Any other config checked against a committed lock must build that lock's
    # split exactly, as the neural experiment does for the char one's.
    by_lock = {_lock_name(name): path for path, name in configs.items()}
    for path, target in matches:
        if path in configs:
            continue
        assert target in by_lock, f"{path} is checked against {target}, which is not committed"
        other = load_experiment_config(_ROOT / path)
        source = load_experiment_config(_ROOT / by_lock[target])
        # verify-lock filters by target before splitting, so it must match too.
        assert (other.data, other.split, other.target) == (
            source.data,
            source.split,
            source.target,
        ), (path, target)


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


#: JSON keys under which per-sample content would appear: the sample text and model
#: inputs, and the fields of tulip's own per-sample predictions dump
#: (``records`` of id, speaker_id, y_true, y_pred and proba).
_PER_SAMPLE_KEYS = frozenset(
    {
        "audio_path",
        "id",
        "ids",
        "predictions",
        "proba",
        "raw",
        "raws",
        "records",
        "samples",
        "speaker_id",
        "text",
        "texts",
        "y_pred",
        "y_true",
    }
)


def _allowed_files() -> set[str]:
    """Every file the real-text results directory may hold, named after the suite."""
    allowed = {"README.md", "leaderboard.md", "provenance.json"}
    for name in _suite_config_names():
        allowed |= {_lock_name(name), f"significance-{name}.md", f"significance-{name}.json"}
    return allowed


def _per_sample_keys(value: object, trail: str = "") -> list[str]:
    """Paths to any per-sample key inside a parsed JSON value."""
    if isinstance(value, dict):
        found = [f"{trail}/{key}" for key in value if str(key).lower() in _PER_SAMPLE_KEYS]
        for key, child in value.items():
            found += _per_sample_keys(child, f"{trail}/{key}")
        return found
    if isinstance(value, list):
        return [
            hit
            for index, child in enumerate(value)
            for hit in _per_sample_keys(child, f"{trail}[{index}]")
        ]
    return []


def _violations(directory: Path) -> list[str]:
    """Why ``directory`` holds more than the digests and aggregates the policy allows."""
    problems = []
    allowed = _allowed_files()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        relative = path.relative_to(directory).as_posix()
        if relative not in allowed:
            problems.append(f"{relative}: not a digest or aggregate the policy allows")
        elif path.suffix == ".json":
            keys = _per_sample_keys(json.loads(path.read_text(encoding="utf-8")))
            problems += [f"{relative}: holds per-sample data at {key}" for key in keys]
    return problems


def test_the_committed_results_hold_only_digests_and_aggregates() -> None:
    assert _violations(_ROOT / _RESULTS_DIR) == []


def test_a_per_sample_file_or_field_is_refused(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("policy", encoding="utf-8")
    (tmp_path / "predictions_test.json").write_text("{}", encoding="utf-8")
    name = _suite_config_names()[0]
    (tmp_path / f"significance-{name}.json").write_text(
        '{"comparisons": [{"model": "x", "samples": [{"text": "kaj"}]}]}', encoding="utf-8"
    )
    problems = _violations(tmp_path)
    assert any(p.startswith("predictions_test.json:") for p in problems), problems
    assert any("/samples" in p for p in problems), problems
    assert any("/text" in p for p in problems), problems


def test_a_predictions_dump_under_an_allowed_name_is_refused(tmp_path: Path) -> None:
    # The shape tulip writes for per-sample predictions (predictions_test.json),
    # saved under a name the allow-list accepts, must still be caught by content.
    name = _suite_config_names()[0]
    (tmp_path / f"significance-{name}.json").write_text(
        json.dumps(
            {
                "labels": ["podhale", "kurpie"],
                "records": [
                    {
                        "id": "dgp-001",
                        "speaker_id": "inf-07",
                        "y_true": "podhale",
                        "y_pred": "kurpie",
                        "proba": [0.4, 0.6],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    problems = _violations(tmp_path)
    for key in ("records", "id", "speaker_id", "y_true", "y_pred", "proba"):
        assert any(p.endswith(f"/{key}") for p in problems), (key, problems)
