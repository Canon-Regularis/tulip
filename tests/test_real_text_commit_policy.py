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
_NEURAL_CONFIG = _ROOT / "benchmarks" / "configs" / "real_text_neural.yaml"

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
    r"board\s+is\s+(?:\w+\s+and\s+)?not\s+committed|nothing\b[^.]*?\bis\s+committed",
    re.IGNORECASE,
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
        allowed |= {
            f"analyses/{kind}-{name}.json"
            for kind in ("learning-curve", "transfer", "robustness", "fairness", "crossval")
        }
    # The neural experiment's board lives elsewhere; only its spread is an analysis.
    allowed.add(f"analyses/crossval-{load_experiment_config(_NEURAL_CONFIG).name}.json")
    return allowed


_CROSSVAL_STEP = re.compile(r"tulip crossval (?:[^\n\\]|\\\n)*")


def test_the_runbook_cross_validates_every_model_of_the_suite() -> None:
    # The report calls one model the best of the suite, so the step that decides
    # it must run them all, and the neural step must run its config's own model.
    text = (_ROOT / "docs/guide/real-corpus.md").read_text(encoding="utf-8")
    classical, neural = _CROSSVAL_STEP.findall(text)
    models = yaml.safe_load(_SUITE.read_text(encoding="utf-8"))["models"]
    assert re.findall(r"--model (\w+)", classical) == models
    assert "real_text_neural.yaml" in neural and "--model" not in neural


_ANALYZE_STEP = re.compile(r"tulip analyze (?:[^\n\\]|\\\n)*")


def test_every_analysis_in_the_runbook_leaves_out_samples_and_speakers() -> None:
    # One goes into the committed report and one into the committed analyses.
    text = (_ROOT / "docs/guide/real-corpus.md").read_text(encoding="utf-8")
    steps = _ANALYZE_STEP.findall(text)
    assert len(steps) == 2
    assert all("--aggregates-only" in step for step in steps), steps
    bias = re.search(r"--out (\S+)", steps[0])
    assert bias is not None and f"--bias {bias[1]}" in text


#: A dialect-pair contrast in ``analyses/``; the dialects are taxonomy keys.
_CONTRAST = re.compile(r"analyses/contrast-[a-z_]+-[a-z_]+\.json")


#: Fields of a slice row that name its group: a sample or speaker when the row
#: slices by a per-sample dimension.
_GROUP_NAME_FIELDS = ("value", "best_group", "worst_group")


def _per_sample_keys(value: object, trail: str = "") -> list[str]:
    """Paths to any per-sample key inside a parsed JSON value.

    A slice row can also name a sample in a value rather than a key, as in
    ``{"dimension": "speaker_id", "value": "<speaker>"}``, so a row sliced by a
    per-sample dimension must leave its group names empty.
    """
    if isinstance(value, dict):
        found = [f"{trail}/{key}" for key in value if str(key).lower() in _PER_SAMPLE_KEYS]
        if str(value.get("dimension", "")).lower() in _PER_SAMPLE_KEYS:
            found += [
                f"{trail}/{field}" for field in _GROUP_NAME_FIELDS if value.get(field) is not None
            ]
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
        if relative not in allowed and not _CONTRAST.fullmatch(relative):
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


def test_the_analyses_named_in_the_policy_are_allowed(tmp_path: Path) -> None:
    name = _suite_config_names()[0]
    analyses = tmp_path / "analyses"
    analyses.mkdir()
    for kind in ("learning-curve", "transfer", "robustness", "fairness", "crossval"):
        (analyses / f"{kind}-{name}.json").write_text('{"points": []}', encoding="utf-8")
    (analyses / "crossval-real-text-neural.json").write_text('{"models": []}', encoding="utf-8")
    (analyses / "contrast-podhale-silesia.json").write_text('{"features": []}', encoding="utf-8")
    assert _violations(tmp_path) == []


def test_an_unlisted_analysis_or_a_per_sample_field_in_one_is_refused(tmp_path: Path) -> None:
    analyses = tmp_path / "analyses"
    analyses.mkdir()
    (analyses / "notes.json").write_text("{}", encoding="utf-8")
    name = _suite_config_names()[0]
    (analyses / f"fairness-{name}.json").write_text(
        '{"errors": {"hardest_errors": [{"id": "d01", "text": "kaj"}]}}', encoding="utf-8"
    )
    problems = _violations(tmp_path)
    assert any(p.startswith("analyses/notes.json:") for p in problems), problems
    assert any("/id" in p for p in problems), problems


def test_a_speaker_named_in_a_slice_value_is_refused(tmp_path: Path) -> None:
    analyses = tmp_path / "analyses"
    analyses.mkdir()
    name = _suite_config_names()[0]
    payload = {
        "errors": {"slices": [{"dimension": "speaker_id", "value": "inf-02", "n": 1}]},
        "fairness": {
            "dimensions": [
                {"dimension": "speaker_id", "best_group": "inf-01", "worst_group": None},
                {"dimension": "region", "best_group": "south", "worst_group": "north"},
            ]
        },
    }
    (analyses / f"fairness-{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    problems = _violations(tmp_path)
    assert any("slices[0]/value" in p for p in problems), problems
    assert any("dimensions[0]/best_group" in p for p in problems), problems
    assert not any("worst_group" in p or "dimensions[1]" in p for p in problems), problems


#: What a committed real tracked board (neural, multi-modality) may hold.
_TRACKED_BOARD_FILE = re.compile(
    r"README\.md|leaderboard-tracks\.md"
    r"|[a-z_]+/(leaderboard\.md|provenance\.json|significance-[a-z0-9-]+\.(md|json))"
)


def _tracked_board_violations(directory: Path) -> list[str]:
    problems = []
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        relative = path.relative_to(directory).as_posix()
        if not _TRACKED_BOARD_FILE.fullmatch(relative):
            problems.append(f"{relative}: not a track aggregate the policy allows")
        elif path.suffix == ".json":
            keys = _per_sample_keys(json.loads(path.read_text(encoding="utf-8")))
            problems += [f"{relative}: holds per-sample data at {key}" for key in keys]
    return problems


def test_every_other_real_board_holds_only_track_aggregates() -> None:
    results = _ROOT / "benchmarks" / "results"
    for board in sorted(results.glob("real-*")):
        if board.name != "real-text-leaderboard":
            assert _tracked_board_violations(board) == [], board.name


def test_a_tracked_board_refuses_models_and_raw_dumps(tmp_path: Path) -> None:
    track = tmp_path / "text_neural"
    track.mkdir()
    (track / "provenance.json").write_text("{}", encoding="utf-8")
    (track / "leaderboard.json").write_text("{}", encoding="utf-8")
    (track / "significance-real-text-neural.json").write_text(
        '{"records": [{"id": "x"}]}', encoding="utf-8"
    )
    problems = _tracked_board_violations(tmp_path)
    assert any(p.startswith("text_neural/leaderboard.json:") for p in problems), problems
    assert any("/records" in p for p in problems), problems
    assert not any(p.startswith("text_neural/provenance.json") for p in problems), problems
