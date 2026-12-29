"""The technical report template only quotes files the commit policy allows.

The report cannot be rendered until the real boards exist, so these checks run on
the template itself: it holds no hand-typed number, every marker is well formed and
names a declared source, and every file a marker reads is one the commit policy
lets the repository hold. A marker aimed at a per-sample file, or at a board track
that does not exist, fails here long before the real run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from test_real_text_commit_policy import _CONTRAST, _allowed_files
from tulip.config import load_experiment_config
from tulip.evaluation.report_refs import (
    _MARKER,
    _split_front_matter,
    find_bare_numbers,
    render_report,
)
from tulip.evaluation.tracks import load_tracked_suite

_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATE = _ROOT / "reports" / "technical-report.md"

#: Each tracked board alias, and the suite whose committed board it names.
_TRACKED = {
    "neural_board": "benchmarks/real_text_neural_suite.yaml",
    "tracked_board": "benchmarks/real_tracked_suite.yaml",
}


def _template() -> tuple[dict[str, str], str]:
    return _split_front_matter(_TEMPLATE.read_text(encoding="utf-8"))


def _references() -> list[tuple[str, str, str]]:
    """``(kind, alias, relative file)`` for every ``num`` and ``include`` marker."""
    refs = []
    for match in _MARKER.finditer(_template()[1]):
        kind, argument = match.group(1), match.group(2).strip()
        if kind == "lit":
            continue
        reference = argument.partition("::")[0] if kind == "num" else argument.split()[0]
        alias, _, relative = reference.strip().partition("/")
        refs.append((kind, alias, relative))
    return refs


def _track_files(suite_path: str) -> set[str]:
    """``<track>/<file>`` for every file a committed tracked board may hold."""
    allowed = set()
    for track in load_tracked_suite(_ROOT / suite_path).tracks:
        allowed |= {f"{track.name}/leaderboard.md", f"{track.name}/provenance.json"}
        for config_path in track.configs:
            name = load_experiment_config(_ROOT / config_path).name
            allowed |= {f"{track.name}/significance-{name}.{ext}" for ext in ("md", "json")}
    return allowed


def test_the_template_holds_no_hand_typed_number() -> None:
    assert find_bare_numbers(_template()[1]) == []


def test_every_marker_is_well_formed() -> None:
    for match in _MARKER.finditer(_template()[1]):
        kind, argument = match.group(1), match.group(2).strip()
        if kind == "num":
            assert re.fullmatch(r"\S+/\S+\s*::\s*\S.*\|\s*(f\d|pct\d|int|raw)", argument), argument
        elif kind == "include":
            assert re.fullmatch(r"\S+/\S+\.md\s+level=\d", argument), argument


def test_the_sources_are_the_committed_real_boards() -> None:
    sources, _ = _template()
    assert sources == {
        "text_board": "benchmarks/results/real-text-leaderboard",
        "analyses": "benchmarks/results/real-text-leaderboard/analyses",
        "neural_board": "benchmarks/results/real-text-neural",
        "tracked_board": "benchmarks/results/real-tracked-leaderboard",
        "configs": "benchmarks/configs",
    }


@pytest.mark.parametrize("ref", _references(), ids=lambda ref: f"{ref[1]}/{ref[2]}")
def test_every_marker_reads_a_file_the_policy_allows(ref: tuple[str, str, str]) -> None:
    _, alias, relative = ref
    sources, _ = _template()
    assert alias in sources, f"{alias!r} is not declared"
    if alias == "text_board":
        assert relative in _allowed_files(), relative
    elif alias == "analyses":
        path = f"analyses/{relative}"
        assert path in _allowed_files() or _CONTRAST.fullmatch(path), relative
    elif alias in _TRACKED:
        assert relative in _track_files(_TRACKED[alias]), relative
    else:
        assert (_ROOT / sources[alias] / relative).is_file(), relative


def test_the_report_cites_every_section_it_promises() -> None:
    _, body = _template()
    headings = {line[3:].strip() for line in body.splitlines() if line.startswith("## ")}
    assert {
        "Corpora",
        "Protocol",
        "Classical and neural models",
        "Character and lexical features",
        "Learning curves and transfer",
        "Text, audio, and transcribed speech",
        "Contrast, robustness, and fairness",
        "Limitations",
        "Ethics and intended use",
        "Data and code availability",
    } <= headings


def _section(heading: str) -> str:
    """One second-level section of the template, with its line breaks folded."""
    body = _template()[1]
    _, _, rest = body.partition(f"\n## {heading}\n")
    assert rest, f"the report has no {heading!r} section"
    return " ".join(rest.split("\n## ")[0].split())


@pytest.mark.parametrize(
    ("heading", "statement"),
    [
        ("Ethics and intended use", "holds no record of what the speakers agreed to"),
        ("Ethics and intended use", "That does not make anyone anonymous"),
        ("Ethics and intended use", "The models are for research on Polish dialects"),
        ("Ethics and intended use", "must not be used to identify, track, or profile people"),
        ("Ethics and intended use", "or to guess where someone is from"),
        ("Ethics and intended use", "make or support a decision about a person"),
        ("Ethics and intended use", "never a judgement of how well someone speaks"),
        ("Data and code availability", "needs written permission from the publishers"),
        ("Data and code availability", "No model trained on these corpora is released"),
        ("Data and code availability", "`tulip repro verify-lock`"),
        ("Data and code availability", "The corpora alone are not enough"),
    ],
)
def test_the_ethics_and_availability_sections_keep_their_key_statements(
    heading: str, statement: str
) -> None:
    assert statement in _section(heading)


def test_the_availability_section_quotes_the_recorded_version() -> None:
    # Every board records its version under the same key, so the committed synthetic
    # one shows that the marker resolves before the real board exists.
    board = _ROOT / "benchmarks" / "results" / "synthetic-leaderboard"
    version = json.loads((board / "provenance.json").read_text(encoding="utf-8"))["tulip_version"]
    front = "---\nsources:\n  text_board: benchmarks/results/real-text-leaderboard\n---\n"
    rendered = render_report(
        front + _section("Data and code availability"),
        root=_ROOT,
        overrides={"text_board": board},
    )
    assert f"was produced with version {version}, and" in rendered.markdown


def test_the_front_matter_is_plain_yaml() -> None:
    raw = _TEMPLATE.read_text(encoding="utf-8").split("---\n")[1]
    assert set(yaml.safe_load(raw)) == {"sources"}
