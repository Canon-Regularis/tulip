"""Property-based tests for the report renderer and its hand-typed number check.

A number the check misses reaches a published report without a committed source
behind it, so these generate the spellings and surroundings a person could type,
not only the ones the example tests list.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from tulip.evaluation.report_refs import (
    ReportReferenceError,
    find_bare_numbers,
    render_report,
)

if TYPE_CHECKING:
    from pathlib import Path

_FRONT = "---\nsources:\n  board: benchmarks/results/board\n---\n"

# The suite runs on four Pythons in CI, some of them slow.
_SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_DIGITS = st.integers(min_value=0, max_value=99_999).map(str)


@st.composite
def typed_numbers(draw: st.DrawFn) -> str:
    """A number as a person might type it: signed, grouped, scientific, or with a unit."""
    mantissa = draw(
        st.one_of(
            _DIGITS,
            st.builds("{}.{}".format, _DIGITS, _DIGITS),
            _DIGITS.map(".{}".format),
            st.integers(min_value=1_000, max_value=10**10).map("{:,}".format),
            st.builds("{:,}.{}".format, st.integers(min_value=1_000, max_value=10**10), _DIGITS),
        )
    )
    sign = draw(st.sampled_from(["", "-", "+", "\u2212"]))
    exponent = draw(
        st.one_of(
            st.just(""),
            st.builds(
                "{}{}{}".format,
                st.sampled_from("eE"),
                st.sampled_from(["", "-", "+", "\u2212"]),
                st.integers(min_value=0, max_value=99),
            ),
        )
    )
    unit = draw(st.sampled_from(["", "%", "pp", "ms", "k", "K", "m", "M", "b", "B", "x"]))
    return f"{sign}{mantissa}{exponent}{unit}"


#: What can stand on either side of a number that a reader still sees as a number.
_VISIBLE = (
    ("F1 was ", " overall."),
    ("F1 was ", "."),
    ("", ""),
    ("(", ")"),
    ("[", "]"),
    ('"', '"'),
    ("F1=", ", then"),
    ("| svm | ", " |"),
    ("> about ", "!"),
    ("# Up ", ""),
    ("*", "*"),
    ("**", "**"),
    ("_", "_"),
    ("__", "__"),
    ("_scored ", " overall_"),
    ("**_", "_**"),
    ("F1-_", "_"),
    ("{{ lit P }}/_", "_"),
    ("`", "`"),
    ("{{ lit about }} ", " {{ lit in all }}"),
)

#: Surroundings that make a number code, a link, a comment, or a declared fact.
_EXEMPT = (
    ("```\n", "\n```"),
    ("   ~~~text\n   ", "\n   ~~~"),
    ("Run `tulip leaderboard --jobs ", "` first."),
    ("See [the board](results/", "/board.md)."),
    ("See <https://example.org/", ">."),
    ("See https://example.org/", " now."),
    ("<!-- was ", " before -->"),
    ("Recorded in {{ lit ", " }}."),
)


@_SETTINGS
@given(number=typed_numbers())
def test_a_typed_number_is_reported_as_it_was_typed(number: str) -> None:
    for before, after in _VISIBLE:
        prose = f"{before}{number}{after}"
        assert find_bare_numbers(prose) == [(number, prose)]


@_SETTINGS
@given(number=typed_numbers())
def test_a_number_in_code_a_link_or_a_marker_is_allowed(number: str) -> None:
    for before, after in _EXEMPT:
        assert find_bare_numbers(f"{before}{number}{after}") == []


#: Words to put between numbers. Those that hold digits are names, code, or markers.
_WORDS = st.lists(
    st.sampled_from(
        [
            "the",
            "model,",
            "(high)",
            "_so_",
            "-",
            "|",
            "F1",
            "wav2vec2",
            "v0.1",
            "f1_macro_5",
            "`--jobs 4`",
            "{{ lit 2006 }}",
            "[board](v2/board.md)",
        ]
    ),
    min_size=1,
    max_size=4,
).map(" ".join)


@_SETTINGS
@given(parts=st.lists(st.tuples(_WORDS, typed_numbers()), min_size=1, max_size=4), end=_WORDS)
def test_only_the_typed_numbers_in_a_sentence_are_reported(
    parts: list[tuple[str, str]], end: str
) -> None:
    sentence = " ".join(["Scores", *(f"{words} {number}" for words, number in parts), end])
    assert find_bare_numbers(sentence) == [(number, sentence) for _, number in parts]


# ----------------------------------------------------------------- rendering


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("report")
    board = root / "benchmarks" / "results" / "board"
    board.mkdir(parents=True)
    (board / "scores.json").write_text(json.dumps({"f1": 0.831328}), encoding="utf-8")
    return root


def _render(root: Path, body: str) -> str:
    """The rendered body, without the provenance comment above it."""
    markdown = render_report(_FRONT + body, root=root).markdown
    return markdown.split("-->\n\n", maxsplit=1)[1]


def _same(text: str) -> tuple[str, str]:
    return text, text


#: Pieces of one line, each with what it must render to.
_INLINE = st.one_of(
    st.sampled_from(["The", "model", "**scored**", "(high)", "{", "}"]).map(_same),
    st.sampled_from(["`{{`", "`}}`", "`{{ num ALIAS/FILE :: PATH }}`", "`{{ lit 5 }}`"]).map(_same),
    st.text(alphabet="ab\u0142 05.%-", max_size=8).map(
        lambda text: (f"{{{{ lit {text} }}}}", text.strip())
    ),
    st.just(("{{ num board/scores.json :: f1 | f3 }}", "0.831")),
)

_LINES = st.one_of(
    st.lists(_INLINE, min_size=1, max_size=5).map(
        lambda pieces: (
            " ".join(source for source, _ in pieces),
            " ".join(rendered for _, rendered in pieces),
        )
    ),
    st.sampled_from(["```\n{{ num ALIAS/FILE :: PATH }}\n```", "~~~\n}} 5 {{\n~~~"]).map(_same),
)


@_SETTINGS
@given(lines=st.lists(_LINES, min_size=1, max_size=5))
def test_markers_render_and_code_is_kept_every_time(
    root: Path, lines: list[tuple[str, str]]
) -> None:
    body = "".join(f"{source}\n" for source, _ in lines)
    expected = "".join(f"{rendered}\n" for _, rendered in lines)
    first = _render(root, body)
    assert first == expected.lstrip("\n")
    assert _render(root, body) == first


#: Mostly renderable: whole markers and single braces, which may touch.
_NEAT = ["{", "}", "{{ lit a }}", "{{lit}}", "a", " ", "\n"]
_BROKEN = ["{{", "}}", "{{ lit ", " }}"]


@_SETTINGS
@given(
    body=st.one_of(
        st.lists(st.sampled_from(_NEAT), max_size=6),
        st.lists(st.sampled_from(_NEAT + _BROKEN), max_size=10),
    ).map("".join)
)
@example(body="{{{ lit a }}")
@example(body="{{ lit a }}}")
def test_double_braces_are_resolved_or_refused(root: Path, body: str) -> None:
    """No code here, so a brace pair in the output could only be a leftover.

    Three braces in a row are never read as a marker with one to spare.
    """
    try:
        rendered = _render(root, body)
    except ReportReferenceError as exc:
        assert "malformed marker" in str(exc)
        assert "{{" in body or "}}" in body
        return
    assert "{{" not in rendered
    assert "}}" not in rendered
    assert "{{{" not in body
    assert "}}}" not in body
