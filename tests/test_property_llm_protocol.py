"""Property-based tests for reading a label out of a model reply.

A model can answer with anything. Whatever it sends, the parser must name one of
the known labels or say that it cannot, and never raise.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tulip.models._llm_protocol import parse_label

if TYPE_CHECKING:
    from collections.abc import Callable

# The suite runs on four Pythons in CI, some of them slow.
_SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])

#: One- and two-word ids, and one ("silesia") that sits inside another.
_CLASSES = ("podhale", "kurpie", "silesia", "cieszyn_silesia", "mazovia_proper")

_CASES: tuple[Callable[[str], str], ...] = (str.lower, str.upper, str.title)

_JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=8) | st.sampled_from(_CLASSES),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(st.sampled_from(["label", "reason"]), inner, max_size=2)
    ),
    max_leaves=4,
)

#: Arbitrary text, JSON of any shape, brackets nested past what the decoder takes, and
#: text dense in the words and symbols the parser looks for.
_REPLIES = st.one_of(
    st.text(max_size=40),
    _JSON_VALUES.map(json.dumps),
    _JSON_VALUES.map(lambda value: json.dumps({"label": value})),
    st.sampled_from([10, 100_000]).map(lambda depth: "[" * depth),
    st.lists(
        st.sampled_from(
            [*_CLASSES, "cieszyn", "proper", "Podhale", "or", " ", "_", ".", '"', "}", "["]
        ),
        max_size=8,
    ).map("".join),
)


@st.composite
def spelled_labels(draw: st.DrawFn) -> tuple[str, str]:
    """A label, and a spelling of it: any case, with underscores or spaces."""
    label = draw(st.sampled_from(_CLASSES))
    spelled = draw(st.sampled_from(_CASES))(label)
    return label, spelled.replace("_", draw(st.sampled_from(["_", " "])))


@_SETTINGS
@given(reply=_REPLIES, classes=st.permutations(_CLASSES))
def test_a_reply_gives_a_known_label_or_none(reply: str, classes: list[str]) -> None:
    label = parse_label(reply, classes)
    assert label is None or label in _CLASSES
    assert label == parse_label(reply, _CLASSES)  # the order of the labels is no hint


@_SETTINGS
@given(
    spelled=spelled_labels(),
    before=st.sampled_from(["", "\n", "**", "I think it is ", "Label: "]),
    after=st.sampled_from(["", "\n", "**", ".", ", probably."]),
    classes=st.permutations(_CLASSES),
)
def test_a_label_is_found_however_it_is_spelled(
    spelled: tuple[str, str], before: str, after: str, classes: list[str]
) -> None:
    label, spelling = spelled
    assert parse_label(f"{before}{spelling}{after}", classes) == label
    assert parse_label(json.dumps({"label": spelling}), classes) == label


@_SETTINGS
@given(label=st.sampled_from(_CLASSES), other=st.sampled_from(_CLASSES))
def test_the_json_label_wins_over_one_named_beside_it(label: str, other: str) -> None:
    reply = json.dumps({"label": label.upper(), "reason": f"It is close to {other}."})
    assert parse_label(reply, _CLASSES) == label


@_SETTINGS
@given(
    pair=st.sampled_from(
        [
            (first, second)
            for first in _CLASSES
            for second in _CLASSES
            if first != second and first.count("_") == second.count("_")
        ]
    ),
    joiner=st.sampled_from([" or ", ", ", "/", " and maybe "]),
)
def test_a_hedge_between_equal_labels_is_unresolved(pair: tuple[str, str], joiner: str) -> None:
    assert parse_label(joiner.join(pair), _CLASSES) is None
