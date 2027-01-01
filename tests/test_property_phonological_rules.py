"""Property-based tests for the phonological rewrite rules, forward and back.

They run over the bundled rule file, so a rule added there is covered without a
new test. Words are built from the letters of the rule under test: a random word
would rarely hold the clusters it rewrites.
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tulip.features.text.phonological_rules import (
    PhonologicalRule,
    apply_rules,
    load_phonological_rules,
    normalize_to_standard,
)

# The suite runs on four Pythons in CI, some of them slow.
_SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_POLISH = "aąbcćdeęfghijklłmnńoóprsśtuwyzźż"

_RULES = load_phonological_rules()
_DETECTABLE = [rule for rule in _RULES if rule.detectable]
_MERGERS = [rule for rule in _RULES if not rule.detectable]


def _name(rule: PhonologicalRule) -> str:
    return rule.name


def _undo(rule: PhonologicalRule, word: str) -> str:
    """``word`` with every dialectal cluster replaced, stoplist or not."""
    for standard, dialectal in rule.pairs:
        word = word.replace(dialectal, standard)
    return word


def _rewritten(rule: PhonologicalRule, word: str) -> str:
    """The dialect form of ``word``, worked out from the rule's data alone.

    The rule engine is not used, so a rule that never fires cannot agree with itself.
    """
    if word in rule.exclude:
        return word
    kept = [(cluster, cluster) for cluster in rule.keep]
    pairs = sorted([*rule.pairs, *kept], key=lambda pair: len(pair[0]), reverse=True)
    done, position = "", 0
    while position < len(word):
        for standard, dialectal in pairs:
            end = position + len(standard)
            placed = {"anywhere": True, "initial": position == 0, "final": end == len(word)}
            if word.startswith(standard, position) and placed[rule.where]:
                done, position = done + dialectal, end
                break
        else:
            done, position = done + word[position], position + 1
    return done


def words(rule: PhonologicalRule) -> st.SearchStrategy[str]:
    """Words likely to hold the clusters of ``rule``, whole or in part."""
    clusters = {cluster for pair in rule.pairs for cluster in pair} | rule.keep
    pieces = sorted(clusters | set("".join(clusters)) | {"a", "e"})
    listed = sorted(rule.exclude | {_undo(rule, word) for word in rule.exclude})
    return st.one_of(
        st.lists(st.sampled_from(pieces), min_size=1, max_size=6).map("".join),
        st.text(alphabet=_POLISH, min_size=1, max_size=10),
        *([st.sampled_from(listed)] if listed else []),
    )


@pytest.mark.parametrize("rule", _RULES, ids=_name)
@_SETTINGS
@given(data=st.data())
def test_a_rule_rewrites_every_cluster_it_lists(
    rule: PhonologicalRule, data: st.DataObject
) -> None:
    word = data.draw(words(rule))
    dialect = _rewritten(rule, word)
    assert rule.apply_token(word) == dialect
    assert bool(rule.applicable_matches(word)) == (dialect != word)


def test_a_word_on_the_stoplist_is_left_alone() -> None:
    listed = [(rule, word) for rule in _RULES for word in sorted(rule.exclude)]
    assert listed
    for rule, word in listed:
        assert rule.apply_token(word) == word
        assert rule.normalize_token(word) == word
        assert rule.applicable_matches(word) == []
        assert rule.fired_matches(word) == []


@pytest.mark.parametrize("rule", _DETECTABLE, ids=_name)
@_SETTINGS
@given(data=st.data())
def test_a_standard_text_survives_the_round_trip(
    rule: PhonologicalRule, data: st.DataObject
) -> None:
    """Standard to dialect and back gives the text again.

    The one exception is a word whose dialect form is itself a standard word on
    the rule's stoplist. Nothing tells the two apart, so that form is kept.
    """
    standard = words(rule).filter(lambda word: not rule.fired_matches(word))
    text = data.draw(st.lists(standard, min_size=1, max_size=3))
    dialect = apply_rules(" ".join(text), rules=[rule])
    expected = [
        spoken if spoken in rule.exclude else word
        for word, spoken in zip(text, dialect.split(), strict=True)
    ]
    assert normalize_to_standard(dialect, rules=[rule]) == " ".join(expected)


def test_a_dialect_form_that_is_also_a_standard_word_is_kept() -> None:
    # "miej" (have!) turns into "mniej" (less), an ordinary standard word.
    soft_labials = [rule for rule in _RULES if rule.name == "soft_labials"]
    assert apply_rules("miej", rules=soft_labials) == "mniej"
    assert normalize_to_standard("mniej", rules=soft_labials) == "mniej"


@_SETTINGS
@given(data=st.data())
def test_normalising_twice_changes_nothing_more(data: st.DataObject) -> None:
    # Polish letters only: lowercasing the Turkish dotted capital I splits it in two.
    noise = st.text(alphabet=f"{_POLISH}{_POLISH.upper()} .,-'05\n", max_size=12)
    pieces = st.one_of(noise, *(words(rule) for rule in _RULES))
    once = normalize_to_standard(
        data.draw(st.lists(pieces, max_size=6).map(" ".join)), rules=_RULES
    )
    assert normalize_to_standard(once, rules=_RULES) == once


@pytest.mark.parametrize("rule", _MERGERS, ids=_name)
@_SETTINGS
@given(data=st.data())
def test_a_merger_is_never_undone(rule: PhonologicalRule, data: st.DataObject) -> None:
    word = data.draw(words(rule))
    assert rule.normalize_token(word) == word
    assert rule.normalize_token(rule.apply_token(word)) == rule.apply_token(word)
    assert rule.fired_matches(word) == []
