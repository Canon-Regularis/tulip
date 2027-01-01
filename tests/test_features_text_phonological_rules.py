"""Tests for the phonological rule engine (apply/normalize + applicable/fired)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from tulip.core.exceptions import ConfigurationError
from tulip.features.text.phonological_rules import (
    PhonologicalRuleExtractor,
    apply_rules,
    load_phonological_rules,
    normalize_to_standard,
)
from tulip.features.text.phonology import load_isoglosses
from tulip.labels.taxonomy import family_for


@pytest.fixture(scope="module")
def rules():
    return load_phonological_rules()


def _rule(rules, name):
    return next(r for r in rules if r.name == name)


class TestBundledRuleSet:
    def test_expected_rules_load(self, rules) -> None:
        names = {r.name for r in rules}
        assert names == {"mazurzenie", "kaszubienie", "soft_labials", "final_ch_to_k"}

    def test_merger_is_not_detectable_and_soft_labials_is(self, rules) -> None:
        assert _rule(rules, "mazurzenie").detectable is False
        assert _rule(rules, "kaszubienie").detectable is False
        assert _rule(rules, "soft_labials").detectable is True

    def test_dialects_are_taxonomy_labels_of_the_listed_families(self, rules) -> None:
        for rule in rules:
            families = {family_for(dialect) for dialect in rule.dialects}
            assert families == set(rule.families), rule.name

    def test_warmia_does_not_have_mazurzenie(self, rules) -> None:
        assert "warmia" not in _rule(rules, "mazurzenie").dialects

    def test_spisz_does_not_harden_a_final_ch(self, rules) -> None:
        assert "spisz" not in _rule(rules, "final_ch_to_k").dialects


class TestForwardApplication:
    def test_mazurzenie_forward(self, rules) -> None:
        maz = _rule(rules, "mazurzenie")
        # jeszcze -> jesce, czego -> cego, dżem -> dzem (dż before ż).
        assert maz.apply_token("jeszcze") == "jesce"
        assert maz.apply_token("czego") == "cego"
        assert maz.apply_token("dżem") == "dzem"

    def test_soft_labials_forward_and_stoplist(self, rules) -> None:
        soft = _rule(rules, "soft_labials")
        assert soft.apply_token("piwo") == "psiwo"
        assert soft.apply_token("kobieta") == "kobzieta"
        # A standard collision on the stoplist is never rewritten.
        assert soft.apply_token("mnie") == "mnie"
        assert soft.apply_token("ziemniak") == "ziemniak"

    def test_final_position_only(self, rules) -> None:
        final = _rule(rules, "final_ch_to_k")
        assert final.apply_token("dach") == "dak"  # final -ch
        assert final.apply_token("chleb") == "chleb"  # initial ch untouched

    @pytest.mark.parametrize(
        ("standard", "dialectal"),
        [
            ("ściana", "scana"),
            ("siedzieć", "sedzec"),
            ("ziemia", "zemia"),
            ("ciało", "cało"),
            ("dzień", "dzeń"),
            ("się", "sę"),
            # Here the i is also the vowel, so dropping it would give "zma".
            ("zima", "zima"),
        ],
    )
    def test_kaszubienie_covers_every_spelling_of_a_soft_sibilant(
        self, rules, standard: str, dialectal: str
    ) -> None:
        kaszubienie = _rule(rules, "kaszubienie")
        assert kaszubienie.apply_token(standard) == dialectal
        assert bool(kaszubienie.applicable_matches(standard)) == (standard != dialectal)

    def test_kaszubienie_does_not_undo_soft_labials(self, rules) -> None:
        dialectal = "psiasek bziały wziosna psies kobzieta"
        assert apply_rules("piasek biały wiosna pies kobieta", rules=rules) == dialectal
        # Text that is already dialectal keeps its soft labials too.
        assert apply_rules(dialectal, rules=rules) == dialectal


class TestReverseNormalisation:
    def test_detectable_rule_reverses(self, rules) -> None:
        # psiwo -> piwo, kobzieta -> kobieta (soft labials are detectable).
        assert normalize_to_standard("psiwo kobzieta", rules=rules) == "piwo kobieta"

    def test_merger_is_left_untouched(self, rules) -> None:
        # mazurzenie is lossy: 'jesce' cannot be restored to 'jeszcze'.
        assert normalize_to_standard("jesce", rules=rules) == "jesce"

    def test_normalisation_collapses_a_dialectal_variant(self, rules) -> None:
        # The dialectal and standard spellings normalise to the same string.
        assert normalize_to_standard("psiwo", rules=rules) == normalize_to_standard(
            "piwo", rules=rules
        )


class TestApplicableVsFired:
    def test_soft_labials_distinguishes_environment_from_change(self, rules) -> None:
        soft = _rule(rules, "soft_labials")
        standard = ["piwo", "biały"]  # environment present, change absent
        dialectal = ["psiwo", "bziały"]  # change fired
        assert soft.applicable_rate(standard) > 0 and soft.fired_rate(standard) == 0
        assert soft.fired_rate(dialectal) > 0 and soft.applicable_rate(dialectal) == 0

    def test_merger_reports_only_applicable(self, rules) -> None:
        maz = _rule(rules, "mazurzenie")
        assert maz.applicable_rate(["jeszcze"]) > 0
        assert maz.fired_rate(["jeszcze"]) == 0.0  # mergers never expose 'fired'
        assert maz.fired_rate(["jesce"]) == 0.0

    def test_a_stoplisted_word_never_fires_after_other_sound_changes(self, rules) -> None:
        # "ziemniak" is no soft labial, and neither is its Kashubian form "zemniak".
        soft = _rule(rules, "soft_labials")
        mergers = [rule for rule in rules if not rule.detectable]
        # These are also the soft-labial forms of "miska" (bowl) and "pik" (spade).
        ambiguous = {"mniska", "psik"}
        assert ambiguous.isdisjoint(soft.exclude)
        for size in range(1, len(mergers) + 1):
            for changes in combinations(mergers, size):
                for word in soft.exclude:
                    form = apply_rules(word, rules=changes)
                    if form in ambiguous:
                        continue
                    assert soft.fired_matches(form) == [], (word, form)
                    assert soft.apply_token(form) == form, (word, form)


class TestExtractor:
    def test_columns_cover_applicable_and_fired(self) -> None:
        extractor = PhonologicalRuleExtractor().fit(["placeholder"])
        names = list(extractor.get_feature_names_out())
        assert "rule:mazurzenie:applicable" in names
        assert "rule:mazurzenie:fired" not in names  # merger: applicable only
        assert "rule:soft_labials:applicable" in names
        assert "rule:soft_labials:fired" in names

    def test_transform_shape_and_signal(self) -> None:
        extractor = PhonologicalRuleExtractor().fit(["placeholder"])
        matrix = extractor.transform(["psiwo psiwo", ""])
        assert matrix.shape == (2, len(extractor.feature_names_))
        fired_col = list(extractor.feature_names_).index("rule:soft_labials:fired")
        assert matrix[0, fired_col] > 0  # soft labials fired
        assert np.all(matrix[1] == 0)  # empty doc -> all zeros

    def test_rejects_non_positive_per_tokens(self) -> None:
        with pytest.raises(ConfigurationError, match="per_tokens"):
            PhonologicalRuleExtractor(per_tokens=0).fit(["x"])


class TestGeneratorConsistency:
    """DRY safeguard: the engine's forward rules must agree with the corpus
    generator's transforms and with the isoglosses.yaml detectors, so the same
    linguistic fact cannot silently diverge across its representations."""

    def test_forward_matches_generator_transforms(self, rules) -> None:
        from tulip.data._synthetic_corpus import MAZURZENIE, SOFT_LABIALS

        maz = _rule(rules, "mazurzenie")
        soft = _rule(rules, "soft_labials")
        # Every lowercase (standard -> dialectal) pair the generator applies must
        # be reproduced by the engine's forward rewrite.
        for standard, dialectal in MAZURZENIE:
            if standard.islower():
                assert maz.apply_token(standard) == dialectal
        for standard, dialectal in SOFT_LABIALS:
            if standard.islower():
                # The bare cluster (e.g. 'pi') rewrites to its reflex ('psi').
                assert soft.apply_token(standard) == dialectal

    def test_mazurzenie_digraphs_match_isoglosses(self, rules) -> None:
        # The engine's mazurzenie source graphemes are exactly the standard
        # sibilant digraphs isoglosses.yaml measures the rate of.
        maz = _rule(rules, "mazurzenie")
        engine_sources = {standard for standard, _ in maz.pairs}
        assert engine_sources == {"cz", "sz", "ż", "dż"}

    def test_soft_labial_stoplist_matches_isoglosses(self, rules) -> None:
        cluster = next(f for f in load_isoglosses() if f.name == "soft_labial_cluster")
        assert cluster.exclude == _rule(rules, "soft_labials").exclude


def test_apply_rules_module_helper() -> None:
    # The module-level forward helper round-trips through the bundled set.
    assert "psiwo" in apply_rules("piwo")


# --------------------------------------------------------- custom-rule loading


_VALID_RULE = """version: 1
rules:
  - name: rz_to_sz
    map: {rz: sz}
    where: anywhere
    detectable: true
    exclude: [rzeka]
"""


def _write_rules(tmp_path, body: str):
    path = tmp_path / "rules.yaml"
    path.write_text(body, encoding="utf-8")
    return load_phonological_rules(path)


class TestCustomRuleLoading:
    def test_a_well_formed_rule_applies_and_reverses(self, tmp_path) -> None:
        rules = _write_rules(tmp_path, _VALID_RULE)
        assert len(rules) == 1
        rule = rules[0]
        assert rule.apply_token("rzeka2") == "szeka2"  # forward rz -> sz
        assert rule.normalize_token("szeka2") == "rzeka2"  # reverse sz -> rz

    def test_exclude_stoplist_blocks_rewrite_and_matches(self, tmp_path) -> None:
        rule = _write_rules(tmp_path, _VALID_RULE)[0]
        # 'rzeka' is on the stoplist: neither rewritten nor counted as applicable.
        assert rule.apply_token("rzeka") == "rzeka"
        assert rule.applicable_matches("rzeka") == []
        assert rule.applicable_rate(["rzeka"]) == 0.0

    def test_a_kept_cluster_is_neither_rewritten_nor_counted(self, tmp_path) -> None:
        body = _VALID_RULE.replace("exclude: [rzeka]", "keep: [trz]")
        rule = _write_rules(tmp_path, body)[0]
        assert rule.apply_token("trzyrzy") == "trzyszy"  # only the free rz changes
        assert rule.applicable_matches("trzyrzy") == ["rz"]

    def test_applicable_and_fired_rate_on_empty_tokens_are_zero(self, tmp_path) -> None:
        rule = _write_rules(tmp_path, _VALID_RULE)[0]
        assert rule.applicable_rate([]) == 0.0
        assert rule.fired_rate([]) == 0.0

    @pytest.mark.parametrize(
        ("body", "match"),
        [
            ("version: 1\nrules:\n  - just_a_string\n", "must be a mapping"),
            (
                "version: 1\nrules:\n  - {name: a, map: {rz: sz}}\n  - {name: a, map: {cz: c}}\n",
                "duplicate rule name",
            ),
            (
                "version: 1\nrules:\n  - {name: r, map: {rz: sz}, where: sideways}\n",
                "unknown where",
            ),
            (
                "version: 1\nrules:\n  - {name: r, map: {rz: sz}, detectable: maybe}\n",
                "must be a boolean",
            ),
            ("version: 1\nrules:\n  - {map: {rz: sz}}\n", "needs a non-empty 'name'"),
            ("version: 1\nrules:\n  - {name: r, map: {}}\n", "non-empty 'map'"),
            ("version: 1\nrules:\n  - {name: r, map: {rz: 5}}\n", "string -> string"),
            ("version: 1\nrules:\n  - {name: r, map: {rz: ''}}\n", "empty 'map' key or value"),
            (
                "version: 1\nrules:\n  - {name: r, map: {rz: sz}, exclude: nope}\n",
                "'exclude' must be a list",
            ),
            (
                "version: 1\nrules:\n  - {name: r, map: {rz: sz}, keep: nope}\n",
                "'keep' must be a list",
            ),
        ],
    )
    def test_malformed_rules_are_rejected(self, tmp_path, body: str, match: str) -> None:
        with pytest.raises(ConfigurationError, match=match):
            _write_rules(tmp_path, body)
