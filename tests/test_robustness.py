"""Tests for robustness under linguistic perturbation."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

from conftest import (
    make_manifest_experiment_config,
    make_noisy_samples,
    make_samples,
    write_manifest_corpus,
)
from tulip._intervals import BootstrapSpec, MetricCI
from tulip.config.schemas import ComponentConfig
from tulip.data.augment import augment_samples
from tulip.features.text._tokenize import map_word_tokens, word_tokens
from tulip.features.text.dialect_intensity import DialectIntensityExtractor
from tulip.features.text.phonological_rules import (
    apply_rules,
    load_phonological_rules,
    normalize_to_standard,
)
from tulip.robustness import (
    PERTURBATIONS,
    AugmentSpec,
    PerturbationConfig,
    RobustnessCell,
    RobustnessCurve,
    RobustnessReport,
    perturb_samples,
    run_robustness,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tulip.config.schemas import ExperimentConfig

# Tokens carrying soft-labial environments (pi, wi, mi, bi), so the forward dial
# produces detectable dialectal reflexes and the intensity extractor sees them.
_SOFT_LABIAL_TEXT = " ".join(["piwo wiosna miasto bialy pies"] * 20)
_ALL_NAMES = ("asr_noise", "dialect_intensity_dial", "standardize", "typo_noise")
_REWRITERS = ("dialect_intensity_dial", "standardize")

# Case, punctuation, digits and spacing that a rewrite must leave alone, around
# standard and dialectal words the rules cover and words they do not.
_SURFACE_TEXT = ' "Pisać", MÓWIĆ!  Dom-w Dżungli; na nogach (2 psy)…\n\tPSIWO, Kobzieta? r2d2 OK. '

# Digits never occur inside a word token, so this rule never applies.
_NO_MATCH_RULES = """\
version: 1
rules:
  - name: never
    detectable: true
    where: anywhere
    map: {"1": "2"}
"""


def _overall_intensity(text: str) -> float:
    extractor = DialectIntensityExtractor().fit([""])
    return float(extractor.transform([text])[0][0])


def _total_fired_rate(text: str) -> float:
    rules = load_phonological_rules()
    tokens = word_tokens(text, lowercase=True)
    return sum(rule.fired_rate(tokens) for rule in rules)


# ------------------------------------------------------------------ registry


def test_all_builtins_registered_and_creatable() -> None:
    assert set(PERTURBATIONS.names()) == set(_ALL_NAMES)
    for name in _ALL_NAMES:
        perturbation = PERTURBATIONS.create(name)
        assert hasattr(perturbation, "perturb")


# --------------------------------------------------------------- perturbations


@pytest.mark.parametrize("name", _ALL_NAMES)
def test_level_zero_is_identity(name: str) -> None:
    perturbation = PERTURBATIONS.create(name)
    text = "Zażółć gęślą jaźń, piwo i wiosna."
    assert perturbation.perturb(text, level=0.0, rng=np.random.default_rng(0)) == text


def test_dial_level_one_equals_apply_rules() -> None:
    dial = PERTURBATIONS.create("dialect_intensity_dial")
    text = "piwo wiosna miasto bialy pies"
    result = dial.perturb(text, level=1.0, rng=np.random.default_rng(0))
    assert result == apply_rules(text)
    # On a text with case and punctuation the words are the same ones.
    result = dial.perturb(_SURFACE_TEXT, level=1.0, rng=np.random.default_rng(0))
    assert word_tokens(result, lowercase=True) == apply_rules(_SURFACE_TEXT).split()


def test_standardize_level_one_equals_normalize_to_standard() -> None:
    standardize = PERTURBATIONS.create("standardize")
    result = standardize.perturb(_SURFACE_TEXT, level=1.0, rng=np.random.default_rng(0))
    assert word_tokens(result, lowercase=True) == normalize_to_standard(_SURFACE_TEXT).split()


@pytest.mark.parametrize("name", _REWRITERS)
@pytest.mark.parametrize("level", [0.25, 1.0])
def test_a_rewrite_changes_only_what_the_rules_change(name: str, level: float) -> None:
    # The gap between level 0 and any other level must come from the rules alone,
    # so everything they do not cover comes back as it was.
    text = _SURFACE_TEXT * 20
    perturbed = PERTURBATIONS.create(name).perturb(text, level=level, rng=np.random.default_rng(0))
    assert re.split(r"[^\W\d_]+", perturbed) == re.split(r"[^\W\d_]+", text)

    canonical = apply_rules if name == "dialect_intensity_dial" else normalize_to_standard
    changed = 0
    for before, after in zip(word_tokens(text), word_tokens(perturbed), strict=True):
        if after != before:
            changed += 1
            assert after.lower() == canonical(before) != before.lower()
    assert changed, "the rules changed nothing, so this tested nothing"


@pytest.mark.parametrize("name", _REWRITERS)
def test_a_text_no_rule_covers_is_unchanged_at_every_level(name: str) -> None:
    text = 'Dom, KOT!  "Rok" (2 osoby)…\n'
    for level in (0.25, 0.5, 1.0):
        perturbed = PERTURBATIONS.create(name).perturb(
            text, level=level, rng=np.random.default_rng(0)
        )
        assert perturbed == text


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("dialect_intensity_dial", "piwo Piwo PIWO", "psiwo Psiwo PSIWO"),
        ("dialect_intensity_dial", "Żaba Ż Dżem DŻEM", "Zaba Z Dzem DZEM"),
        ("dialect_intensity_dial", "Czego CZEGO", "Cego CEGO"),
        ("dialect_intensity_dial", "McWiatr iPIsk", "McWziatr iPsIsk"),
        ("standardize", "psiwo Psiwo PSIWO McWziatr", "piwo Piwo PIWO McWiatr"),
        # The capital I with a dot lowercases to two characters.
        ("dialect_intensity_dial", "İstanbul İpiwo", "İstanbul i\u0307psiwo"),
    ],
)
def test_a_rewritten_token_keeps_its_case(name: str, text: str, expected: str) -> None:
    perturbed = PERTURBATIONS.create(name).perturb(text, level=1.0, rng=np.random.default_rng(0))
    assert perturbed == expected


@pytest.mark.parametrize(
    ("mapping", "text", "expected"),
    [
        ("ha: a", "Hala hala HALA", "Ala ala ALA"),
        ("o: ło", "Okno okno OKNO O", "Łokno łokno ŁOKNO Ło"),
    ],
    ids=["dropped", "added"],
)
def test_a_rule_that_moves_the_first_letter_keeps_one_capital(
    mapping: str, text: str, expected: str, tmp_path: Path
) -> None:
    rules = tmp_path / "rules.yaml"
    rules.write_text(
        f"version: 1\nrules:\n  - {{name: first, where: initial, map: {{{mapping}}}}}\n",
        encoding="utf-8",
    )
    dial = PERTURBATIONS.create("dialect_intensity_dial", rules_path=rules)
    assert dial.perturb(text, level=1.0, rng=np.random.default_rng(0)) == expected


def test_map_word_tokens_replaces_the_tokens_word_tokens_returns() -> None:
    seen: list[str] = []

    def bracket(token: str) -> str:
        seen.append(token)
        return f"<{token}>"

    assert map_word_tokens(" Zażółć, r2d2_x!\n", bracket) == " <Zażółć>, <r>2<d>2_<x>!\n"
    assert seen == word_tokens(" Zażółć, r2d2_x!\n")


@pytest.mark.parametrize("name", _ALL_NAMES)
def test_perturbation_is_deterministic(name: str) -> None:
    perturbation = PERTURBATIONS.create(name)
    text = "Zażółć gęślą jaźń, piwo w mieście."
    first = perturbation.perturb(text, level=0.5, rng=np.random.default_rng(7))
    second = perturbation.perturb(text, level=0.5, rng=np.random.default_rng(7))
    assert first == second


def test_dial_raises_measured_intensity_monotonically() -> None:
    # Same seed per level nests the rewritten token sets, so intensity can only
    # rise as the level rises. This is the linguistic-validity guard.
    dial = PERTURBATIONS.create("dialect_intensity_dial")
    intensities = [
        _overall_intensity(
            dial.perturb(_SOFT_LABIAL_TEXT, level=level, rng=np.random.default_rng(0))
        )
        for level in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert intensities == sorted(intensities)
    assert intensities[-1] > intensities[0]


def test_standardize_lowers_intensity() -> None:
    dialectal = apply_rules(_SOFT_LABIAL_TEXT)
    standardize = PERTURBATIONS.create("standardize")
    before = _overall_intensity(dialectal)
    after = _overall_intensity(
        standardize.perturb(dialectal, level=1.0, rng=np.random.default_rng(0))
    )
    assert after < before


def test_round_trip_does_not_raise_fired_rate() -> None:
    forward = apply_rules(_SOFT_LABIAL_TEXT)
    back = normalize_to_standard(forward)
    assert _total_fired_rate(back) <= _total_fired_rate(forward)


# ----------------------------------------------------------- perturb_samples


def test_perturb_samples_is_deterministic() -> None:
    samples = make_samples(repeats=2)
    dial = PERTURBATIONS.create("dialect_intensity_dial")
    first = perturb_samples(samples, dial, 0.5, seed=(0, 1))
    second = perturb_samples(samples, dial, 0.5, seed=(0, 1))
    assert [s.text for s in first] == [s.text for s in second]
    assert [s.id for s in first] == [s.id for s in second]


def test_perturb_samples_keeps_ids_and_labels() -> None:
    samples = make_samples(repeats=2)
    perturbed = perturb_samples(samples, PERTURBATIONS.create("asr_noise"), 1.0, seed=0)
    assert [s.id for s in perturbed] == [s.id for s in samples]
    assert [s.labels for s in perturbed] == [s.labels for s in samples]


# ----------------------------------------------------------------- augment


def test_augment_grows_and_is_deterministic() -> None:
    samples = make_samples(repeats=2)
    spec = AugmentSpec(
        perturbations=(PerturbationConfig(name="dialect_intensity_dial"),), multiplier=2, seed=3
    )
    first = augment_samples(samples, spec)
    second = augment_samples(samples, spec)
    assert len(first) == len(samples) + 2 * len(samples)
    assert [s.id for s in first] == [s.id for s in second]
    assert [s.text for s in first] == [s.text for s in second]
    assert first[: len(samples)] == list(samples)  # originals preserved first


def test_negative_seed_is_rejected_at_config_construction() -> None:
    from pydantic import ValidationError

    # Both seeds feed numpy's default_rng, which rejects a negative value; the
    # constraint lives on the config so a bad seed is caught when the config is
    # built rather than crashing mid-run inside the rng.
    with pytest.raises(ValidationError):
        PerturbationConfig(name="typo_noise", seed=-1)
    with pytest.raises(ValidationError):
        AugmentSpec(perturbations=(PerturbationConfig(name="typo_noise"),), seed=-1)


# ------------------------------------------------------------------ report


def _tiny_report() -> RobustnessReport:
    def cell(perturbation: str, level: float, f1: float) -> RobustnessCell:
        ci = MetricCI(metric="f1_macro", point=f1, low=f1 - 0.1, high=f1 + 0.1)
        return RobustnessCell(
            perturbation=perturbation, level=level, n=10, accuracy=0.9, f1_macro=f1, intervals=(ci,)
        )

    curve = RobustnessCurve(
        perturbation="asr_noise",
        clean_f1=0.88,
        cells=(
            cell("asr_noise", 0.0, 0.88),
            cell("asr_noise", 1.0, 0.5),
        ),
    )
    return RobustnessReport(
        model="logistic_regression",
        target="dialect",
        bootstrap=BootstrapSpec(),
        baseline=cell("clean", 0.0, 0.88),
        curves=(curve,),
    )


def test_curve_derived_fields() -> None:
    curve = _tiny_report().curves[0]
    assert curve.degradation_slope == pytest.approx((0.5 - 0.88) / 1.0)
    assert curve.breakdown_level == 1.0  # 0.5 < 0.8 * 0.88


def test_report_markdown_and_save_is_byte_stable(tmp_path: Path) -> None:
    report = _tiny_report()
    markdown = report.to_markdown()
    assert "# Robustness - logistic_regression (dialect)" in markdown
    assert "Clean macro-F1: 0.8800 [0.7800, 0.9800] over 10 samples" in markdown
    assert "| asr_noise | 0.8800 [0.7800, 0.9800] | 0.5000 [0.4000, 0.6000] |" in markdown
    assert "95% percentile bootstrap" in markdown
    report.save(tmp_path / "a.json")
    report.save(tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_report_import_is_light() -> None:
    code = (
        "import sys, tulip.robustness.report as _;"
        "heavy=[m for m in ('sklearn','torch') if m in sys.modules];"
        "raise SystemExit(1 if heavy else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603  (trusted, fixed input)
    assert result.returncode == 0


# ------------------------------------------------------------------ sweep


@pytest.fixture
def sweep_config(tmp_path: Path) -> ExperimentConfig:
    corpus = write_manifest_corpus(tmp_path / "corpus", speakers=6, variants=2)
    return make_manifest_experiment_config(corpus, tmp_path / "artifacts", name="robust")


def test_an_untouched_text_keeps_the_board_interval(
    sweep_config: ExperimentConfig, tmp_path: Path
) -> None:
    from tulip.data.splitting import speaker_disjoint_split
    from tulip.pipeline.experiment import build_classifier, collect_predictions

    samples = make_noisy_samples(speakers=20)
    spec = PerturbationConfig(name="typo_noise", levels=(0.0, 1.0))
    report = run_robustness(sweep_config, perturbations=[spec], samples=samples)

    splits = speaker_disjoint_split(samples, sweep_config.split)
    classifier = build_classifier(sweep_config)
    classifier.fit(splits.train)
    board = collect_predictions(classifier, splits.test).scores()
    clean, noisy = report.curves[0].cells
    assert board.interval().low < board.interval().high
    assert report.baseline.intervals == clean.intervals == board.intervals
    assert noisy.intervals != clean.intervals

    report.save(tmp_path / "robustness.json")
    saved = json.loads((tmp_path / "robustness.json").read_text(encoding="utf-8"))
    assert saved["bootstrap"] == {"alpha": 0.05, "n_resamples": 2000, "seed": 0}
    assert {entry["metric"] for entry in saved["curves"][0]["cells"][0]["intervals"]} == {
        "accuracy",
        "f1_macro",
        "f1_weighted",
    }


def test_run_robustness_deterministic_and_degrades(
    sweep_config: ExperimentConfig, tmp_path: Path
) -> None:
    samples = make_samples(repeats=6)
    specs = [PerturbationConfig(name="asr_noise", levels=(0.0, 0.5, 1.0), seed=0)]
    first = run_robustness(sweep_config, perturbations=specs, samples=samples)
    second = run_robustness(sweep_config, perturbations=specs, samples=samples)

    first.save(tmp_path / "first.json")
    second.save(tmp_path / "second.json")
    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()
    assert first.to_markdown() == second.to_markdown()

    curve = first.curves[0]
    # The level-0 cell is identity, so it equals the clean baseline exactly.
    assert curve.cells[0].f1_macro == first.baseline.f1_macro
    # Clean is at least as good as the worst perturbed cell, within noise.
    worst = min(cell.f1_macro for cell in curve.cells)
    assert first.baseline.f1_macro >= worst - 0.1


@pytest.mark.parametrize("name", _REWRITERS)
def test_a_sweep_with_no_rewrites_is_flat(
    name: str, sweep_config: ExperimentConfig, tmp_path: Path
) -> None:
    # The model reads case and punctuation, so losing either would move its score.
    rules = tmp_path / "rules.yaml"
    rules.write_text(_NO_MATCH_RULES, encoding="utf-8")
    texts = {"podhale": "Tak!", "silesia": "Tak?", "kurpie": "TAK?"}
    samples = [
        sample.model_copy(update={"text": texts.get(str(sample.labels.dialect), "Tak")})
        for sample in make_samples(repeats=6)
    ]
    features = [ComponentConfig(name="char_tfidf", params={"lowercase": False, "min_df": 1})]
    config = sweep_config.model_copy(update={"features": features})
    spec = PerturbationConfig(name=name, params={"rules_path": str(rules)})
    report = run_robustness(config, perturbations=[spec], samples=samples)
    (curve,) = report.curves
    assert report.baseline.f1_macro > 0.9, "the model must have learned the case and punctuation"
    assert {cell.f1_macro for cell in curve.cells} == {report.baseline.f1_macro}
    assert curve.degradation_slope == 0.0
    assert curve.breakdown_level is None


def test_perturbation_config_rejects_bad_levels() -> None:
    from pydantic import ValidationError

    from tulip.robustness import PerturbationConfig

    with pytest.raises(ValidationError, match="non-empty"):
        PerturbationConfig(name="typo_noise", levels=())
    with pytest.raises(ValidationError, match="within"):
        PerturbationConfig(name="typo_noise", levels=(0.5, 1.5))
