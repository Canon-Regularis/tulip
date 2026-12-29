"""The technical report renders from the files the analysis commands write.

The real aggregates need corpora that cannot be redistributed, so nobody sees a
wrong marker until the real run, hours of training later. This rehearsal writes
the cross-validation, learning-curve, transfer and robustness files from a small
synthetic corpus, under the names the runbook gives them, and renders the report's
own markers against them. Markers that read other files are replaced by a fixed
number, since their formats have tests of their own.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from conftest import make_manifest_experiment_config, make_noisy_samples, write_noisy_corpus
from tulip.evaluation import transfer_matrix
from tulip.evaluation.report_refs import _MARKER, render_report
from tulip.pipeline import CVConfig, cross_validate_models, learning_curve
from tulip.robustness import PerturbationConfig, run_robustness

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tulip.config.schemas import ExperimentConfig

_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATE = _ROOT / "reports" / "technical-report.md"

_REHEARSED = re.compile(r"num analyses/((?:crossval|learning-curve|transfer|robustness)-\S+\.json)")
_STAND_IN = "{{ lit 0.500 }}"

#: A score followed by its interval or range, as the report writes them.
_WITH_RANGE = re.compile(
    r"(\d\.\d{3})\s+\((?:bootstrap )?(?:interval|range)\s+(\d\.\d{3})\s+to\s+(\d\.\d{3})\)"
)


def _write_crossval(config: ExperimentConfig, models: Sequence[str], path: Path) -> None:
    cross_validate_models(config, CVConfig(k=3), models).save(path)


@pytest.fixture(scope="module")
def analyses(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An ``analyses/`` folder holding the four kinds of file."""
    root = tmp_path_factory.mktemp("rehearsal")
    config = make_manifest_experiment_config(
        write_noisy_corpus(root / "corpus"), root / "artifacts"
    )
    out = root / "analyses"
    _write_crossval(
        config, ["majority", "logistic_regression"], out / "crossval-real-text-char.json"
    )
    _write_crossval(config, ["logistic_regression"], out / "crossval-real-text-lexical.json")
    # HerBERT is not trained here; only its name matters to the markers.
    neural = out / "crossval-real-text-neural.json"
    _write_crossval(config, ["logistic_regression"], neural)
    payload = json.loads(neural.read_text(encoding="utf-8"))
    payload["models"][0]["model"] = "herbert"
    neural.write_text(json.dumps(payload), encoding="utf-8")

    learning_curve(config).save(out / "learning-curve-real-text-char.json")
    samples = make_noisy_samples()
    transfer_matrix(config, samples=samples).save(out / "transfer-real-text-char.json")
    spec = PerturbationConfig(name="dialect_intensity_dial")
    run_robustness(config, perturbations=[spec], samples=samples).save(
        out / "robustness-real-text-char.json"
    )
    return out


def _rehearsal_template() -> str:
    """The real template, with every marker outside the rehearsal replaced."""

    def keep_or_replace(match: re.Match[str]) -> str:
        marker = match.group(0)
        if match.group(1) == "lit" or _REHEARSED.search(marker):
            return marker
        return _STAND_IN

    return _MARKER.sub(keep_or_replace, _TEMPLATE.read_text(encoding="utf-8"))


def test_the_report_renders_from_what_the_commands_write(analyses: Path) -> None:
    template = _rehearsal_template()
    used = set(_REHEARSED.findall(template))
    assert used == {path.name for path in analyses.iterdir()}, "a file is never quoted, or missing"

    report = render_report(template, root=_ROOT, overrides={"analyses": analyses}).markdown
    assert "n/a" not in report

    quoted = [tuple(map(float, found)) for found in _WITH_RANGE.findall(report)]
    # Six from the boards, four cross-validated, two on the curve, one for the
    # mean transfer score, three for robustness.
    assert len(quoted) == 16
    assert len(set(quoted)) > 6, "the corpus is too easy to tell the figures apart"
    for score, low, high in quoted:
        assert low <= score <= high
