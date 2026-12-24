"""A model's own prediction counts travel into its reports and benchmark tables.

The LLM baseline counts the replies it could not resolve to a label. Those counts
must reach every report built from its predictions, and the markdown tables must
say so, while every other model's output stays exactly as it was.
"""

from __future__ import annotations

from typing import Any

import pytest

from conftest import make_samples
from tulip.evaluation.benchmark import (
    BenchmarkResult,
    to_markdown_table,
    unresolved_reply_notes,
)
from tulip.evaluation.leaderboard import render_leaderboard_markdown
from tulip.evaluation.metrics import compute_metrics
from tulip.evaluation.report import PREDICTION_DIAGNOSTICS
from tulip.pipeline import DialectClassifier, evaluate_samples
from tulip.pipeline._assembly import prediction_diagnostics_of
from tulip.pipeline.calibrated import CalibratedClassifier


class _Block:
    def __init__(self, text: str) -> None:
        self.text = text


class _Response:
    def __init__(self, text: str) -> None:
        self.content = [_Block(text)]


class _HalfSureClient:
    """Answers ``podhale`` for texts that mention ``baca``, and hedges otherwise."""

    def __init__(self) -> None:
        self.messages = self

    def create(self, **kwargs: Any) -> _Response:
        text = str(kwargs["messages"][-1]["content"])
        return _Response("podhale" if "baca" in text.lower() else "I'm not sure.")


def _llm_classifier() -> DialectClassifier:
    classifier = DialectClassifier(model="llm_zeroshot").fit(make_samples(repeats=1))
    classifier.pipeline_._client_ = _HalfSureClient()
    return classifier


def test_the_llm_report_carries_its_unresolved_counts() -> None:
    classifier = _llm_classifier()
    samples = make_samples(repeats=1)
    report = evaluate_samples(classifier, samples, name="probe")
    diagnostics = report.metadata[PREDICTION_DIAGNOSTICS]
    assert diagnostics["texts"] == report.n_samples
    assert 0 < diagnostics["unresolved_replies"] < diagnostics["replies"]
    assert diagnostics["on_unparseable"] == "prior"


def test_the_report_markdown_reads_the_counts_as_a_sentence() -> None:
    report = evaluate_samples(_llm_classifier(), make_samples(repeats=1), name="probe")
    diagnostics = report.metadata[PREDICTION_DIAGNOSTICS]
    unresolved, replies = diagnostics["unresolved_replies"], diagnostics["replies"]
    line = next(
        line for line in report.to_markdown().splitlines() if line.startswith("- prediction")
    )
    assert line == (
        f"- prediction_diagnostics: {unresolved} of {replies} replies could not be resolved "
        f"to a label ({unresolved / replies:.1%}); {diagnostics['unresolved_texts']} of "
        f"{diagnostics['texts']} texts used the 'prior' row"
    )


def test_a_wrapper_reports_its_base_models_counts() -> None:
    classifier = _llm_classifier()
    samples = make_samples(repeats=1)
    calibrated = CalibratedClassifier(classifier).fit_calibration(samples)
    report = evaluate_samples(calibrated, samples, name="probe")
    assert report.metadata[PREDICTION_DIAGNOSTICS]["unresolved_replies"] > 0


def test_a_classical_report_has_no_diagnostics_key() -> None:
    samples = make_samples(repeats=2)
    classifier = DialectClassifier(model="logistic_regression", features=["char_tfidf"]).fit(
        samples
    )
    assert classifier.prediction_diagnostics() == {}
    report = evaluate_samples(classifier, samples, name="probe")
    assert PREDICTION_DIAGNOSTICS not in report.metadata


def test_an_object_without_the_method_reads_as_empty() -> None:
    assert prediction_diagnostics_of(object()) == {}


# --- markdown -------------------------------------------------------------------


def _result(model: str, diagnostics: dict[str, Any] | None) -> BenchmarkResult:
    metadata: dict[str, Any] = {"split": "test"}
    if diagnostics is not None:
        metadata[PREDICTION_DIAGNOSTICS] = diagnostics
    report = compute_metrics(["a", "b"], ["a", "b"], labels=["a", "b"], metadata=metadata)
    return BenchmarkResult(experiment="exp", model=model, reports={"test": report}, n_train=4)


_DIAGNOSTICS = {"replies": 40, "unresolved_replies": 3, "texts": 40, "unresolved_texts": 3}
_NOTE = "Note: llm_zeroshot (exp) could not resolve 3 of 40 replies (7.5%) to a label on test."


@pytest.mark.parametrize("render", [to_markdown_table, render_leaderboard_markdown])
def test_the_tables_note_unresolved_replies(render: Any) -> None:
    clean = [_result("logistic_regression", None)]
    with_llm = [*clean, _result("llm_zeroshot", _DIAGNOSTICS)]
    plain = render(clean)
    assert "Note:" not in plain
    noted = render(with_llm)
    assert noted.endswith(f"\n\n{_NOTE}")


@pytest.mark.parametrize("render", [to_markdown_table, render_leaderboard_markdown])
def test_a_fully_resolved_llm_adds_no_note(render: Any) -> None:
    resolved = {**_DIAGNOSTICS, "unresolved_replies": 0, "unresolved_texts": 0}
    assert "Note:" not in render([_result("llm_zeroshot", resolved)])


def test_notes_are_ordered_and_skip_a_missing_split() -> None:
    results = [
        _result("llm_fewshot", _DIAGNOSTICS),
        _result("llm_zeroshot", _DIAGNOSTICS),
        BenchmarkResult(experiment="exp", model="no_test_split"),
    ]
    notes = unresolved_reply_notes(list(reversed(results)))
    assert [note.split()[1] for note in notes] == ["llm_fewshot", "llm_zeroshot"]
