"""The analyze command: selective prediction and error analysis over a dump."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from tulip.cli._context import _console, _note_written, _print_json, _tulip_errors, app

#: Fields holding one entry per sample, left out of ``--aggregates-only`` JSON.
_PER_SAMPLE_SELECTIVE = {"curve"}
_PER_SAMPLE_ERRORS = {"hardest_errors", "least_confident"}

#: Rounding for committed analysis aggregates, matching the boards.
_AGGREGATE_DIGITS = 6


@app.command()
@_tulip_errors
def analyze(
    predictions_path: Path = typer.Argument(
        ..., help="A predictions_<split>.json written by `tulip train`."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit the reports as JSON."),
    top_k: int = typer.Option(10, "--top-k", min=1, help="Confused pairs / exemplars to show."),
    hierarchical: bool = typer.Option(
        False, "--hierarchical", help="Also report family/dialect hierarchical metrics."
    ),
    power: bool = typer.Option(
        False, "--power", help="Also report the minimum detectable effect at this sample size."
    ),
    fairness: bool = typer.Option(
        False, "--fairness", help="Also report subgroup disparity across slices."
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Write the reports to this file instead of the console."
    ),
    aggregates_only: bool = typer.Option(
        False,
        "--aggregates-only",
        help="Drop everything about a single sample or speaker (examples, the risk curve, "
        "speaker names), so the output can be committed. With --json, also round the numbers.",
    ),
) -> None:
    """Analyse a saved per-sample predictions dump: selective prediction + errors.

    Turns the ``predictions_test.json`` a training run leaves behind into an
    operator's diagnosis: a risk-coverage curve (accuracy at each coverage, AURC)
    and an error report (most-confused pairs, hardest mistakes, and per-slice
    fairness metrics). ``--hierarchical`` adds partial credit for a family-correct
    dialect miss; ``--power`` reports the smallest detectable accuracy gap;
    ``--fairness`` reports the worst-versus-best subgroup gap per slice.

    ``--aggregates-only`` keeps only corpus-level numbers, as Markdown or JSON: the
    hardest and least confident examples and the per-sample risk-coverage curve
    are dropped, per-speaker slices are dropped and the speaker disparity keeps
    its gap but not the speakers' names. The JSON's floats are rounded too, so
    it can sit beside a committed board. The Markdown can go into the benchmark
    report with ``card benchmark --bias``.
    """
    from tulip.evaluation.error_analysis import error_report
    from tulip.evaluation.fairness import fairness_report
    from tulip.evaluation.hierarchical_metrics import hierarchical_metrics
    from tulip.evaluation.power import minimum_detectable_effect
    from tulip.evaluation.predictions import SplitPredictions
    from tulip.evaluation.selective import selective_report

    predictions = SplitPredictions.load(predictions_path)
    selective = selective_report(predictions)
    errors = error_report(predictions, top_k=top_k)
    hier = (
        hierarchical_metrics(predictions.true_labels(), predictions.pred_labels())
        if hierarchical
        else None
    )
    mde = minimum_detectable_effect(len(predictions)) if power else None
    fair = fairness_report(predictions) if fairness else None

    if aggregates_only:
        errors = errors.aggregates()
        fair = fair.aggregates() if fair is not None else None

    if json_output:
        payload: dict[str, Any] = {
            "selective": selective.model_dump(
                mode="json", exclude=_PER_SAMPLE_SELECTIVE if aggregates_only else None
            ),
            "errors": errors.model_dump(
                mode="json", exclude=_PER_SAMPLE_ERRORS if aggregates_only else None
            ),
        }
        if hier is not None:
            payload["hierarchical"] = hier.model_dump(mode="json")
        if mde is not None:
            payload["power"] = mde.model_dump(mode="json")
        if fair is not None:
            payload["fairness"] = fair.model_dump(mode="json")
        if aggregates_only:
            from tulip._serialize import round_floats

            payload = round_floats(payload, _AGGREGATE_DIGITS)
        if out is not None:
            from tulip._serialize import write_sorted_json

            write_sorted_json(out, payload)
            _note_written("analysis", out, json_output=True)
        else:
            _print_json(json.dumps(payload, ensure_ascii=False))
        return

    sections = [selective.to_markdown(), errors.to_markdown()]
    sections += [extra.to_markdown() for extra in (hier, mde, fair) if extra is not None]
    if out is not None:
        # Write the raw markdown; routing the rich console to a file would let its
        # markup parsing mangle a table cell like "[0.5, 0.9]".
        from tulip._serialize import write_markdown

        write_markdown(out, "\n\n".join(sections))
        _note_written("analysis", out, json_output=False)
        return
    for index, section in enumerate(sections):
        if index:
            _console.print()
        _console.print(section)
