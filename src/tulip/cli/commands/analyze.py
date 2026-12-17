"""The analyze command: selective prediction and error analysis over a dump."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from tulip.cli._context import _console, _tulip_errors, app

#: Fields holding one entry per sample, left out of ``--aggregates-only`` output.
_PER_SAMPLE_SELECTIVE = {"curve"}
_PER_SAMPLE_ERRORS = {"hardest_errors", "least_confident"}

#: Slice dimensions whose group names identify a person, not a population.
_IDENTIFYING_DIMENSIONS = frozenset({"speaker_id"})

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
        help="With --json: drop every per-sample field (examples, the risk curve, speaker "
        "names) and round the rest, so the output can be committed.",
    ),
) -> None:
    """Analyse a saved per-sample predictions dump: selective prediction + errors.

    Turns the ``predictions_test.json`` a training run leaves behind into an
    operator's diagnosis: a risk-coverage curve (accuracy at each coverage, AURC)
    and an error report (most-confused pairs, hardest mistakes, and per-slice
    fairness metrics). ``--hierarchical`` adds partial credit for a family-correct
    dialect miss; ``--power`` reports the smallest detectable accuracy gap;
    ``--fairness`` reports the worst-versus-best subgroup gap per slice.

    ``--aggregates-only`` (with ``--json``) keeps only corpus-level numbers: the
    hardest and least confident examples and the per-sample risk-coverage curve
    are dropped, per-speaker slices are dropped and the speaker disparity keeps
    its gap but not the speakers' names, and floats are rounded, so the file can
    sit beside a committed board without carrying any sample or speaker.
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

    if aggregates_only and not json_output:
        from tulip.core.exceptions import ConfigurationError

        raise ConfigurationError("--aggregates-only shapes the JSON output; add --json")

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

            payload = round_floats(_without_identities(payload), _AGGREGATE_DIGITS)
        if out is not None:
            from tulip._serialize import write_sorted_json

            write_sorted_json(out, payload)
            _console.print(f"[green]analysis written to {out}[/green]")
        else:
            _console.print_json(data=payload)
        return

    sections = [selective.to_markdown(), errors.to_markdown()]
    sections += [extra.to_markdown() for extra in (hier, mde, fair) if extra is not None]
    if out is not None:
        # Write the raw markdown; routing the rich console to a file would let its
        # markup parsing mangle a table cell like "[0.5, 0.9]".
        from tulip._serialize import write_markdown

        write_markdown(out, "\n\n".join(sections))
        _console.print(f"[green]analysis written to {out}[/green]")
        return
    for index, section in enumerate(sections):
        if index:
            _console.print()
        _console.print(section)


def _without_identities(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop slices named after a speaker, and the speaker names in a disparity.

    A slice per speaker gives that speaker's accuracy, and with one sample it gives
    that sample's outcome. The disparity across speakers is still a population
    number, so it keeps its gap and ratio and loses only who was best and worst.
    """
    errors = payload["errors"]
    errors["slices"] = [
        row for row in errors["slices"] if row["dimension"] not in _IDENTIFYING_DIMENSIONS
    ]
    fairness = payload.get("fairness")
    if fairness is not None:
        for row in fairness["dimensions"]:
            if row["dimension"] in _IDENTIFYING_DIMENSIONS:
                row["best_group"] = row["worst_group"] = None
    return payload
