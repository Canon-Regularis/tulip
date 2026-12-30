"""Dataset and model card commands."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from tulip.cli._context import _console, _read_json_mapping, _tulip_errors, cards_app

if TYPE_CHECKING:
    from tulip.core.types import DatasetInfo
    from tulip.data.splitting import DatasetSplits
    from tulip.data.validation import ManifestReport


def _emit(markdown: str, destination: Path | None) -> None:
    """Print a rendered card, or write it to ``destination``."""
    if destination is None:
        _print_markdown(markdown)
        return
    from tulip._serialize import write_markdown

    destination.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(destination, markdown)
    _console.print(f"[green]card written to {destination}[/green]")


def _print_markdown(markdown: str) -> None:
    """Print Markdown unchanged, so ``> FILE`` captures exactly what ``--out`` writes.

    A terminal gets it through the console without markup or wrapping (a "[0.5,
    0.9]" interval stays, a long table row is not broken). A redirect gets the
    UTF-8 bytes themselves, since the platform's console encoding may not hold
    Polish letters or a "Δ" column header.
    """
    stream = sys.stdout
    if stream is None:  # pythonw and similar hosts have no console at all
        return
    buffer = getattr(stream, "buffer", None)
    if stream.isatty() or buffer is None:
        # A terminal, or a text-only stream (a notebook, redirect_stdout).
        _console.print(markdown, markup=False, highlight=False, soft_wrap=True)
        return
    text = markdown if markdown.endswith("\n") else markdown + "\n"
    stream.flush()
    buffer.write(text.encode("utf-8"))
    buffer.flush()


def _resolve_dataset_info(name: str | None, sources: list[str], *, hint: str = "") -> DatasetInfo:
    """Resolve corpus metadata, inferring the name from a single source when unset.

    When ``name`` is not given the corpus must be unambiguous: exactly one source,
    otherwise a clean error asks for ``--dataset``. Not every corpus is catalogued
    (the generic manifest loader is not), so an uncatalogued name falls back to the
    loader's own metadata rather than a fabricated tier and licence; an unknown name
    still raises.
    """
    from tulip.core.exceptions import ConfigurationError, DataError, UnknownComponentError
    from tulip.data import DATASETS, get_dataset_info

    inferred = name is None
    if name is None:
        if len(sources) != 1:
            raise ConfigurationError(
                f"cannot infer the corpus from {len(sources)} source(s) {sources}; "
                f"pass --dataset NAME{hint}"
            )
        name = sources[0]
    try:
        return get_dataset_info(name)
    except DataError:
        try:
            return DATASETS.create(name).info
        except UnknownComponentError as exc:
            if not inferred:
                raise
            raise ConfigurationError(
                f"the samples come from {name!r}, which is not a registered corpus; pass "
                "--dataset NAME for its metadata (for example --dataset manifest for a "
                "generic manifest corpus)"
            ) from exc


def _read_optional_text(path: Path | None, *, what: str) -> str | None:
    """Read an optional markdown argument, or raise a clean error on a bad file.

    A missing or undecodable file otherwise escapes the command's error boundary as
    a raw traceback that leaks an absolute path; this converts it to a ``DataError``.
    """
    if path is None:
        return None
    from tulip.core.exceptions import DataError

    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError(f"could not read {what} {path}: {exc}") from exc


def _refuse_mismatched_metadata(source: str, dataset: str) -> None:
    """Refuse ``--dataset`` naming another catalogued corpus than ``--source``.

    The datasheet would then carry one corpus's title, description, and licence
    over another corpus's counts. An uncatalogued source has no metadata of its
    own, so naming one with ``--dataset`` is how it gets some, and is allowed.

    Raises:
        ConfigurationError: if ``source`` is itself catalogued.
    """
    from tulip.core.exceptions import ConfigurationError, DataError
    from tulip.data import get_dataset_info

    try:
        get_dataset_info(source)
    except DataError:
        return
    raise ConfigurationError(
        f"--source {source} and --dataset {dataset} name different corpora; drop --dataset "
        f"and the datasheet takes {source}'s own metadata"
    )


def _refuse_draft_datasheets(paths: list[Path], texts: list[str]) -> None:
    """Refuse to publish a report that embeds a draft datasheet.

    Raises:
        ConfigurationError: naming every datasheet that still carries the draft
            banner of unfilled TODO placeholders.
    """
    from tulip.core.exceptions import ConfigurationError
    from tulip.evaluation.datasheet import is_draft

    drafts = [str(path) for path, text in zip(paths, texts, strict=True) if is_draft(text)]
    if drafts:
        raise ConfigurationError(
            f"these datasheets are drafts with TODO placeholders left: {', '.join(drafts)}; "
            "fill their specs and render them again, or pass --allow-placeholders to embed "
            "them anyway"
        )


def _point_to_the_full_report(report: ManifestReport) -> None:
    """Say on stderr that a manifest has problems the datasheet only counts."""
    errors, warnings = (report.counts.get(severity, 0) for severity in ("error", "warning"))
    if errors or warnings:
        typer.echo(
            f"the manifest has {errors} error(s) and {warnings} warning(s); the datasheet "
            "only counts them, and `tulip data validate` lists them",
            err=True,
        )


def _only_source(splits: DatasetSplits, source: str) -> DatasetSplits:
    """Keep only ``source``'s samples in every split.

    Raises:
        DataError: if no sample comes from ``source``; the message lists the
            sources the build does have.
    """
    from tulip.core.exceptions import DataError
    from tulip.data.splitting import DatasetSplits

    groups = splits.as_dict()
    kept = {name: [s for s in samples if s.source == source] for name, samples in groups.items()}
    if not any(kept.values()):
        present = sorted({s.source for samples in groups.values() for s in samples})
        raise DataError(f"no sample in this build comes from {source!r}; its sources are {present}")
    return DatasetSplits(**kept)


@cards_app.command("dataset")
@_tulip_errors
def card_dataset(
    build_manifest: Path = typer.Argument(..., help="A build_manifest.json from `data prepare`."),
    dataset: str | None = typer.Option(
        None, "--dataset", help="Catalogued corpus name (default: inferred from the manifest)."
    ),
    out: Path | None = typer.Option(None, "--out", help="Write the card here instead of stdout."),
) -> None:
    """Render a dataset card from a built dataset's audit manifest."""
    from tulip.evaluation.cards import dataset_card

    manifest = _read_json_mapping(build_manifest, what="build manifest")
    sources = list(manifest.get("sources") or {})
    info = _resolve_dataset_info(dataset, sources)
    _emit(dataset_card(info, manifest), out)


@cards_app.command("datasheet")
@_tulip_errors
def card_datasheet(
    build_dir: Path = typer.Argument(
        ..., help="A build directory (train/validation/test.jsonl) from `data prepare`."
    ),
    spec: Path = typer.Option(
        ..., "--spec", help="Datasheet prose spec YAML (see benchmarks/datasheets/)."
    ),
    dataset: str | None = typer.Option(
        None, "--dataset", help="Catalogued corpus name (default: inferred from the samples)."
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        help="Keep only this source corpus's samples, for one datasheet per corpus of a "
        "merged build.",
    ),
    manifest: Path | None = typer.Option(
        None,
        "--manifest",
        help="Source manifest to check. The datasheet gets a summary: counts, no sample "
        "IDs or file paths.",
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Write the datasheet here instead of stdout."
    ),
    allow_placeholders: bool = typer.Option(
        False,
        "--allow-placeholders",
        help="Render a spec that still has TODO placeholders, marked as a draft.",
    ),
) -> None:
    """Render a Gebru-style datasheet from a built dataset and a prose spec.

    Composes the corpus's catalog metadata, its split/speaker/class distributions
    at every taxonomy level, its geographic and demographic composition, and the
    prose fields in ``--spec`` into one byte-stable document. For a benchmark that
    merges corpora, render one datasheet per source corpus with ``--source``, so
    each counts only its own speakers and samples. A spec that still has TODO
    placeholders is refused, so placeholder text is never published by accident;
    ``--allow-placeholders`` renders it anyway as a marked draft.
    """
    from tulip.data.splitting import load_splits
    from tulip.evaluation.datasheet import datasheet, load_datasheet_spec

    if source is not None and dataset is not None and dataset != source:
        _refuse_mismatched_metadata(source, dataset)
    splits = load_splits(build_dir)
    if source is not None:
        splits = _only_source(splits, source)
    spec_model = load_datasheet_spec(spec)
    sources = sorted({s.source for group in splits.as_dict().values() for s in group})
    info = _resolve_dataset_info(
        dataset, sources, hint=" (or pick one corpus of a merged build with --source NAME)"
    )

    conformance = None
    if manifest is not None:
        from tulip.data.validation import validate_manifest

        conformance = validate_manifest(manifest)
        _point_to_the_full_report(conformance)
    rendered = datasheet(
        info,
        splits,
        spec_model,
        conformance=conformance,
        allow_placeholders=allow_placeholders,
    )
    _emit(rendered, out)


@cards_app.command("benchmark")
@_tulip_errors
def card_benchmark(
    board_dir: Path = typer.Argument(
        ..., help="A leaderboard output directory (leaderboard.md, significance-*.md)."
    ),
    datasheet: list[Path] = typer.Option(
        [],
        "--datasheet",
        help="A rendered datasheet to embed in the Dataset section (repeatable, one per corpus).",
    ),
    bias: Path | None = typer.Option(
        None,
        "--bias",
        help="A fairness/bias analysis markdown to embed (from "
        "`analyze --fairness --aggregates-only`).",
    ),
    title: str | None = typer.Option(None, "--title", help="Override the report title."),
    allow_placeholders: bool = typer.Option(
        False,
        "--allow-placeholders",
        help="Embed datasheets that are still drafts with TODO placeholders.",
    ),
    synthetic: bool = typer.Option(
        False, "--synthetic", help="Stamp a 'synthetic fixture, not real accuracy' caption."
    ),
    out: Path | None = typer.Option(None, "--out", help="Write the report here instead of stdout."),
) -> None:
    """Assemble a paper-style benchmark report from a board plus optional datasheets.

    Composes the label hierarchy, the protocol, the committed ``leaderboard.md`` and
    ``significance-*.md`` from ``board_dir``, and any supplied datasheet/bias
    sections into one byte-stable document (the seed for ``docs/benchmark.md``).
    Pass ``--datasheet`` once per corpus the benchmark uses. A datasheet rendered
    as a draft (``card datasheet --allow-placeholders``) is refused unless this
    command gets ``--allow-placeholders`` too. A bias analysis that lists single
    samples or named speakers is always refused.
    """
    from tulip.evaluation.benchmark_report import DEFAULT_TITLE, benchmark_report

    datasheets = [_read_optional_text(path, what="datasheet") or "" for path in datasheet]
    if not allow_placeholders:
        _refuse_draft_datasheets(datasheet, datasheets)
    bias_md = _read_optional_text(bias, what="bias analysis")
    report = benchmark_report(
        board_dir,
        title=title or DEFAULT_TITLE,
        datasheets=datasheets,
        bias_md=bias_md,
        synthetic=synthetic,
    )
    _emit(report, out)


@cards_app.command("model")
@_tulip_errors
def card_model(
    model_path: Path = typer.Argument(..., help="Saved model directory."),
    report: list[Path] = typer.Option(
        [], "--report", help="Evaluation report JSON (repeatable); default: auto-discovered."
    ),
    spec: Path | None = typer.Option(
        None,
        "--spec",
        help="Model-card spec YAML with the licence, intended use and limitations "
        "(see benchmarks/model-cards/).",
    ),
    allow_placeholders: bool = typer.Option(
        False,
        "--allow-placeholders",
        help="Render a spec that still has TODO placeholders, marked as a draft.",
    ),
    out: Path | None = typer.Option(None, "--out", help="Write the card here instead of stdout."),
) -> None:
    """Render a model card from a saved model's metadata and its evaluation reports.

    ``--spec`` adds what no artifact records: the licence, the intended use, the
    training and evaluation data, and the limitations. Without it the card says
    that they are not documented. A spec that still has TODO placeholders is
    refused; ``--allow-placeholders`` renders it as a marked draft.

    Reports are read from disk rather than from the model artifact: `save_model`
    deliberately does not embed metrics, so the card pairs `metadata.json` with
    the sibling `report_<split>.json` files written by `tulip train`.
    """
    from pydantic import ValidationError

    from tulip.core.exceptions import DataError
    from tulip.evaluation.cards import model_card
    from tulip.evaluation.model_card_spec import load_model_card_spec
    from tulip.evaluation.report import EvaluationReport
    from tulip.models.persistence import METADATA_FILENAME

    spec_model = load_model_card_spec(spec) if spec is not None else None
    sidecar = _read_json_mapping(model_path / METADATA_FILENAME, what="model metadata")
    paths = list(report) or sorted(model_path.parent.glob("report_*.json"))
    reports = {}
    for path in paths:
        _read_json_mapping(path, what="evaluation report")  # clean error on missing/corrupt JSON
        try:
            reports[path.stem.removeprefix("report_")] = EvaluationReport.load(path)
        except ValidationError as exc:
            raise DataError(
                f"{path} is not a valid evaluation report ({exc.error_count()} schema error(s)); "
                "expected a file written by `tulip train`"
            ) from exc
    _emit(model_card(sidecar, reports, spec_model, allow_placeholders=allow_placeholders), out)


@cards_app.command("report")
@_tulip_errors
def card_report(
    template: Path = typer.Argument(
        ..., help="A report template whose numbers are {{ num ... }} markers."
    ),
    source: list[str] = typer.Option(
        [],
        "--source",
        help="Point a declared alias at another directory, as ALIAS=DIR (repeatable), "
        "for a rehearsal against other boards.",
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help="Only check that every marker resolves; write nothing. With --out, also "
        "check that the file there is the current render.",
    ),
    out: Path | None = typer.Option(None, "--out", help="Write the report here instead of stdout."),
) -> None:
    """Render a report in which every number is read from a committed aggregate.

    The template declares its sources (directories under ``benchmarks/``) in front
    matter and quotes numbers only through markers, so rendering again after a
    board is regenerated quotes the new figures. A number typed into the prose,
    or a marker that does not resolve, fails the command with every problem
    listed. The rendered report opens with a comment naming each file it read and
    that file's digest, and ``--check --out FILE`` fails when FILE is not the
    current render, so a stale copy cannot go unnoticed.
    """
    from tulip.core.exceptions import ConfigurationError, DataError
    from tulip.evaluation.report_refs import render_report

    overrides: dict[str, Path] = {}
    for entry in source:
        alias, sep, directory = entry.partition("=")
        if not sep or not alias.strip() or not directory.strip():
            raise ConfigurationError(f"--source takes ALIAS=DIR, got {entry!r}")
        overrides[alias.strip()] = Path(directory.strip())
    text = _read_optional_text(template, what="report template")
    rendered = render_report(text or "", root=Path.cwd(), overrides=overrides)
    markdown = rendered.markdown.rstrip("\n")
    if check:
        if out is not None and _read_current(out) != markdown + "\n":
            raise DataError(
                f"{out} is not the current render of {template}; "
                f"run `tulip card report {template} --out {out}`"
            )
        _console.print(
            f"[green]every marker resolves ({len(rendered.sources)} source file(s))[/green]"
        )
        return
    _emit(markdown, out)


def _read_current(path: Path) -> str | None:
    """A rendered report's text with newlines normalised, or ``None`` if unreadable."""
    try:
        return path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError):
        return None
