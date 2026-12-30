"""Leaderboard, efficiency, and reproducibility commands."""

from __future__ import annotations

from pathlib import Path

import typer

from tulip.cli._context import (
    _console,
    _errors,
    _note_written,
    _print_frame,
    _print_json,
    _tulip_errors,
    app,
    repro_app,
)


@app.command()
@_tulip_errors
def leaderboard(
    suite_path: Path = typer.Argument(..., help="Leaderboard suite YAML (see benchmarks/)."),
    out: Path = typer.Option(Path("benchmarks/results"), "--out", help="Artifact root."),
    split: str = typer.Option("test", help="Split shown in the printed table."),
    tracks: bool = typer.Option(
        False, "--tracks", help="Read a multi-track suite and rank each modality separately."
    ),
    significance: bool = typer.Option(
        True,
        "--significance/--no-significance",
        help="Also write per-experiment paired significance (CIs + McNemar).",
    ),
    sig_seed: int = typer.Option(0, "--sig-seed", help="Bootstrap seed for the significance CIs."),
    jobs: int = typer.Option(
        1,
        "--jobs",
        "-j",
        help="Models to train in parallel per config (-1 for all cores); "
        "results are byte-identical to the sequential run.",
    ),
) -> None:
    """Regenerate the reproducible leaderboard for a whole suite of configs.

    ``leaderboard.md`` and ``provenance.json`` are deterministic: the same seeds
    reproduce them byte for byte, which is what makes the committed artifact an
    auditable benchmark rather than a snapshot. ``--tracks`` reads a multi-track
    suite instead: it writes one ranking per modality (text, audio, transcribed
    speech) to ``leaderboard-tracks.md``, and a full board per track under
    ``<suite>/<track>/`` with the same artifacts and guarantees.
    """
    if tracks:
        _run_tracked_leaderboard(
            suite_path, out, significance=significance, sig_seed=sig_seed, jobs=jobs
        )
        return

    from tulip.evaluation.benchmark import comparison_table
    from tulip.evaluation.leaderboard import (
        load_suite,
        run_leaderboard,
        write_leaderboard,
        write_significance,
    )

    suite = load_suite(suite_path)
    results = run_leaderboard(suite, n_jobs=jobs)
    destination = out / suite.name
    write_leaderboard(results, destination, suite=suite)
    if significance:
        experiments = write_significance(results, destination, seed=sig_seed)
        if experiments:
            _console.print(
                f"[green]significance written for {len(experiments)} experiment(s)[/green]"
            )

    frame = comparison_table(results, split=split, sort_by="f1_macro")
    _print_frame(frame, f"leaderboard {suite.name!r} ({split} split)")
    _console.print(f"[green]leaderboard written to {destination}[/green]")


def _run_tracked_leaderboard(
    suite_path: Path, out: Path, *, significance: bool, sig_seed: int, jobs: int
) -> None:
    """Run and write a multi-track leaderboard (``leaderboard --tracks``)."""
    from tulip.evaluation.tracks import (
        load_tracked_suite,
        run_tracked_leaderboard,
        write_tracked_leaderboard,
        write_tracked_significance,
    )

    suite = load_tracked_suite(suite_path)
    track_results = run_tracked_leaderboard(suite, n_jobs=jobs)
    destination = out / suite.name
    write_tracked_leaderboard(track_results, destination, suite=suite)
    written = (
        write_tracked_significance(track_results, destination, seed=sig_seed)
        if significance
        else {}
    )
    for track_result in track_results:
        name = track_result.track.name
        experiments = written.get(name, [])
        _console.print(
            f"[dim]track {name}: {len(track_result.results)} result(s), "
            f"significance for {len(experiments)} experiment(s)[/dim]"
        )
    _console.print(f"[green]tracked leaderboard written to {destination}[/green]")


@app.command()
@_tulip_errors
def efficiency(
    model_path: Path = typer.Argument(..., help="Saved model directory."),
    data: Path = typer.Argument(..., help="Samples to time predictions over."),
    model: str = typer.Option("model", "--model", help="Model name recorded on the record."),
    repeats: int = typer.Option(3, "--repeats", min=1, help="Timed passes; the median is kept."),
    out: Path | None = typer.Option(None, "--out", help="Write the record JSON here (excluded)."),
    json_output: bool = typer.Option(False, "--json", help="Emit the record as JSON."),
) -> None:
    """Measure a saved model's inference latency, size, and parameter count.

    These numbers are machine dependent, so the record is an excluded artifact:
    it never feeds the byte-stable leaderboard or provenance.
    """
    from tulip.data import read_samples
    from tulip.evaluation.efficiency import measure_efficiency, write_efficiency
    from tulip.pipeline import DialectClassifier

    classifier = DialectClassifier.load(model_path)
    record = measure_efficiency(
        classifier,
        list(read_samples(data)),
        model=model,
        repeats=repeats,
        model_dir=model_path,
    )
    if out is not None:
        write_efficiency([record], out)
        _note_written("efficiency", out, json_output=json_output)
    if json_output:
        _print_json(record.model_dump_json())
    else:
        size = (
            "n/a"
            if record.model_size_bytes is None
            else f"{record.model_size_bytes / 1024:.1f} KiB"
        )
        params = "n/a" if record.n_params is None else str(record.n_params)
        _console.print(
            f"latency [bold]{record.latency_ms:.4f} ms[/bold]/sample over {record.n_samples} "
            f"sample(s); size {size}; params {params}"
        )


@repro_app.command("verify")
@_tulip_errors
def repro_verify(
    suite_path: Path = typer.Argument(..., help="Leaderboard suite YAML to regenerate."),
    against: Path = typer.Option(
        Path("benchmarks/results"), "--against", help="Committed artifact root to compare with."
    ),
    tracks: bool = typer.Option(
        False, "--tracks", help="Read a multi-track suite and check every track's board."
    ),
) -> None:
    """Regenerate a suite and fail if it no longer matches the committed board.

    Byte-compares every committed artifact except ``leaderboard.json`` (which
    carries wall-clock timings). Exits non-zero on any drift, so CI catches a
    hidden nondeterminism, a moved generator default, an environment shift, or a
    silent metric regression instead of shipping it. With ``--tracks`` it reads a
    multi-track suite and checks the combined ranking and every track's board,
    skipping each ``leaderboard.json`` the same way.
    """
    import tempfile

    from tulip.cli._repro import verify_reproduction

    with tempfile.TemporaryDirectory(prefix="tulip-repro-") as scratch:
        drift = verify_reproduction(suite_path, against, Path(scratch), tracked=tracks)
    _report_repro_drift(drift)


@repro_app.command("from-scratch")
@_tulip_errors
def repro_from_scratch(
    suite_path: Path = typer.Argument(..., help="Leaderboard suite YAML to reproduce."),
    against: Path = typer.Option(
        Path("benchmarks/results"), "--against", help="Committed artifact root to compare with."
    ),
    tracks: bool = typer.Option(
        False, "--tracks", help="Read a multi-track suite and check every track's board."
    ),
) -> None:
    """Reproduce the committed board in full isolation, then match it byte-for-byte.

    Stronger than ``repro verify``: every build artifact (splits, trained models)
    is redirected into a throwaway directory too, so the run reads and writes
    nothing outside it. This proves the committed board depends only on the
    committed source, exactly as a fresh checkout in a clean container does, and
    is the command the Dockerfile runs. Byte-exact matching is platform sensitive,
    so run it on the platform that produced the committed board. ``--tracks``
    reproduces a multi-track suite the same way.
    """
    import tempfile

    from tulip.cli._repro import reproduce_from_scratch

    with tempfile.TemporaryDirectory(prefix="tulip-scratch-") as scratch:
        drift = reproduce_from_scratch(suite_path, against, Path(scratch), tracked=tracks)
    _report_repro_drift(drift)


def _report_repro_drift(drift: list[str]) -> None:
    """Print a reproduction result and exit non-zero on any drift."""
    if drift:
        _errors.print(f"reproduction FAILED: {len(drift)} artifact(s) drifted:")
        for line in drift:
            # One line per drift, never wrapped or read as markup, so a path
            # and its field list stay together for anyone parsing the report.
            _errors.print(f"  - {line}", markup=False, soft_wrap=True)
        raise typer.Exit(code=1)
    _console.print("[green]reproduced the committed leaderboard byte-for-byte[/green]")


@repro_app.command("verify-lock")
@_tulip_errors
def repro_verify_lock(
    config_path: Path = typer.Argument(..., help="Experiment config YAML whose splits to rebuild."),
    lock: Path = typer.Argument(
        ..., help="Committed split lock to reproduce, e.g. split_lock-real-text-char.json."
    ),
) -> None:
    """Rebuild an experiment's splits from local data and check the committed lock.

    The reproducibility check for a benchmark whose corpus cannot be
    redistributed: the split fingerprint is committed but the raw data is not. A
    build writes its lock as ``split_lock.json``; a suite with several configs
    commits each one under its config's name (``split_lock-<config name>.json``),
    and any name works here. This rebuilds the speaker-disjoint split from the local
    ``data/raw`` and confirms it reproduces the committed fingerprint, so the exact
    split behind the committed real numbers is verifiable while the data stays
    private. It fails loudly if the local data no longer produces that split.
    """
    from tulip.config import load_experiment_config
    from tulip.data import DatasetBuilder
    from tulip.data.fingerprint import SplitFingerprint, verify_splits

    config = load_experiment_config(config_path)
    splits = DatasetBuilder(config.data).build(config.split, target=config.target)
    verify_splits(splits, SplitFingerprint.load(lock))
    _console.print(f"[green]local splits reproduce the committed lock {lock}[/green]")
