"""Model-registry commands: add, promote, rollback, ls, resolve, push."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.table import Table

from tulip.cli._context import _console, _read_json_mapping, _tulip_errors, registry_app

if TYPE_CHECKING:
    from tulip.deploy import Stage

_DEFAULT_REGISTRY_ROOT = Path("artifacts/registry")


def _registry_option() -> Path:
    return typer.Option(_DEFAULT_REGISTRY_ROOT, "--registry", help="Registry root directory.")


def _parse_stage(value: str) -> Stage:
    """Parse a ``--stage`` value into a :class:`Stage`, or raise a clean error.

    Mirrors how the explain commands validate ``--level``: an unknown value
    raises :class:`ConfigurationError` naming the valid stages, instead of leaking
    the raw ``ValueError`` from ``Stage(value)`` past the CLI error boundary.
    """
    from tulip.core.exceptions import ConfigurationError
    from tulip.deploy import Stage

    try:
        return Stage(value)
    except ValueError as exc:
        options = ", ".join(member.value for member in Stage)
        raise ConfigurationError(f"unknown stage {value!r}; choose from: {options}") from exc


@registry_app.command("add")
@_tulip_errors
def registry_add(
    model_dir: Path = typer.Argument(..., help="Saved model directory to register."),
    name: str = typer.Option(..., "--name", help="Model name in the registry."),
    version: str = typer.Option(..., "--version", help="Version label (e.g. 1, 2025-01-a)."),
    stage: str = typer.Option("staging", "--stage", help="staging | production | archived."),
    report: Path | None = typer.Option(
        None, "--report", help="Evaluation report JSON whose headline metrics to record."
    ),
    registry: Path = _registry_option(),
) -> None:
    """Register a saved model artifact under a name and version (content-addressed)."""
    from tulip.deploy import ModelRegistry

    metrics = _report_metrics(report) if report is not None else None
    entry = ModelRegistry(registry).add(
        model_dir, name=name, version=version, stage=_parse_stage(stage), metrics=metrics
    )
    _console.print(
        f"[green]registered {entry.name}@{entry.version}[/green] "
        f"({entry.stage.value}) digest={entry.digest[:12]}"
    )


@registry_app.command("promote")
@_tulip_errors
def registry_promote(
    name: str = typer.Argument(..., help="Model name."),
    version: str = typer.Argument(..., help="Version to promote."),
    stage: str = typer.Option("production", "--stage", help="Target stage."),
    registry: Path = _registry_option(),
) -> None:
    """Promote a version to a stage (production archives the previous production)."""
    from tulip.deploy import ModelRegistry

    entry = ModelRegistry(registry).promote(name, version, stage=_parse_stage(stage))
    _console.print(f"[green]{entry.name}@{entry.version} is now {entry.stage.value}[/green]")


@registry_app.command("rollback")
@_tulip_errors
def registry_rollback(
    name: str = typer.Argument(..., help="Model name to roll back."),
    registry: Path = _registry_option(),
) -> None:
    """Restore the previous production version of a model in one step."""
    from tulip.deploy import ModelRegistry

    entry = ModelRegistry(registry).rollback(name)
    _console.print(f"[green]rolled back: {entry.name}@{entry.version} is now production[/green]")


@registry_app.command("ls")
@_tulip_errors
def registry_ls(
    name: str | None = typer.Argument(None, help="Filter to one model name."),
    registry: Path = _registry_option(),
) -> None:
    """List registered model versions and their stages."""
    from tulip.deploy import ModelRegistry

    store = ModelRegistry(registry)
    entries = store.versions_of(name) if name else store.entries()
    table = Table(title=f"model registry ({registry})")
    for column in ("name", "version", "stage", "digest", "target", "model class"):
        table.add_column(column)
    for entry in entries:
        table.add_row(
            entry.name,
            entry.version,
            entry.stage.value,
            entry.digest[:12],
            entry.target or "-",
            entry.model_class.rsplit(".", 1)[-1],
        )
    _console.print(table)


@registry_app.command("resolve")
@_tulip_errors
def registry_resolve(
    reference: str = typer.Argument(..., help="name, name@production, or name@<version>."),
    registry: Path = _registry_option(),
) -> None:
    """Resolve a reference to its artifact path and digest."""
    from tulip.deploy import ModelRegistry

    store = ModelRegistry(registry)
    entry = store.resolve(reference)
    _console.print(f"{entry.name}@{entry.version} ({entry.stage.value})")
    _console.print(f"digest: {entry.digest}")
    _console.print(f"path:   {store.path_for(entry)}")
    for publication in entry.publications:
        _console.print(
            f"hub:    {publication.repo_id}@{publication.tag} ({publication.commit[:12]})",
            soft_wrap=True,
        )


@registry_app.command("push")
@_tulip_errors
def registry_push(
    reference: str = typer.Argument(..., help="name, name@production, or name@<version>."),
    repo_id: str = typer.Option(
        ..., "--repo-id", help="Target Hub repository, e.g. someone/tulip-dialect."
    ),
    spec: Path | None = typer.Option(
        None,
        "--spec",
        help="Model-card spec YAML with the licence, intended use, data and limitations "
        "(required; see benchmarks/model-cards/).",
    ),
    private: bool = typer.Option(
        True, "--private/--public", help="Visibility when the repository is first created."
    ),
    force: bool = typer.Option(
        False, "--force", help="Move the version's tag if this version was pushed before."
    ),
    registry: Path = _registry_option(),
) -> None:
    """Publish a registered model version to the Hugging Face Hub.

    Commits the content-addressed artifact directory unchanged, plus a README
    rendered from the model card, as one commit that leaves only this version in
    the repository. The commit is tagged <name>-<version>, and the README's
    usage snippet downloads that tag. ``--spec`` gives the README its licence,
    intended use, data and limitations, and a push without a licence, with a
    blank section, or with a TODO placeholder is refused. Credentials come from the huggingface_hub
    login or the HF_TOKEN environment variable; tulip never stores a token.
    Needs the ``hf`` extra.
    """
    from rich.markup import escape

    from tulip.core.exceptions import ConfigurationError
    from tulip.deploy import ModelRegistry, push_to_hub
    from tulip.evaluation.model_card_spec import load_model_card_spec

    if spec is None:
        raise ConfigurationError(
            "a push needs a model-card spec that states the licence and the intended use; "
            "copy benchmarks/model-cards/real-text.yaml from the tulip repository, fill it "
            "in, and pass it with --spec FILE"
        )
    publication = push_to_hub(
        ModelRegistry(registry),
        reference,
        repo_id=repo_id,
        spec=load_model_card_spec(spec),
        private=private,
        force=force,
    )
    _console.print(
        f"[green]pushed {escape(reference)} to {escape(publication.url)} as tag "
        f"{escape(publication.tag)} ({publication.commit[:12]})[/green]",
        soft_wrap=True,
    )


def _report_metrics(report_path: Path) -> dict[str, float]:
    """Read headline metrics from an evaluation report JSON for a registry entry."""
    payload = _read_json_mapping(report_path, what="evaluation report")
    keys = ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "roc_auc_macro_ovr")
    return {key: float(payload[key]) for key in keys if isinstance(payload.get(key), (int, float))}
