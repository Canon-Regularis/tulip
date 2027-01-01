"""Shared CLI context: the Typer apps, consoles, error boundary, and render helpers.

The command modules in :mod:`tulip.cli.commands` import from here so every group
attaches to the same app tree and renders through the same sinks. Keeping this
separate from ``app.py`` is what lets each command group live in its own module
instead of one god-module.

Heavy imports stay inside command bodies so ``tulip --help`` never pays for
scikit-learn.
"""

from __future__ import annotations

import codecs
import functools
import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from tulip import __version__
from tulip.cli._panels import PanelGroup
from tulip.core.exceptions import ConfigurationError, TulipError
from tulip.utils.logging import configure_logging

if TYPE_CHECKING:
    from tulip.labels.taxonomy import LabelLevel

app = typer.Typer(
    name="tulip",
    cls=PanelGroup,
    help="Polish dialect detection from text, transcribed speech, and audio.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
datasets_app = typer.Typer(help="Inspect and prepare the source corpora.", no_args_is_help=True)
app.add_typer(datasets_app, name="data")
cards_app = typer.Typer(help="Render dataset and model cards.", no_args_is_help=True)
app.add_typer(cards_app, name="card")
repro_app = typer.Typer(
    help="Reproducibility checks for the committed leaderboard.", no_args_is_help=True
)
app.add_typer(repro_app, name="repro")
registry_app = typer.Typer(
    help="Content-addressed model registry (versioning, promotion, rollback).",
    no_args_is_help=True,
)
app.add_typer(registry_app, name="registry")
models_app = typer.Typer(help="Inspect the model registry.", no_args_is_help=True)
app.add_typer(models_app, name="models")
features_app = typer.Typer(help="Inspect the feature registry.", no_args_is_help=True)
app.add_typer(features_app, name="features")
explainers_app = typer.Typer(help="Inspect the explainer registry.", no_args_is_help=True)
app.add_typer(explainers_app, name="explainers")


class _ResultConsole(Console):
    """The console for standard output.

    ``_redirect_as_utf8`` may switch the stream to UTF-8. Table borders and JSON
    escapes still follow the encoding it had before, because older Windows shells
    do not read UTF-8 and would garble them.
    """

    original_encoding: str | None = None

    @property
    def encoding(self) -> str:
        """The encoding rich picks its characters for."""
        return self.original_encoding or super().encoding


_console = _ResultConsole()
_errors = Console(stderr=True, style="bold red")
_notes = Console(stderr=True)

_P = ParamSpec("_P")


@dataclass
class _State:
    """Global toggles set by the root callback and read by the error boundary."""

    verbose: bool = False


_state = _State()


def _redirect_as_utf8() -> str | None:
    """Switch a redirected standard output to UTF-8; return the encoding it had.

    Windows gives a pipe or a file an older encoding that cannot hold letters such
    as "ż", so printing one would end the command. ``None`` means that the encoding
    stays: a terminal, a UTF-8 stream, one that cannot be switched, or an encoding
    the user chose with ``PYTHONIOENCODING``.
    """
    stream = sys.stdout
    switch = getattr(stream, "reconfigure", None)
    if switch is None or os.environ.get("PYTHONIOENCODING"):
        return None
    encoding = stream.encoding
    if codecs.lookup(encoding).name == "utf-8":
        return None
    if stream.isatty():
        # A terminal needs its own encoding, so a letter it lacks becomes "?".
        # Windows also calls NUL a terminal, and a discarded output must not fail.
        switch(errors="replace")
        return None
    switch(encoding="utf-8", errors=stream.errors)
    return encoding


def _tulip_errors(command: Callable[_P, None]) -> Callable[_P, None]:
    """Decorate a command with the uniform TulipError boundary and UTF-8 redirects."""

    @functools.wraps(command)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> None:
        # Here and not at start-up: typer draws ``--help`` itself, and its borders
        # must keep following the original encoding.
        _console.original_encoding = _redirect_as_utf8()
        try:
            command(*args, **kwargs)
        except TulipError as exc:
            if _state.verbose:
                raise
            # Escape the message: rich reads "[...]" as markup, and a
            # MissingDependencyError's install hint ends in the pip extra, so an
            # unescaped "tulip-dialect[hf]" renders as "tulip-dialect" and tells
            # the user to run a command that does not install what they need.
            _errors.print(f"error: {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    return wrapper


def _print_version(value: bool) -> None:
    if value:
        _console.print(f"tulip {__version__}")
        raise typer.Exit()


@app.callback()
def _global_options(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging and tracebacks."),
    version: bool = typer.Option(
        False,
        "--version",
        callback=_print_version,
        is_eager=True,  # handled during parsing, before "missing command" validation
        help="Print the tulip version and exit.",
    ),
) -> None:
    _state.verbose = verbose
    configure_logging(logging.DEBUG if verbose else logging.WARNING)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _print_frame(frame: Any, title: str) -> None:
    """Render a comparison DataFrame as a rich table under ``title``."""
    table = Table(title=title)
    for column in frame.columns:
        table.add_column(str(column))
    for _, row in frame.iterrows():
        table.add_row(*(_format_cell(value) for value in row))
    _console.print(table)


_NumberT = TypeVar("_NumberT", int, float)


def _parse_number_csv(
    value: str, cast: Callable[[str], _NumberT], *, name: str
) -> tuple[_NumberT, ...]:
    """Parse a comma-separated numeric CLI option, or raise a clean error.

    Empty tokens are ignored, so trailing commas and stray spaces are tolerated.
    A token ``cast`` rejects raises :class:`ConfigurationError` naming the option,
    rather than leaking a raw ``ValueError`` past the CLI error boundary.

    Args:
        value: The raw option string, e.g. ``"0.1,0.5,1.0"``.
        cast: Per-token parser, ``int`` or ``float``.
        name: The option name without dashes, e.g. ``"fractions"``; it names the
            option in the error message.

    Returns:
        The parsed numbers, in input order.

    Raises:
        ConfigurationError: if any non-empty token fails to parse.
    """
    try:
        return tuple(cast(part) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"--{name} must be comma-separated numbers, got {value!r}"
        ) from exc


def _parse_level(value: str) -> LabelLevel:
    """Parse a ``--level`` option into a :class:`LabelLevel`, or raise a clean error.

    A value outside the taxonomy raises :class:`ConfigurationError` listing the
    valid levels, rather than leaking a raw ``ValueError`` past the CLI error
    boundary.
    """
    from tulip.labels.taxonomy import LabelLevel

    try:
        return LabelLevel(value)
    except ValueError as exc:
        allowed = ", ".join(member.value for member in LabelLevel)
        raise ConfigurationError(f"unknown level {value!r}; use one of: {allowed}") from exc


def _write_unchanged(text: str, encoding: str | None = None) -> bool:
    """Write ``text`` to a redirect without wrapping; return ``False`` for a terminal.

    A terminal, or a text-only stream such as a notebook, is left to the caller.
    ``encoding`` replaces the stream's own.
    """
    stream = sys.stdout
    if stream is None:  # pythonw and similar hosts have no console at all
        return True
    buffer = getattr(stream, "buffer", None)
    if stream.isatty() or buffer is None:
        return False
    line_end = "" if text.endswith("\n") else "\n"
    stream.flush()
    buffer.write((text + line_end).encode(encoding or stream.encoding, stream.errors or "strict"))
    buffer.flush()
    return True


def _print_report(markdown: str, *, soft_wrap: bool = False) -> None:
    """Print a Markdown report; a redirect gets its exact text, so tables stay whole."""
    if _write_unchanged(markdown):
        return
    # markup=False: report markdown is data, not styled output, and a "[name]" in
    # a cell would otherwise be parsed as markup and vanish from the table.
    _console.print(markdown, markup=False, soft_wrap=soft_wrap)


def _print_json(text: str) -> None:
    """Print one JSON document; with ``--json`` nothing else may reach standard output.

    JSON is read as UTF-8, but a redirected Windows stream often has an older
    encoding that cannot hold a letter like "ż". Such a stream gets JSON escapes
    instead, which stand for the same text. Only a real terminal gets colours:
    ``FORCE_COLOR`` would put colour codes inside the JSON of a pipe or a file.
    """
    _console.print_json(
        text, highlight=_console.file.isatty(), ensure_ascii=_console.options.ascii_only
    )


def _note_written(what: str, destination: Path, *, json_output: bool) -> None:
    """Say that a file was written: on stderr with ``--json``, so the JSON stays clean."""
    console = _notes if json_output else _console
    console.print(f"[green]{what} written to {destination}[/green]")


def _emit_report(
    report: Any,
    *,
    json_output: bool,
    out: Path | None = None,
    saved_label: str | None = None,
    markdown: str | None = None,
) -> None:
    """Save an optional report file, then print it as JSON or markdown.

    The shared tail of the pipeline report commands: when ``out`` is set, save the
    report there and note it; then print the report as JSON (``--json``) or as its
    rendered markdown.

    Args:
        report: A report exposing ``save``, ``model_dump_json``, and
            ``to_markdown``.
        json_output: When ``True``, print JSON instead of markdown.
        out: When set, ``report.save(out)`` runs and a confirmation prints.
        saved_label: The noun in the "written to" confirmation; used only when
            ``out`` is set.
        markdown: Pre-rendered markdown to print instead of
            ``report.to_markdown()`` (e.g. a ``to_markdown(top_k=...)`` variant).
    """
    if out is not None:
        report.save(out)
        _note_written(saved_label or "report", out, json_output=json_output)
    if json_output:
        _print_json(report.model_dump_json())
    else:
        _print_report(markdown if markdown is not None else report.to_markdown())


def _read_json_mapping(path: Path, *, what: str) -> dict[str, Any]:
    """Read a JSON object, converting IO/parse failures into a clean ``DataError``.

    ``tulip.utils.io.read_json`` raises the underlying ``FileNotFoundError`` /
    ``JSONDecodeError``, and those escape the ``_tulip_errors`` boundary as a
    traceback that leaks absolute paths. Every other file-reading command in this
    CLI already fails with one clean ``error:`` line; this makes the card
    commands behave the same.
    """
    from tulip._jsonio import read_json_object
    from tulip.core.exceptions import DataError

    if not path.is_file():
        raise DataError(f"{what} not found: {path}")
    return read_json_object(path, what=what)
