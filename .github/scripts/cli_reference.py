"""Write the CLI reference page, ``reference/cli.md``, while mkdocs builds the docs.

``mkdocs.yml`` loads this file as a build hook. The page is rendered from the live
command tree on every build, so it always matches the code. It is not committed:
typer versions word the same option differently (``PATH`` or ``<path>``), and a
committed copy could only match one of them.

typer's own docs generator is missing from the locked typer, and mkdocs-click needs
the ``click`` package, which that typer no longer uses. This script only calls
methods that every supported typer has.
"""

from __future__ import annotations

import html
import re
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

import typer

from tulip.cli._panels import PANELS
from tulip.cli.app import app

if TYPE_CHECKING:
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files

PAGE = "reference/cli.md"

_INTRO = """\
# CLI Reference

Every `tulip` command with its arguments and options. This page is built from the
command line itself, so it always matches the code in the working tree. Commands are
grouped as in `tulip --help`.

Every command also takes `-h, --help`, which prints the same information and exits.

In a usage line, `{name}` is a required argument and `[name]` an optional one. An
option or argument with a type such as `<list[str]>` can be given more than once."""


def on_files(files: Files, config: MkDocsConfig) -> Files:
    """Add the page to the site (mkdocs calls this on every build)."""
    # mkdocs is only installed for the docs, and the tests import this file without it.
    from mkdocs.structure.files import File

    files.append(File.generated(config, PAGE, content=render_page()))
    return files


def render_page() -> str:
    """The whole page as Markdown."""
    # A new tree each time: a command keeps the help option of the first context it
    # was used with.
    root: Any = typer.main.get_command(app)
    context = typer.Context(root, info_name="tulip", **root.context_settings)
    blocks = [_INTRO, *_describe(root, context, depth=2)]
    for panel, names in PANELS.items():
        blocks.append(f"## {panel}")
        for name in names:
            blocks += _command(root.commands[name], name, context, depth=3)
    return "\n\n".join(blocks) + "\n"


def _command(command: Any, name: str, parent: typer.Context, *, depth: int) -> list[str]:
    """One command and, for a command group, everything in it."""
    context = typer.Context(command, info_name=name, parent=parent, **command.context_settings)
    blocks = _describe(command, context, depth=depth)
    for child_name, child in getattr(command, "commands", {}).items():
        blocks += _command(child, child_name, context, depth=depth + 1)
    return blocks


def _describe(command: Any, context: typer.Context, *, depth: int) -> list[str]:
    """The heading, description, usage, arguments and options of one command."""
    path = context.command_path
    usage = " ".join([path, *command.collect_usage_pieces(context)])
    blocks = [f"{'#' * depth} `{path}`", _prose(command.help or ""), f"```text\n{usage}\n```"]
    for kind, title in (("argument", "Arguments"), ("option", "Options")):
        entries = [
            _entry(param, record)
            for param in command.get_params(context)
            if param.param_type_name == kind
            and "--help" not in param.opts
            and (record := param.get_help_record(context)) is not None
        ]
        if entries:
            blocks.append(f"**{title}**\n\n" + "\n".join(entries))
    return blocks


def _entry(param: Any, record: tuple[str, str]) -> str:
    """One argument or option as a list item."""
    name, text = record
    # Some typer versions escape "[" for the terminal.
    text = " ".join(text.replace("\\[", "[").split())
    if isinstance(param.default, PurePath):
        # The same page whichever system builds it.
        text = text.replace(str(param.default), param.default.as_posix())
    return f"- `{name}`: {_prose(text)}" if text else f"- `{name}`"


def _prose(text: str) -> str:
    """Escape what Markdown would swallow, such as ``<name>``, outside code spans."""
    parts = re.split(r"(`[^`]+`)", text)
    return "".join(
        part if part.startswith("`") else re.sub(r"([*_])", r"\\\1", html.escape(part, quote=False))
        for part in parts
    )
