"""The help panels and the CLI reference page: .github/scripts/cli_reference.py.

The docs build writes the page from the live command tree, so these tests render it
the same way. They need no mkdocs: the strict docs build in CI covers the build hook,
because the page's entry in the site navigation fails that build if the page is missing.
"""

from __future__ import annotations

import html
import importlib.util
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import typer
from typer.testing import CliRunner

from tulip.cli._panels import PANELS
from tulip.cli.app import app

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

# tests/ sits directly under the repository root.
_SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "cli_reference.py"
_HEADING = re.compile(r"^#{2,4} `(tulip[^`]*)`$", re.MULTILINE)
_ENTRY = re.compile(r"^- `([^`]+)`(.*)$", re.MULTILINE)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cli_reference", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _names(entry: str, kind: str) -> set[str]:
    """The names an entry such as ``-m, --model <str>`` lists."""
    if kind == "option":
        return set(re.findall(r"(?<![\w-])-[\w-]+", entry))
    # Written in capitals or with brackets, depending on the typer version.
    return {re.sub(r"\W", "", entry.split()[0]).lower()}


def _walk(command: Any, path: str) -> Iterator[tuple[str, Any]]:
    yield path, command
    for name, child in getattr(command, "commands", {}).items():
        yield from _walk(child, f"{path} {name}")


def _reads(markdown: str) -> str:
    """The text a reader sees: escapes undone and line breaks joined."""
    return " ".join(html.unescape(re.sub(r"\\([*_])", r"\1", markdown)).split())


_ROOT: Any = typer.main.get_command(app)
_COMMANDS: dict[str, Any] = dict(_walk(_ROOT, "tulip"))


@pytest.fixture(scope="module")
def page() -> str:
    return _load_script().render_page()


@pytest.fixture(scope="module")
def sections(page: str) -> dict[str, str]:
    """Each command's own part of the page, by its full name."""
    _, *parts = _HEADING.split(page)
    return dict(zip(parts[::2], parts[1::2], strict=True))


class TestPanels:
    def test_every_command_is_in_exactly_one_panel(self) -> None:
        listed = [name for names in PANELS.values() for name in names]
        # Comparing lists also catches a duplicate, and a name that no longer exists.
        assert sorted(listed) == sorted(_ROOT.commands), "update PANELS in src/tulip/cli/_panels.py"

    def test_commands_follow_the_table(self) -> None:
        shown = [(command.rich_help_panel, name) for name, command in _ROOT.commands.items()]
        assert shown == [(panel, name) for panel, names in PANELS.items() for name in names]

    def test_help_shows_the_panels_in_order(self) -> None:
        result = CliRunner().invoke(app, ["--help"])
        assert result.exit_code == 0
        positions = [result.output.find(f" {panel} ") for panel in PANELS]
        assert -1 not in positions
        assert positions == sorted(positions)
        # Typer's own panel for commands that have none.
        assert " Commands " not in result.output


@pytest.mark.parametrize("path", _COMMANDS)
def test_help_has_no_double_backticks(path: str) -> None:
    command = _COMMANDS[path]
    texts = [command.help, *(getattr(param, "help", None) for param in command.params)]
    assert not [text for text in texts if text and "``" in text]


class TestPage:
    def test_has_one_section_per_command(self, page: str) -> None:
        assert sorted(_HEADING.findall(page)) == sorted(_COMMANDS)

    def test_groups_commands_by_panel(self, page: str) -> None:
        titles = re.findall(r"^## ([^`\n]+)$", page, re.MULTILINE)
        assert titles == list(PANELS)

    @pytest.mark.parametrize("path", _COMMANDS)
    def test_lists_every_argument_and_flag(self, path: str, sections: dict[str, str]) -> None:
        _, _, lists = sections[path].partition("**Arguments**")
        arguments, _, options = (lists or sections[path]).partition("**Options**")
        listed = {"argument": _ENTRY.findall(arguments), "option": _ENTRY.findall(options)}
        for param in _COMMANDS[path].params:
            kind = param.param_type_name
            # Whole names, because "-h" is also inside "--help".
            names = {param.name} if kind == "argument" else {*param.opts, *param.secondary_opts}
            texts = [text for entry, text in listed[kind] if names <= _names(entry, kind)]
            assert len(texts) == 1, f"{names} is not listed once"
            assert " ".join((param.help or "").split()) in _reads(texts[0])

    @pytest.mark.parametrize("path", _COMMANDS)
    def test_shows_the_description_and_usage(self, path: str, sections: dict[str, str]) -> None:
        text = sections[path]
        assert _COMMANDS[path].help
        assert _reads(text).startswith(" ".join(_COMMANDS[path].help.split()))
        assert f"\n```text\n{path} [OPTIONS]" in text

    def test_describes_help_once(self, page: str) -> None:
        assert page.count("`-h, --help`") == 1
        # The note must stay true for every command.
        for path in ("tulip", "tulip train", "tulip data list"):
            assert CliRunner().invoke(app, [*path.split()[1:], "-h"]).exit_code == 0

    def test_default_paths_use_forward_slashes(self, sections: dict[str, str]) -> None:
        assert "[default: data/raw]" in sections["tulip data list"]
        assert "[default: artifacts/registry]" in sections["tulip registry ls"]
        defaults = re.findall(r"\[default: [^]]*\]", "".join(sections.values()))
        # "\_" is an escaped underscore, not a path separator.
        assert not [text for text in defaults if re.search(r"\\[^_]", text)]

    def test_escapes_what_markdown_would_swallow(self, sections: dict[str, str]) -> None:
        # Once in a description and once in the help of an option.
        assert "tagged &lt;name&gt;-&lt;version&gt;" in sections["tulip registry push"]
        assert "&lt;output\\_dir&gt;" in sections["tulip data prepare"]
        prose = _load_script()._prose
        assert prose("name@<version> and a*b*c") == r"name@&lt;version&gt; and a\*b\*c"
        assert prose("Use `<suite>/*.md` here") == "Use `<suite>/*.md` here"
