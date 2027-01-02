"""The Sphinx markup on the docs site: .github/scripts/docstring_markup.py.

The script needs Griffe and mkdocs, which come with the ``docs`` extra. CI's docs job
runs it on the real pages, and the strict build there fails on markup that is left.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

griffe = pytest.importorskip("griffe")
pytest.importorskip("mkdocstrings")

if TYPE_CHECKING:
    from types import ModuleType

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github" / "scripts" / "docstring_markup.py"

_TOOLS = '''"""Uses :class:`Box` and :mod:`shop._store`."""

from pathlib import Path

from shop._store import Shelf

LIMIT = 3


class Box:
    """Holds things, see :meth:`open` and :data:`LIMIT`."""

    def open(self) -> None:
        """Opens this :class:`Box` onto a :class:`Shelf` at a :class:`Path`::

            box.open()

        It stays open.
        """

    class Lid:
        """Closes :meth:`Box.open`."""
'''

_STORE = '''"""Private module."""


class Shelf:
    """Carries :class:`Box`, but no :data:`LIMIT`."""
'''


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("docstring_markup", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with the small package ``shop``."""
    folder = tmp_path_factory.mktemp("source")
    package = folder / "shop"
    package.mkdir()
    (package / "__init__.py").write_text(
        '"""A shop."""\n\nfrom shop.tools import Box\n\n__all__ = ["Box"]\n', encoding="utf-8"
    )
    (package / "tools.py").write_text(_TOOLS, encoding="utf-8")
    (package / "_store.py").write_text(_STORE, encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def shop(source: Path) -> griffe.Module:
    """The package as the docs build loads it, with the extension named by its path."""
    return griffe.load(
        "shop", search_paths=[source], extensions=griffe.load_extensions(str(_SCRIPT))
    )


def _link(path: str, label: str) -> str:
    return f'<autoref identifier="{path}" optional>`{label}`</autoref>'


class TestOneDocstring:
    @pytest.mark.parametrize("role", ["class", "func", "meth", "mod", "data", "attr", "exc"])
    def test_every_role_is_converted(
        self, script: ModuleType, shop: griffe.Module, role: str
    ) -> None:
        text = script.to_markdown(f"See :{role}:`Box`.", shop["tools"])
        assert text == f"See {_link('shop.tools.Box', 'Box')}."

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            ("Box.open", _link("shop.tools.Box.open", "Box.open")),
            ("~Box.open", _link("shop.tools.Box.open", "open")),
            ("shop.tools.Box", _link("shop.tools.Box", "shop.tools.Box")),
            ("~shop.tools.Box", _link("shop.tools.Box", "Box")),
            ("Shelf", _link("shop._store.Shelf", "Shelf")),
            # Names that mean nothing here.
            ("hash", "`hash`"),
            ("numpy.random.Generator", "`numpy.random.Generator`"),
            ("~numpy.random.Generator", "`Generator`"),
            # Only a whole first part is the package name.
            ("shopping.cart", "`shopping.cart`"),
        ],
    )
    def test_a_name_is_resolved_and_shortened(
        self, script: ModuleType, shop: griffe.Module, target: str, expected: str
    ) -> None:
        assert script.to_markdown(f":class:`{target}`", shop["tools"]) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "Plain `code` and ``code``.",
            "Write ``:class:`Box` `` in a docstring.",
            "A code example ``over two\nlines with :class:`Box` `` in it.",
            "An unknown :ref:`glossary` role.",
            "A role with a domain, :py:class:`Box`.",
            "A role with a title, :class:`a box <Box>`.",
            "A range a::b inside a line.",
        ],
    )
    def test_everything_else_stays(
        self, script: ModuleType, shop: griffe.Module, text: str
    ) -> None:
        assert script.to_markdown(text, shop["tools"]) == text

    def test_a_role_between_double_backticks_is_converted(
        self, script: ModuleType, shop: griffe.Module
    ) -> None:
        text = script.to_markdown("``a`` is a :class:`Box`, ``b`` is not", shop["tools"])
        assert text == f"``a`` is a {_link('shop.tools.Box', 'Box')}, ``b`` is not"

    def test_a_block_marker_becomes_a_colon(self, script: ModuleType, shop: griffe.Module) -> None:
        text = script.to_markdown("Put it into::\n\n    a/\n\nOr::  \n\n    b/", shop)
        assert text == "Put it into:\n\n    a/\n\nOr:\n\n    b/"


class TestAPackage:
    def test_names_are_looked_up_from_where_they_stand(self, shop: griffe.Module) -> None:
        box, tools = _link("shop.tools.Box", "Box"), shop["tools"]
        assert tools.docstring.value == f"Uses {box} and {_link('shop._store', 'shop._store')}."
        assert tools["Box"].docstring.value == (
            f"Holds things, see {_link('shop.tools.Box.open', 'open')} "
            f"and {_link('shop.tools.LIMIT', 'LIMIT')}."
        )
        shelf = _link("shop._store.Shelf", "Shelf")
        path = _link("pathlib.Path", "Path")
        assert tools["Box.open"].docstring.value == (
            f"Opens this {box} onto a {shelf} at a {path}:\n\n    box.open()\n\nIt stays open."
        )
        lid = tools["Box.Lid"].docstring.value
        assert lid == f"Closes {_link('shop.tools.Box.open', 'Box.open')}."
        # This module imports neither, but the package above it has Box.
        assert shop["_store.Shelf"].docstring.value == f"Carries {box}, but no `LIMIT`."

    def test_the_source_code_keeps_its_markup(self, shop: griffe.Module) -> None:
        assert ":class:`Shelf` at a :class:`Path`::" in shop["tools.Box"].source


class TestThePageCheck:
    @pytest.mark.parametrize(
        ("html", "found"),
        [
            ("<p>See :ref:<code>glossary</code> now</p>", [":ref:glossary"]),
            ("<p>A :py:class:<code>Box</code></p>", [":class:Box"]),
            # "Every :ref:`x`" in a "Returns" section: "Every" became the name.
            ("<td><p>ref:<code>glossary</code></p></td>", ["ref:glossary"]),
            # Roles in "Raises:", with and without a full path.
            (
                "<td><code>&lt;autoref identifier=&#34;a.b&#34; optional&gt;`b`</code></td>",
                ["&lt;autoref identifier=&#34;a.b&#34; optional&gt;"],
            ),
            ("<td><code>`ValueError`</code></td>", ["`ValueError`"]),
            ("<p>Put <em>it</em> into::</p>", ["into::"]),
            ("<p>:class:<code>A</code> :func:<code>b</code></p>", [":class:A", ":func:b"]),
        ],
    )
    def test_it_finds_markup(self, script: ModuleType, html: str, found: list[str]) -> None:
        assert script.visible_markup(html) == found

    @pytest.mark.parametrize(
        "html",
        [
            "<p>Set the format: <code>x</code>, and a::b.</p>",
            "<p>In a docstring, write <code>:class:`Box`</code>.</p>",
            '<pre><span></span><code><span class="sd">See :class:`Box`::</span>\n</code></pre>',
            '<p>See <autoref identifier="a.b" optional><code>b</code></autoref>:</p>',
        ],
    )
    def test_it_ignores_code_and_ordinary_text(self, script: ModuleType, html: str) -> None:
        assert script.visible_markup(html) == []


class TestTheSite:
    """Builds a page with the script as a hook and as an extension, like the real site."""

    def _build(self, folder: Path, source: Path, page: str) -> str:
        from mkdocs.commands.build import build
        from mkdocs.config import load_config

        (folder / "docs").mkdir()
        (folder / "docs" / "index.md").write_text(page, encoding="utf-8")
        handler = {
            "paths": [str(source)],
            "options": {"show_source": True, "extensions": [str(_SCRIPT)]},
        }
        config_file = folder / "mkdocs.yml"
        config_file.write_text("site_name: shop\n", encoding="utf-8")
        build(
            load_config(
                str(config_file),
                theme="mkdocs",
                hooks=[str(_SCRIPT)],
                plugins=[{"mkdocstrings": {"handlers": {"python": handler}}}],
            )
        )
        return (folder / "site" / "index.html").read_text(encoding="utf-8")

    def test_names_link_to_the_public_entry(
        self, tmp_path: Path, source: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="mkdocs"):
            html = self._build(tmp_path, source, "::: shop.Box\n")

        assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
        links = dict(
            reversed(link)
            for link in re.findall(
                r'<a class="autorefs[^>]*href="([^"]+)"><code>(\w+)</code>', html
            )
        )
        # Box is defined in shop.tools, and its entry is called shop.Box.
        assert links == {"open": "#shop.Box.open", "Box": "#shop.Box"}
        assert re.search(r"<span[^>]*><code>Shelf</code></span>", html)

    @pytest.mark.parametrize(
        ("docstring", "shown"),
        [
            ("See :ref:`glossary`.", ":ref:glossary"),
            ("See :py:class:`Box`.", ":class:Box"),
            ("Fails.\n\n    Raises:\n        :class:`Box`: Always.", "autoref"),
            ("Fails.\n\n    Raises:\n        :class:`ValueError`: Always.", "`ValueError`"),
        ],
    )
    def test_markup_that_is_left_is_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, docstring: str, shown: str
    ) -> None:
        source = tmp_path / "source"
        source.mkdir()
        module = f'class Box:\n    """A box."""\n\n\ndef run() -> None:\n    """{docstring}"""\n'
        (source / "shed.py").write_text(module, encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="mkdocs"):
            self._build(tmp_path, source, "::: shed.run\n")

        (record,) = (record for record in caplog.records if record.levelno >= logging.WARNING)
        # --strict counts the warnings of mkdocs' own logger and its children.
        assert record.name.startswith("mkdocs.")
        assert "index.md shows Sphinx markup" in record.getMessage()
        assert shown in record.getMessage()


def test_mkdocs_loads_the_script_as_hook_and_extension() -> None:
    config = (_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert config.count("- .github/scripts/docstring_markup.py\n") == 2
