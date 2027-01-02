"""How the docs site shows the "Returns" and "Yields" sections of the docstrings.

These tests read the docstrings like the docs build does, with the settings in
``mkdocs.yml``. They need Griffe, which comes with the ``docs`` extra.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

griffe = pytest.importorskip("griffe")

if TYPE_CHECKING:
    from collections.abc import Iterator

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]


def _handler() -> dict[str, Any]:
    """The settings in ``mkdocs.yml`` for reading Python code."""
    config = yaml.safe_load((_ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    (plugin,) = (entry for entry in config["plugins"] if "mkdocstrings" in entry)
    handler: dict[str, Any] = plugin["mkdocstrings"]["handlers"]["python"]
    return handler


def _objects(obj: griffe.Object) -> Iterator[griffe.Object]:
    """Yield an object and everything defined inside it, without what it imports."""
    yield obj
    for member in obj.members.values():
        if isinstance(member, griffe.Object):
            yield from _objects(member)


@pytest.fixture(scope="module")
def sections() -> list[tuple[griffe.Object, griffe.DocstringSection]]:
    """Every "Returns" and "Yields" section in tulip, with the object it describes."""
    handler = _handler()
    options = handler["options"]
    package = griffe.load(
        "tulip",
        search_paths=[_ROOT / path for path in handler["paths"]],
        extensions=griffe.load_extensions(*(str(_ROOT / path) for path in options["extensions"])),
    )
    wanted = {griffe.DocstringSectionKind.returns, griffe.DocstringSectionKind.yields}
    return [
        (obj, section)
        for obj in _objects(package)
        if obj.docstring
        for section in obj.docstring.parse(
            options["docstring_style"], **options.get("docstring_options", {})
        )
        if section.kind in wanted
    ]


def test_each_text_is_one_entry(
    sections: list[tuple[griffe.Object, griffe.DocstringSection]],
) -> None:
    assert len(sections) > 100, "found too few sections; this check would prove little"
    split = [obj.path for obj, section in sections if len(section.value) != 1]
    assert not split, f"the site shows each line of these texts as a separate value: {split}"


def test_no_word_of_a_text_is_taken_for_a_name(
    sections: list[tuple[griffe.Object, griffe.DocstringSection]],
) -> None:
    named = {
        obj.path: entry.name for obj, section in sections for entry in section.value if entry.name
    }
    assert not named, f"do not start these texts with one word and a colon: {named}"


def test_the_type_is_the_one_in_the_signature(
    sections: list[tuple[griffe.Object, griffe.DocstringSection]],
) -> None:
    wrong = {
        obj.path: str(entry.annotation)
        for obj, section in sections
        if section.kind is griffe.DocstringSectionKind.returns
        for entry in section.value
        if str(entry.annotation) != str(obj.annotation)
    }
    assert not wrong, f"the site shows another type than the signature: {wrong}"
