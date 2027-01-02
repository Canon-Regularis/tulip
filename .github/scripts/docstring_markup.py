"""Show the Sphinx markup in docstrings as links and code on the docs site.

The docstrings name other objects the Sphinx way, as in ``:class:`TextCleaner```, and
the site reads them as Markdown, which has no such markup. ``mkdocs.yml`` loads this
file twice:

* as a Griffe extension, which converts the markup before mkdocstrings renders it;
* as a build hook, which warns about markup that is still visible on a finished page.
  ``mkdocs build --strict`` turns the warning into a failure.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

import griffe

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mkdocs.structure.pages import Page

# A child of mkdocs' own logger, because --strict counts only those warnings.
_logger = logging.getLogger("mkdocs.hooks.docstring_markup")

#: Text in double backticks, which stays as it is, or a role such as ``:func:`name```.
_CODE_OR_ROLE = re.compile(
    r"(?P<code>``.+?``(?!`))|(?<!\w):(?:class|func|meth|mod|data|attr|exc):`(?P<target>~?[\w.]+)`",
    re.DOTALL,
)

#: The ``::`` that announces a code block. Markdown needs only the indentation.
_BLOCK_MARKER = re.compile(r"(?<=\S)::[ \t]*$", re.MULTILINE)

#: Markup that is still visible in the HTML of a page. Roles in code blocks do not match,
#: because there the backtick is still a backtick.
_LEFT_IN_PAGE = re.compile(
    # A role. It can lose its first colon, because a "Returns" section reads the text
    # before a colon as the name of the result.
    r"(?::|<p>)[a-z]+:<code>.*?</code>"
    # The marker of a code block, at the end of a paragraph.
    r"|[^\s>]*::</p>"
    # A converted role where no Markdown is read, such as the error in "Raises:".
    r"|&lt;autoref .*?&gt;|<code>`[\w.]+`</code>",
    re.DOTALL,
)


class DocstringMarkup(griffe.Extension):
    """Converts the docstrings of a package once Griffe has read all of it."""

    def on_package(self, *, pkg: griffe.Module, **_: Any) -> None:
        for obj in _objects(pkg):
            if obj.docstring:
                obj.docstring.value = to_markdown(obj.docstring.value, obj)


def to_markdown(text: str, scope: griffe.Object) -> str:
    """Convert one docstring, looking names up from the object it belongs to."""

    def convert(match: re.Match[str]) -> str:
        return match["code"] or _reference(match["target"], scope)

    return _BLOCK_MARKER.sub(":", _CODE_OR_ROLE.sub(convert, text))


def on_page_content(html: str, *, page: Page, **_: Any) -> None:
    """Warn about Sphinx markup on a finished page (mkdocs calls this for each one)."""
    found = visible_markup(html)
    if found:
        _logger.warning(
            "%s shows Sphinx markup: %s. See 'Naming other code in docstrings' in "
            "docs/development.md.",
            page.file.src_uri,
            ", ".join(found),
        )


def visible_markup(html: str) -> list[str]:
    """Return every piece of Sphinx markup that a reader of this page would see."""
    return [re.sub(r"<[^>]+>", "", match[0]).strip() for match in _LEFT_IN_PAGE.finditer(html)]


def _objects(obj: griffe.Object) -> Iterator[griffe.Object]:
    """Yield an object and everything defined inside it, without what it imports."""
    yield obj
    for member in obj.members.values():
        if isinstance(member, griffe.Object):
            yield from _objects(member)


def _reference(target: str, scope: griffe.Object) -> str:
    """Return the Markdown for one name: a link if it has an entry, else plain code."""
    path = target.removeprefix("~")
    label = path.rpartition(".")[2] if target.startswith("~") else path
    identifier = _full_path(path, scope)
    if identifier is None:
        return f"`{label}`"
    # An optional reference to something without an entry is not an error.
    return f'<autoref identifier="{identifier}" optional>`{label}`</autoref>'


def _full_path(path: str, scope: griffe.Object) -> str | None:
    """Return the full path of a name used in ``scope``, or ``None`` if it is unknown."""
    first, dot, rest = path.partition(".")
    if first == scope.package.name:
        return path
    try:
        return scope.resolve(first) + dot + rest
    except griffe.NameResolutionError:
        return None
