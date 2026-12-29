"""Render a report whose every number is read from a committed aggregate.

A technical report quotes many numbers, and a number typed by hand drifts from
the result it describes the moment a board is regenerated. This module renders a
Markdown template in which numbers are not typed at all. Each one is a marker that
names a committed file and a path inside it, and rendering reads the value from
that file. A number typed straight into the prose is refused, so every figure in
the rendered report traces to a committed aggregate.

The template uses three markers, each on one line:

* ``{{ num ALIAS/FILE :: PATH | FORMAT }}`` is one value from a committed JSON or
  YAML file. ``PATH`` is dotted keys; a list step is ``[i]`` (an index) or
  ``[key=value, ...]`` (the one element whose fields match, an error if none or
  several do). ``FORMAT`` is ``fN`` (N decimals), ``pctN`` (a percentage with N
  decimals), ``int``, or ``raw``; a missing value (``null`` or NaN) renders as
  ``n/a``.
* ``{{ include ALIAS/FILE.md level=N }}`` embeds a committed Markdown table (a
  leaderboard or a significance file) with its headings shifted to level ``N``
  (1 to 6).
* ``{{ lit TEXT }}`` marks a number that is a fact rather than a result, such as a
  year or a split ratio, so it is a visible, deliberate choice.

Code is shown as written: a marker inside a fenced block or an inline code span
is not resolved, so a template can show the syntax. Anything else in the prose
that opens with ``{{`` or closes with ``}}`` and is not a well formed marker is an
error, never silently left in the report.

``ALIAS`` names a directory declared in the template's front matter::

    ---
    sources:
      text_board: benchmarks/results/real-text-leaderboard
    ---

Declared directories must sit under ``benchmarks/``, where the committed
aggregates live, and a marker can only read a file inside its alias directory. A
rehearsal can point an alias somewhere else (the synthetic boards, say) by
passing an override.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml

from tulip._serialize import nest_markdown
from tulip.core.exceptions import DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = ["RenderedReport", "ReportReferenceError", "find_bare_numbers", "render_report"]

#: Where template-declared sources must live: the committed aggregates.
_COMMITTED_ROOT = "benchmarks"

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
# One line, no braces inside, and no brace touching either end: an unclosed
# marker cannot swallow the prose after it, and "{{{" is never half a marker.
_MARKER = re.compile(r"(?<!\{)\{\{\s*(num|include|lit)\b([^{}\n]*?)\}\}(?!\})")
_STRAY_BRACES = re.compile(r"\{\{|\}\}")
# A fence opener or closer: up to any indent (a fence may sit in a list item),
# then a run of three or more backticks or tildes, then the rest of the line.
_FENCE_LINE = re.compile(r"[ \t]*(`{3,}|~{3,})(.*?)\r?\n?")
_INLINE_CODE = re.compile(r"`[^`\n]*`")
# Code spans bind before comments, so a "<!--" shown in code opens nothing.
_CODE_OR_COMMENT = re.compile(r"`[^`\n]*`|<!--.*?-->", re.DOTALL)
_LINK_TARGET = re.compile(r"\]\([^)\s]*\)|<https?://[^>]*>|https?://\S+")
# Markdown structure that holds digits but quotes no result: an ordered list
# marker, a footnote label, and an HTML tag's attributes.
_STRUCTURE = re.compile(r"^\s*\d+[.)](?=\s)|\[\^[^\]]*\]|</?[A-Za-z][^>\n]*>")
# Underscores that open or close emphasis (_0.83_, __5%__). An underscore counts as
# part of a word, so left in place they would hide the number they surround. One
# inside a name (f1_macro_5), escaped (f1\_5), or after a brace (\mathrm{F}_1) stays.
_EMPHASIS = re.compile(r"(?<![\w\\}])_+(?=[^\s_])|(?<=[^\s_\\])_+(?!\w)")
_NUMBER = r"[-+\u2212]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:[eE][-+\u2212]?\d+)?"
_UNIT = r"(?:%|pp|ms|[kKmMbBx])"
# A standalone number: signed or not, in plain or scientific notation, with an
# optional percent, point, millisecond, or magnitude suffix (12k, 3x, 5pp). Not
# part of a word, path, or version: F1, BLAKE2b, wav2vec2, UTF-8, C++, and v0.1
# are names, while a bare 16-bit is a compound word rather than a result. A
# slash hides a number (a path, a ratio's tail) unless it follows a marker.
_BARE_NUMBER = re.compile(
    rf"(?:(?<=\x00/)|(?<![\w./+]))(?<!\w-){_NUMBER}(?:{_UNIT}(?![^\W\d_])|(?!\w|-[^\W\d]))"
)
_NUMERIC_CODE = re.compile(rf"`\s*{_NUMBER}{_UNIT}?\s*`")
_SEGMENT = re.compile(r"([^.\[\]]+)|\[([^\]]*)\]")
_INDEX = re.compile(r"-?\d+")
_FORMAT = re.compile(r"(f|pct)(\d)$")
_LEVEL = re.compile(r"level=([1-6])")


class ReportReferenceError(DataError):
    """A report marker that cannot be resolved, or a number typed by hand."""


@dataclass(frozen=True)
class RenderedReport:
    """A rendered report and the committed files its numbers came from.

    Attributes:
        markdown: The report, with every marker replaced.
        sources: ``(path, sha256)`` for each file a marker read, sorted by path.
    """

    markdown: str
    sources: tuple[tuple[str, str], ...]


def render_report(
    template: str,
    *,
    root: Path,
    overrides: Mapping[str, Path] | None = None,
) -> RenderedReport:
    """Render ``template``, reading every number from its declared sources.

    Args:
        template: The template text, front matter included.
        root: The directory that template-declared sources are relative to (the
            repository root).
        overrides: Alias to directory, replacing what the front matter declares;
            for a rehearsal against other boards. Overrides need not sit under
            ``benchmarks/``.

    Returns:
        The rendered Markdown (front matter removed, a provenance comment added
        first) and the source files it read.

    Raises:
        ReportReferenceError: if the front matter is malformed, a declared source
            leaves ``benchmarks/``, the prose holds a hand-typed number or a
            malformed marker, or any marker cannot be resolved. Every problem is
            listed at once.
    """
    declared, body = _split_front_matter(template)
    sources = {alias: (root / path) for alias, path in declared.items()}
    problems = [
        f"source {alias!r} ({path}) is not under {_COMMITTED_ROOT}/"
        for alias, path in declared.items()
        if not _is_inside(root / path, root / _COMMITTED_ROOT)
    ]
    for alias, path in (overrides or {}).items():
        if alias not in sources:
            problems.append(f"override names {alias!r}, which the template does not declare")
        sources[alias] = Path(path)
    problems += [
        f"hand-typed number {number!r} in: {line}" for number, line in find_bare_numbers(body)
    ]
    problems += [f"malformed marker in: {line}" for line in _malformed_markers(body)]

    used: dict[Path, str] = {}

    def replace(match: re.Match[str]) -> str:
        kind, argument = match.group(1), match.group(2).strip()
        try:
            if kind == "lit":
                return argument
            if kind == "num":
                return _resolve_number(argument, sources, used)
            return _resolve_include(argument, sources, used)
        except ReportReferenceError as exc:
            problems.append(f"{match.group(0)}: {exc}")
            return match.group(0)

    rendered = _render_prose(body, lambda text: _MARKER.sub(replace, text))
    if problems:
        raise ReportReferenceError("the report does not render:\n  " + "\n  ".join(problems))
    listed = tuple(sorted((_display(path, root), digest) for path, digest in used.items()))
    header = "<!-- Generated by `tulip card report`; every number is read from:\n"
    header += "".join(f"  {path} sha256:{digest}\n" for path, digest in listed)
    return RenderedReport(markdown=header + "-->\n\n" + rendered.lstrip("\n"), sources=listed)


def find_bare_numbers(markdown: str) -> list[tuple[str, str]]:
    """Every number typed into prose, outside markers, code, comments, and links.

    An inline code span holding only a number still counts: it reads as a number.

    Returns:
        ``(number, line)`` pairs, in document order.
    """
    found = []
    for line in _prose_lines(markdown):
        coded = [span for span in _INLINE_CODE.findall(line) if _NUMERIC_CODE.fullmatch(span)]
        found += [(span.strip("` "), line.strip()) for span in coded]
        prose = _without_code_and_markers(line)
        prose = _STRUCTURE.sub(" ", _LINK_TARGET.sub(" ", prose))
        prose = _EMPHASIS.sub("*", prose)  # the other spelling, which hides nothing
        found += [(match.group(0), line.strip()) for match in _BARE_NUMBER.finditer(prose)]
    return found


def _malformed_markers(markdown: str) -> list[str]:
    """Lines holding ``{{`` or ``}}`` that are not part of a well formed marker."""
    return [
        line.strip()
        for line in _prose_lines(markdown)
        if _STRAY_BRACES.search(_without_code_and_markers(line))
    ]


def _prose_lines(markdown: str) -> list[str]:
    """The lines a reader sees as prose: fenced blocks and comments removed."""
    text = "".join(_outside_fences(markdown, lambda part: part, keep_fences=False))
    text = _CODE_OR_COMMENT.sub(lambda m: m.group(0) if m.group(0)[0] == "`" else "", text)
    return text.splitlines()


def _without_code_and_markers(line: str) -> str:
    # A marker becomes a NUL, which the number pattern treats as a value: in
    # "P/R {{ ... }}/0.7" the hand-typed 0.7 is a second figure, not a path.
    return _MARKER.sub("\x00", _INLINE_CODE.sub(" ", line))


def _render_prose(text: str, transform: Callable[[str], str]) -> str:
    """Apply ``transform`` to the text outside fenced blocks and inline code."""

    def outside_inline_code(part: str) -> str:
        pieces, start = [], 0
        for code in _INLINE_CODE.finditer(part):
            pieces += [transform(part[start : code.start()]), code.group(0)]
            start = code.end()
        pieces.append(transform(part[start:]))
        return "".join(pieces)

    return "".join(_outside_fences(text, outside_inline_code, keep_fences=True))


def _outside_fences(text: str, transform: Callable[[str], str], *, keep_fences: bool) -> list[str]:
    """``text`` split at fenced code blocks, ``transform`` applied between them.

    A block opens on a line starting (after any indent) with three or more
    backticks or tildes, and closes on a line holding only a run of the same
    character at least as long. A backtick opener whose info string holds a
    backtick is inline code, not a fence. An unclosed block runs to the end.
    """
    pieces: list[str] = []
    outside_start, opener, fence_start, offset = 0, "", 0, 0
    for line in text.splitlines(keepends=True):
        fence = _FENCE_LINE.fullmatch(line)
        if not opener:
            if fence and not (fence.group(1)[0] == "`" and "`" in fence.group(2)):
                pieces.append(transform(text[outside_start:offset]))
                opener, fence_start = fence.group(1), offset
        elif (
            fence
            and fence.group(1)[0] == opener[0]
            and len(fence.group(1)) >= len(opener)
            and not fence.group(2).strip()
        ):
            end = offset + len(line)
            if keep_fences:
                pieces.append(text[fence_start:end])
            opener, outside_start = "", end
        offset += len(line)
    if opener:
        if keep_fences:
            pieces.append(text[fence_start:])
    else:
        pieces.append(transform(text[outside_start:]))
    return pieces


def _split_front_matter(template: str) -> tuple[dict[str, str], str]:
    text = template.removeprefix("﻿").replace("\r\n", "\n")
    match = _FRONT_MATTER.match(text)
    if match is None:
        raise ReportReferenceError("the template has no front matter declaring its sources")
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise ReportReferenceError(f"the front matter is not valid YAML: {exc}") from exc
    sources = meta.get("sources") if isinstance(meta, dict) else None
    if not isinstance(sources, dict) or not sources:
        raise ReportReferenceError("the front matter declares no `sources` mapping")
    return {str(alias): str(path) for alias, path in sources.items()}, text[match.end() :]


def _is_inside(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def _source_file(reference: str, sources: Mapping[str, Path]) -> Path:
    alias, _, relative = reference.partition("/")
    if alias not in sources:
        raise ReportReferenceError(f"unknown source alias {alias!r}")
    if not relative:
        raise ReportReferenceError("a reference names a source but no file in it")
    parts = PurePosixPath(relative)
    escapes = parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative
    path = sources[alias] / relative
    if escapes or not _is_inside(path, sources[alias]):
        raise ReportReferenceError(f"{relative!r} is not a file inside source {alias!r}")
    if not path.is_file():
        raise ReportReferenceError(f"{path} does not exist")
    return path


def _read(path: Path, used: dict[Path, str]) -> str:
    """The file's text, remembering its digest for the provenance header."""
    data = path.read_bytes()
    used[path.resolve()] = hashlib.sha256(data).hexdigest()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReportReferenceError(f"{path} is not UTF-8 text") from exc


def _resolve_number(argument: str, sources: Mapping[str, Path], used: dict[Path, str]) -> str:
    reference, _, rest = argument.partition("::")
    selector, _, fmt = rest.partition("|")
    if not selector.strip():
        raise ReportReferenceError("expected `ALIAS/FILE :: PATH | FORMAT`")
    path = _source_file(reference.strip(), sources)
    text = _read(path, used)
    try:
        data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    except (ValueError, yaml.YAMLError) as exc:
        raise ReportReferenceError(f"{path} does not parse: {exc}") from exc
    return _format(_select(data, selector.strip()), fmt.strip() or "raw")


def _resolve_include(argument: str, sources: Mapping[str, Path], used: dict[Path, str]) -> str:
    reference, _, option = argument.partition(" ")
    path = _source_file(reference.strip(), sources)
    if path.suffix != ".md":
        raise ReportReferenceError("include embeds Markdown files only")
    level_match = _LEVEL.fullmatch(option.strip())
    if level_match is None:
        raise ReportReferenceError("include needs `level=N`, with N from 1 to 6")
    return nest_markdown(_read(path, used), int(level_match.group(1))).rstrip("\n")


def _select(data: Any, selector: str) -> Any:
    current = data
    for match in _SEGMENT.finditer(selector):
        key, bracket = match.group(1), match.group(2)
        if key is not None:
            key = key.strip()
            if not isinstance(current, dict) or key not in current:
                raise ReportReferenceError(f"no key {key!r} at this point of {selector!r}")
            current = current[key]
        else:
            current = _pick(current, bracket.strip(), selector)
    return current


def _pick(items: Any, condition: str, selector: str) -> Any:
    if not isinstance(items, list):
        raise ReportReferenceError(f"[{condition}] needs a list in {selector!r}")
    if _INDEX.fullmatch(condition):
        index = int(condition)
        if not -len(items) <= index < len(items):
            raise ReportReferenceError(f"index {index} is out of range in {selector!r}")
        return items[index]
    wanted = {}
    for pair in condition.split(","):
        field, sep, value = pair.partition("=")
        if not sep:
            raise ReportReferenceError(f"[{condition}] is neither an index nor key=value pairs")
        wanted[field.strip()] = value.strip()
    matches = [
        item
        for item in items
        if isinstance(item, dict)
        and all(field in item and _matches(item[field], raw) for field, raw in wanted.items())
    ]
    if len(matches) != 1:
        raise ReportReferenceError(f"[{condition}] matches {len(matches)} elements, not one")
    return matches[0]


def _matches(actual: Any, raw: str) -> bool:
    """Whether a stored field equals the value a filter spells as ``raw``.

    A filter is text, so a stored value is compared the way it would be written:
    a string as itself, a boolean as ``true`` or ``false``, ``null`` as ``null``,
    and a number by value (``1`` matches ``1.0``).
    """
    if isinstance(actual, str):
        return actual == raw
    if isinstance(actual, bool):
        return raw.lower() == str(actual).lower()
    if actual is None:
        return raw == "null"
    if isinstance(actual, int | float):
        try:
            return actual == float(raw)
        except ValueError:
            return False
    return False


def _format(value: Any, fmt: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if fmt == "raw":
        return str(value)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ReportReferenceError(f"format {fmt!r} needs a number, got {value!r}")
    if isinstance(value, float) and math.isinf(value):
        raise ReportReferenceError(f"format {fmt!r} cannot show an infinite value")
    if fmt == "int":
        if isinstance(value, float) and not value.is_integer():
            raise ReportReferenceError(f"format 'int' needs a whole number, got {value!r}")
        return str(int(value))
    match = _FORMAT.match(fmt)
    if match is None:
        raise ReportReferenceError(f"unknown format {fmt!r} (use fN, pctN, int, or raw)")
    kind, digits = match.group(1), int(match.group(2))
    if kind == "pct":
        return f"{value * 100:.{digits}f}%"
    return f"{value:.{digits}f}"


def _display(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
