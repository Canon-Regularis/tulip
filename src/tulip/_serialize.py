"""Deterministic JSON serialisation shared across subsystems.

Several subsystems must write JSON that is *byte-identical* when the content is
identical: the leaderboard provenance, prediction dumps, significance and
selective reports, split locks, model sidecars, and the model registry index.
"Deterministic" means sorted keys at every level, a trailing newline, UTF-8, and
no timestamps, so re-serialising the same object reproduces the same bytes and a
committed or content-addressed artifact stays diff-friendly and hashable.

This lives at the package root, not in ``utils`` (frozen) or ``evaluation``
(which ``data`` and ``models`` must not import), so every layer can share the one
writer without a dependency cycle. It imports nothing from ``tulip``.

Files are written atomically: the text goes to a temporary file in the same
folder, which is then renamed over the destination. A crash or a full disk mid
write leaves the previous file whole instead of a truncated one, which matters
most for the registry index, where a cut-short write would lose every entry.
Only a destination that cannot be replaced (a device, or a folder that refuses
the temporary file or the rename) is written in place, as before.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import secrets
import stat
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    from pydantic import BaseModel

__all__ = [
    "HOLD_DELAYS",
    "atomic_write_text",
    "format_metric",
    "markdown_table",
    "nest_markdown",
    "retry_while_held",
    "round_floats",
    "save_report",
    "sorted_json_text",
    "tulip_version",
    "write_markdown",
    "write_sorted_json",
]


def format_metric(value: float | None, digits: int = 4) -> str:
    """Format a metric value for display, rendering ``None`` as ``"n/a"``.

    A pure formatting helper with no evaluation dependency, so it lives at the
    package root beside the shared writers rather than in ``evaluation``: the
    data and CLI layers render tables too and must not import ``evaluation``.

    Args:
        value: The metric value, or ``None`` when the metric is unavailable
            (e.g. ROC AUC without probability estimates).
        digits: Number of decimal places.

    Returns:
        The formatted string.
    """
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a GitHub-flavoured markdown table.

    The first column is left-aligned (names), remaining columns right-aligned
    (numbers), which keeps metric tables readable in rendered READMEs. Kept
    dependency-free so it never requires ``tabulate`` or any optional package.

    Args:
        headers: Column header cells.
        rows: Row cells; every row must have ``len(headers)`` entries.

    Returns:
        The markdown table as a single string (no trailing newline).
    """
    separators = [":---" if index == 0 else "---:" for index in range(len(headers))]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separators) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def round_floats(payload: Any, digits: int) -> Any:
    """Recursively round every float in a JSON-native payload to ``digits`` places.

    Used before serialising a report so re-runs are byte-identical under trivial
    floating-point noise. Booleans pass through unchanged (a ``bool`` is not a
    ``float``, so this is explicit rather than load-bearing).
    """
    if isinstance(payload, bool):
        return payload
    if isinstance(payload, float):
        return round(payload, digits)
    if isinstance(payload, dict):
        return {key: round_floats(value, digits) for key, value in payload.items()}
    if isinstance(payload, list):
        return [round_floats(item, digits) for item in payload]
    return payload


def sorted_json_text(payload: Any, *, default: Callable[[Any], Any] | None = None) -> str:
    """Serialise ``payload`` to deterministic JSON text (sorted keys, no newline).

    Args:
        payload: Any JSON-serialisable object.
        default: Optional fallback for values ``json`` cannot serialise natively
            (e.g. numpy scalars, ``Path``); ``None`` lets such values raise.

    Returns:
        The JSON string (two-space indented, sorted keys), without a trailing
        newline; callers that write to a file add one via
        :func:`write_sorted_json`.
    """
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=default)


_T = TypeVar("_T")

#: Pauses between attempts at a rename or delete that fails with
#: ``PermissionError``. On Windows a file can be held for a moment, by another
#: program that has it open or by a virus scanner reading a file just written,
#: and it can then be neither replaced nor removed.
HOLD_DELAYS: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4)


def retry_while_held(action: Callable[[], _T]) -> _T:
    """Run ``action``, retrying briefly while it raises ``PermissionError``.

    Each attempt waits the next pause in :data:`HOLD_DELAYS` first. The last
    attempt's error propagates, so a lasting refusal still fails.
    """
    for delay in HOLD_DELAYS[:-1]:
        time.sleep(delay)
        try:
            return action()
        except PermissionError:
            continue
    time.sleep(HOLD_DELAYS[-1])
    return action()


def atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` (UTF-8, ``\\n`` line endings) in one step.

    The text is written and flushed to disk in a temporary file beside the
    destination, then renamed over it. Readers see either the old file or the
    new one, never a partial write, and a failure at any point leaves the old
    file untouched and no temporary file behind. The fallbacks below are the
    exception.

    Otherwise it behaves like writing the file in place: an existing file keeps
    its mode, a new one gets the usual default (``0o666`` less the umask), a
    symlink is written through to its target, and a read-only file is refused.
    A rename that Windows refuses while the file is briefly held is retried.

    Where a file cannot be replaced, it is written in place, as a plain write
    would, without that guarantee: a device or pipe such as ``/dev/null``,
    ``NUL`` or ``/dev/stdout``, a folder that refuses the user a new file beside
    it, and a rename still refused after the retries. Any other failure, such as
    a full disk, is raised and the old file is kept.

    Args:
        path: Destination file; parent directories are created.
        text: The full file content, written exactly as given.

    Raises:
        PermissionError: if the destination exists and is read-only.
    """
    if path.exists() and not path.is_file():
        _write_in_place(path, text)  # a device or pipe cannot be replaced
        return
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, "refusing to replace a read-only file", str(target))
    try:
        temp = _new_temp_file(target.parent)
    except PermissionError:
        _write_in_place(path, text)  # the folder takes no new files
        return
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if target.exists():
            temp.chmod(stat.S_IMODE(target.stat().st_mode))
        try:
            retry_while_held(lambda: temp.replace(target))
        except PermissionError:
            # Still held, or a folder (such as a shared sticky one) that lets
            # the user write the file but not rename over it.
            _remove_temp(temp)
            _write_in_place(path, text)
    except BaseException:
        _remove_temp(temp)
        raise


def _write_in_place(path: Path, text: str) -> None:
    """Write ``text`` straight into ``path``, as a plain write would."""
    path.write_text(text, encoding="utf-8", newline="\n")


def _remove_temp(temp: Path) -> None:
    """Delete a temporary file without raising, so the first error propagates.

    The file may carry the destination's mode, and Windows will not delete a
    read-only file, so the write bit is restored first. A file briefly held
    (by a virus scanner, say) is retried like a rename.
    """

    def remove() -> None:
        temp.chmod(stat.S_IREAD | stat.S_IWRITE)
        temp.unlink()

    with contextlib.suppress(OSError):
        retry_while_held(remove)


def _new_temp_file(folder: Path) -> Path:
    """Create an empty temporary file with a fresh name in ``folder``.

    Not ``tempfile.mkstemp``, which always creates the file owner-only
    (``0o600``) and would then replace a readable file: ``touch`` gives it the
    usual default mode instead, and ``exist_ok=False`` refuses a name already
    taken. The name is short (13 characters) so the temporary path is not longer
    than a typical destination and stays within path length limits.
    """
    while True:
        temp = folder / f".{secrets.token_hex(4)}.tmp"
        try:
            temp.touch(exist_ok=False)
        except FileExistsError:
            continue  # another writer holds this name; never touch its file
        return temp


def write_sorted_json(
    path: Path, payload: Any, *, default: Callable[[Any], Any] | None = None
) -> None:
    """Write ``payload`` to ``path`` as deterministic JSON with a trailing newline.

    Sorted keys and no timestamps make re-serialising identical content
    byte-identical, which is what keeps a committed or content-addressed artifact
    regenerable and diffable.

    Args:
        path: Destination file, replaced atomically; parent directories are
            created.
        payload: Any JSON-serialisable object.
        default: Optional fallback for non-native values (see
            :func:`sorted_json_text`).
    """
    atomic_write_text(path, sorted_json_text(payload, default=default) + "\n")


def write_markdown(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` as UTF-8 markdown with one trailing newline.

    The trailing newline and fixed ``\\n`` line ending keep a committed report
    byte-identical when the content is identical, matching
    :func:`write_sorted_json`.

    Args:
        path: Destination file; parent directories are created.
        text: The markdown body, without a trailing newline.
    """
    atomic_write_text(path, text + "\n")


def save_report(model: BaseModel, path: Path | str, *, digits: int | None = None) -> None:
    """Write a pydantic report as deterministic JSON, optionally rounding floats.

    The one ``save()`` body every rigor report shares: dump the model to
    JSON-native values, round its floats to ``digits`` so re-runs are byte
    identical (skip when ``digits`` is ``None``), and write sorted-key JSON.
    Reports call this instead of repeating the three lines, which also keeps the
    byte-stability discipline in one place. A plain function, not a mixin, so it
    never touches a frozen model's MRO.

    Args:
        model: Any pydantic model exposing ``model_dump(mode="json")``.
        path: Destination file; parent directories are created.
        digits: Decimal places every float is rounded to for byte-stability, or
            ``None`` to write the dump unrounded.
    """
    payload = model.model_dump(mode="json")
    if digits is not None:
        payload = round_floats(payload, digits)
    write_sorted_json(Path(path), payload)


def tulip_version() -> str:
    """Return the installed tulip version, or ``"unknown"`` outside an install.

    The import is deferred so this module keeps importing nothing from ``tulip``
    at module load.
    """
    import tulip

    return getattr(tulip, "__version__", "unknown")


#: An ATX heading as Python-Markdown reads one: one to six hashes at the start of
#: a line (up to three spaces of indent allowed), with or without a space after.
_ATX_HEADING = re.compile(r"^( {0,3})(#{1,6})(?!#)")

#: A setext underline: a line of only ``=`` (level 1) or only ``-`` (level 2).
_SETEXT_UNDERLINE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")

#: The opening line of a fenced code block, and whatever follows the fence.
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def nest_markdown(markdown: str, level: int) -> str:
    """Shift a document's headings so its shallowest one sits at ``level``.

    Used to embed one complete markdown document under a section of another:
    the headings keep their depths relative to each other, and none goes past
    ``######``. Setext headings (a line underlined with ``=`` or ``-``) are
    rewritten as ``#`` headings first, so they shift too. Lines inside fenced
    code blocks are never headings and are left as they are. Lines are split on
    ``\n`` only, so other line-break characters inside text are kept. A
    document with no headings comes back unchanged.

    Args:
        markdown: The document to embed.
        level: The heading level its shallowest heading should land at.

    Returns:
        The document with every heading shifted by the same amount.
    """
    lines = _setext_as_atx(markdown.split("\n"))
    code = _code_lines(lines)
    depths = [
        len(match.group(2))
        for line, in_code in zip(lines, code, strict=True)
        if not in_code and (match := _ATX_HEADING.match(line))
    ]
    if not depths:
        return markdown
    shift = level - min(depths)
    nested = []
    for line, in_code in zip(lines, code, strict=True):
        match = None if in_code else _ATX_HEADING.match(line)
        if match:
            depth = max(1, min(6, len(match.group(2)) + shift))
            line = f"{match.group(1)}{'#' * depth}{line[match.end() :]}"
        nested.append(line)
    return "\n".join(nested)


def _code_lines(lines: list[str]) -> list[bool]:
    """Which lines belong to a fenced code block, its fence lines included.

    A block closes only on a fence of the same character that is at least as
    long as the one that opened it, with nothing after it. A backtick "fence"
    whose info string holds a backtick is inline code, not a fence.
    """
    inside: list[bool] = []
    fence: tuple[str, int] | None = None
    for line in lines:
        if fence is None:
            opened = _FENCE_OPEN.match(line)
            if opened and not (opened.group(1)[0] == "`" and "`" in opened.group(2)):
                fence = (opened.group(1)[0], len(opened.group(1)))
                inside.append(True)
            else:
                inside.append(False)
            continue
        inside.append(True)
        char, length = fence
        stripped = line.strip()
        if (
            len(stripped) >= length
            and set(stripped) == {char}
            and len(line) - len(line.lstrip(" ")) <= 3
        ):
            fence = None
    return inside


def _setext_as_atx(lines: list[str]) -> list[str]:
    """Rewrite each setext heading as the ``#`` heading it renders as."""
    code = _code_lines(lines)
    rewritten: list[str] = []
    for index, line in enumerate(lines):
        underline = None if code[index] else _SETEXT_UNDERLINE.match(line)
        previous = rewritten[-1] if rewritten else ""
        if underline and index > 0 and not code[index - 1] and _is_paragraph_text(previous):
            depth = 1 if underline.group(1)[0] == "=" else 2
            rewritten[-1] = f"{'#' * depth} {previous.strip()}"
            continue
        rewritten.append(line)
    return rewritten


def _is_paragraph_text(line: str) -> bool:
    """Whether ``line`` is plain paragraph text a setext underline could head."""
    stripped = line.strip()
    return bool(stripped) and not (
        _ATX_HEADING.match(line)
        or stripped.startswith(("|", ">", "- ", "* ", "+ "))
        or re.match(r"\d+[.)] ", stripped)
    )
