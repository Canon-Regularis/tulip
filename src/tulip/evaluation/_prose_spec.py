"""What the documents with hand-written prose share: a datasheet and a model card.

Both read a YAML spec whose fields only the author can fill, and both must not
publish a field that still holds a ``TODO`` marker. So the spec base class, the
loader, the refusal, and the draft banner live here, and
:mod:`tulip.evaluation.datasheet` and :mod:`tulip.evaluation.model_card_spec`
only declare their fields.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from tulip.core.exceptions import ConfigurationError

__all__ = [
    "DRAFT_MARKER",
    "ProseSpec",
    "draft_banner",
    "has_placeholder",
    "is_draft",
    "load_prose_spec",
    "prose_section",
]

_UNDOCUMENTED = "_Not documented._"
#: The marker the shipped specs put in fields only the author can fill.
#: Case-sensitive, so ordinary prose ("a todo list") is not mistaken for one, and
#: bounded by letters and digits only, so Markdown emphasis (``_TODO_``) still counts.
_PLACEHOLDER = re.compile(r"(?<![A-Za-z0-9])TODO(?![A-Za-z0-9])")
#: How a document rendered with placeholders opens, so a later step can spot one.
DRAFT_MARKER = "> **Draft.**"


def has_placeholder(value: object) -> bool:
    """Whether ``value``, or any item of a tuple, still holds a ``TODO`` marker."""
    # Item by item: a tuple's own text escapes a line break as "\n", and the "n"
    # in front of a TODO would hide it.
    items = value if isinstance(value, tuple) else (value,)
    return any(_PLACEHOLDER.search(str(item)) for item in items)


class ProseSpec(BaseModel):
    """A frozen YAML spec of prose fields that may still hold ``TODO`` markers."""

    model_config = ConfigDict(frozen=True)

    def placeholder_fields(self) -> tuple[str, ...]:
        """Name the fields whose text still holds a ``TODO`` marker, in field order."""
        return tuple(
            name for name in type(self).model_fields if has_placeholder(getattr(self, name))
        )


SpecT = TypeVar("SpecT", bound=ProseSpec)


def load_prose_spec(path: Path | str, spec_type: type[SpecT], *, what: str) -> SpecT:
    """Load a ``spec_type`` from a YAML file (an empty file is valid).

    Raises:
        ConfigurationError: if the file cannot be read, is not a mapping, or
            does not fit the spec. ``what`` names the document in the message.
    """
    from tulip.utils.io import read_yaml

    try:
        raw = read_yaml(Path(path))
    except Exception as exc:  # missing / unparsable
        raise ConfigurationError(f"could not read {what} spec {path}: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigurationError(f"{what} spec {path} must be a YAML mapping")
    try:
        return spec_type.model_validate(raw)
    except ValidationError as exc:
        fields = ", ".join(spec_type.model_fields)
        raise ConfigurationError(
            f"invalid {what} spec {path}: {exc}\nThe fields of this spec are: {fields}"
        ) from exc


def draft_banner(spec: ProseSpec, *, what: str, allow_placeholders: bool) -> str | None:
    """The notice that opens a draft, or ``None`` when every field is filled.

    Raises:
        ConfigurationError: if a field still holds a ``TODO`` placeholder and
            ``allow_placeholders`` is false. The message lists every such field.
    """
    unfilled = ", ".join(spec.placeholder_fields())
    if not unfilled:
        return None
    if not allow_placeholders:
        raise ConfigurationError(
            f"the {what} spec still has TODO placeholders in: {unfilled}; "
            "fill them in, or pass --allow-placeholders (allow_placeholders=True) to "
            "render a marked draft"
        )
    return (
        f"{DRAFT_MARKER} These spec fields still hold placeholder text: {unfilled}. "
        "Fill them in and render again before publishing."
    )


def is_draft(markdown: str) -> bool:
    """Whether a rendered document carries the draft banner of unfilled placeholders."""
    return any(line.startswith(DRAFT_MARKER) for line in markdown.split("\n"))


def prose_section(heading: str, *paragraphs: str) -> str:
    """A prose section, or an explicit not-documented note when every field is blank."""
    body = "\n\n".join(paragraph.strip() for paragraph in paragraphs if paragraph.strip())
    return f"## {heading}\n\n{body or _UNDOCUMENTED}"
