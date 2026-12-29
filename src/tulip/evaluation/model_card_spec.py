"""The part of a model card that no artifact records: purpose, limits, and licence.

A saved model knows its parameters and its classes, but not what it is for, what
it was trained on, or who may use it. The author writes that in a YAML file, and
:class:`ModelCardSpec` reads it for :func:`tulip.evaluation.model_card` and for
the README that ``tulip registry push`` publishes.

A card on disk may leave fields blank, and says so. A published one may not:
:meth:`ModelCardSpec.require_publishable` refuses a spec without a licence, with
a blank section, or with ``TODO`` text left in it.

A dialect hints at where a person comes from. So :data:`PROFILING_NOTICE` and
:data:`ETHICS_NOTICE` are part of every card, and the spec's own text is added
after them. It cannot replace them, and it cannot hide them either: raw HTML and
a code block left open, which would swallow the text that follows, are refused.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pydantic import ConfigDict, field_validator, model_validator

from tulip.core.exceptions import ConfigurationError
from tulip.evaluation._prose_spec import ProseSpec, has_placeholder, load_prose_spec

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["ETHICS_NOTICE", "PROFILING_NOTICE", "ModelCardSpec", "load_model_card_spec"]

#: Opens the out-of-scope section of every model card.
PROFILING_NOTICE = (
    "Do not use this model to identify, track or profile people, or to make or support a "
    "decision about a person, for example in hiring, policing, border control, housing or "
    "credit."
)
#: Opens the ethics section of every model card.
ETHICS_NOTICE = (
    "A dialect can hint at where a person comes from, and so at their background. A "
    "prediction is a guess about one text or recording. It is not a fact about the person "
    "behind it, and it can be wrong more often for some groups than for others. Tell people "
    "when you analyse their speech or writing, and do not use the result to work out who "
    "they are or where they are from."
)

#: The licence that needs a name and a link, because the Hub has no id for it.
_CUSTOM_LICENSE = "other"
#: What counts as not stating a licence. ``unknown`` is a Hub id, but it grants nothing.
_NO_LICENSE = frozenset({"", "unknown"})
#: The shape of a Hub licence id. The Hub itself holds the list and checks it.
_LICENSE_ID = re.compile(r"[a-z0-9][a-z0-9.+-]*")
#: A Hub dataset id. A corpus name such as ``dgp`` has no owner, so it is refused.
_DATASET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_HTTPS_LINK = re.compile(r"https://[^\s<>()]+")
#: An HTML tag or comment. A web link in angle brackets is not one.
_HTML = re.compile(r"<!--|</?[A-Za-z][A-Za-z0-9-]*(?=[\s/>])")
#: A line that opens or closes a Markdown code block, and what follows the fence.
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
#: The sections a published card must fill.
_PUBLISHED_SECTIONS = ("intended_use", "training_data", "evaluation_data", "limitations")


def _leaves_code_block_open(text: str) -> bool:
    """Whether ``text`` opens a Markdown code block and never closes it."""
    fence = ""
    for line in text.split("\n"):
        match = _FENCE.fullmatch(line)
        if match is None:
            continue
        marker, rest = match.groups()
        if not fence:
            # Backticks after a backtick fence make the line inline code instead.
            if marker[0] == "~" or "`" not in rest:
                fence = marker
        elif marker.startswith(fence) and not rest.strip():
            fence = ""
    return bool(fence)


class ModelCardSpec(ProseSpec):
    """The hand-written fields of a model card (all optional until it is published).

    ``license`` is a Hugging Face Hub licence id, such as ``apache-2.0``, or
    ``other`` together with ``license_name`` and ``license_link``. ``datasets``
    lists Hub dataset ids (``owner/name``). A corpus that is not on the Hub
    belongs in ``training_data``.
    """

    # A misspelt key ("licence") must not pass as a field left blank.
    model_config = ConfigDict(extra="forbid")

    license: str = ""
    license_name: str = ""
    license_link: str = ""
    datasets: tuple[str, ...] = ()
    intended_use: str = ""
    out_of_scope_uses: str = ""
    training_data: str = ""
    evaluation_data: str = ""
    limitations: str = ""
    ethical_considerations: str = ""

    @field_validator("license")
    @classmethod
    def _license_is_a_hub_id(cls, value: str) -> str:
        """Lowercase the licence to the Hub's form, and refuse text that is not an id."""
        if has_placeholder(value):
            return value
        license_id = value.strip().lower()
        if license_id and not _LICENSE_ID.fullmatch(license_id):
            raise ValueError(
                f"{value!r} is not a Hub licence id such as apache-2.0 or cc-by-4.0; for a "
                "licence the Hub does not list, use other with license_name and license_link"
            )
        return license_id

    @field_validator(
        "license_name",
        "intended_use",
        "out_of_scope_uses",
        "training_data",
        "evaluation_data",
        "limitations",
        "ethical_considerations",
    )
    @classmethod
    def _text_cannot_hide_what_follows(cls, value: str) -> str:
        """Refuse Markdown that would hide the notices printed after it."""
        if html := _HTML.search(value):
            raise ValueError(
                f"raw HTML ({html.group()!r}) could hide the warnings on the card; "
                "write it in plain Markdown"
            )
        if _leaves_code_block_open(value):
            raise ValueError("a code block is never closed; end it with a line like its first")
        return value

    @field_validator("license_name")
    @classmethod
    def _license_name_is_one_line(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("license_link")
    @classmethod
    def _license_link_is_https(cls, value: str) -> str:
        """Require a web link: a push deletes a LICENSE file added to the repository."""
        link = value.strip()
        if link and not has_placeholder(link) and not _HTTPS_LINK.fullmatch(link):
            raise ValueError(f"{value!r} is not an https:// link to the licence text")
        return link

    @field_validator("datasets")
    @classmethod
    def _datasets_are_hub_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for dataset in value:
            if not has_placeholder(dataset) and not _DATASET_ID.fullmatch(dataset):
                raise ValueError(
                    f"{dataset!r} is not a Hub dataset id (owner/name); describe a corpus that "
                    "is not on the Hub in training_data"
                )
        return value

    @model_validator(mode="after")
    def _custom_license_is_complete(self) -> ModelCardSpec:
        """``other`` needs both a name and a link, and only ``other`` takes them."""
        if has_placeholder(self.license):
            return self
        if self.license == _CUSTOM_LICENSE:
            if not (self.license_name and self.license_link):
                raise ValueError("license: other needs both license_name and license_link")
        elif self.license_name or self.license_link:
            raise ValueError("license_name and license_link only go with license: other")
        return self

    @property
    def states_license(self) -> bool:
        """Whether the spec names a licence. ``unknown`` does not count as one."""
        return self.license not in _NO_LICENSE

    def license_text(self) -> str:
        """The licence as a card shows it."""
        if not self.states_license:
            return "Not stated"
        if self.license == _CUSTOM_LICENSE:
            return f"[{self.license_name}]({self.license_link})"
        return self.license

    def license_metadata(self) -> dict[str, str]:
        """The licence keys of the Hub front matter (empty when none is stated)."""
        if not self.states_license:
            return {}
        if self.license == _CUSTOM_LICENSE:
            return {
                "license": self.license,
                "license_name": self.license_name,
                "license_link": self.license_link,
            }
        return {"license": self.license}

    def require_publishable(self) -> None:
        """Refuse to publish a card without a licence or with unwritten sections.

        Raises:
            ConfigurationError: listing everything that is missing and how to fix it.
        """
        problems = []
        if not self.states_license:
            problems.append(
                "set license to the licence the model is published under (a Hub licence id "
                "such as apache-2.0, or other with license_name and license_link)"
            )
        if unfilled := self.placeholder_fields():
            problems.append(f"replace the TODO placeholders in: {', '.join(unfilled)}")
        blank = [name for name in _PUBLISHED_SECTIONS if not getattr(self, name).strip()]
        if blank:
            problems.append(f"write the blank sections: {', '.join(blank)}")
        if problems:
            raise ConfigurationError(
                f"the model-card spec is not ready to publish: {'; '.join(problems)}"
            )


def load_model_card_spec(path: Path | str) -> ModelCardSpec:
    """Load a :class:`ModelCardSpec` from a YAML file (an empty file is valid).

    Raises:
        ConfigurationError: if the file cannot be read, has an unknown key, or a
            field does not have the form the Hub needs.
    """
    return load_prose_spec(path, ModelCardSpec, what="model-card")
