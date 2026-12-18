"""``tulip cite``: citation strings and a metadata-parity guard.

A citable benchmark carries its citation metadata in the repository, and that
metadata must not drift from the package. This module reads the committed
``CITATION.cff`` and renders it as BibTeX or APA, and it checks that the version
and the licence stated in ``CITATION.cff`` and ``.zenodo.json`` still match the
package's in ``pyproject.toml``, and that ``CHANGELOG.md`` dates that version on
the citation's release day.

``pyproject.toml`` is the single source of truth for both. The check reads all
three from committed files (not the installed metadata), so it is hermetic and
gives the same answer in CI as on a laptop. A drift is an error, because a
release that changes the package but forgets the citation files ships a wrong
citation.

Two more checks only make sense when a version is tagged, so they run only when
the release workflow asks for them. One refuses a ``CHANGELOG.md`` with entries
above the version's own section, normally under ``[Unreleased]``: the wheel
would ship those changes while the release notes, taken from the version's own
section, left them out. The other refuses a release dated on any day but the
tag's, so the citation and the notes name the day the version actually came out.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import tomllib
import yaml

from tulip.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from typing import Any

__all__ = [
    "check_changelog_parity",
    "check_license_parity",
    "check_release_date",
    "check_unreleased_empty",
    "check_version_parity",
    "format_apa",
    "format_bibtex",
    "load_citation",
    "project_license",
    "project_version",
    "render_citation",
]

_CHANGELOG_FILE = "CHANGELOG.md"
_CITATION_FILE = "CITATION.cff"
_ZENODO_FILE = ".zenodo.json"

# CHANGELOG structure. A "## " heading opens a section, deeper headings such as
# "### Added" group its entries, and "[name]: url" lines define links.
_SECTION = re.compile(r"^##(?!#)\s*(.*?)\s*$")
_SUBHEADING = re.compile(r"^#{3,6}\s+(.*?)\s*#*\s*$")
_LINK_REFERENCE = re.compile(r"^\[[^\]]*\]: ")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` to the directory holding ``pyproject.toml``.

    Args:
        start: Directory to search from; the working directory when omitted.

    Returns:
        The repository root.

    Raises:
        ConfigurationError: if no ``pyproject.toml`` is found in any parent.
    """
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise ConfigurationError("could not locate pyproject.toml above the working directory")


def _project_table(root: Path | None) -> dict[str, Any]:
    """Return the ``[project]`` table of ``pyproject.toml``, or an empty one."""
    root = root or find_repo_root()
    with (root / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    project = data.get("project", {})
    return project if isinstance(project, dict) else {}


def project_version(root: Path | None = None) -> str:
    """Read the canonical package version from ``pyproject.toml``.

    Raises:
        ConfigurationError: if the version is missing from ``[project]``.
    """
    version = _project_table(root).get("version")
    if not isinstance(version, str):
        raise ConfigurationError("pyproject.toml has no [project] version string")
    return version


def project_license(root: Path | None = None) -> str:
    """Read the canonical licence from ``pyproject.toml``.

    The licence must be an SPDX expression string such as ``"Apache-2.0"``. The
    older ``{ file = ... }`` table names no licence that the citation files
    could be compared with, so it is rejected.

    Raises:
        ConfigurationError: if ``[project]`` has no licence string.
    """
    license_ = _project_table(root).get("license")
    if not isinstance(license_, str) or not license_.strip():
        raise ConfigurationError(
            "pyproject.toml has no [project] license string; "
            'use an SPDX expression such as license = "Apache-2.0"'
        )
    return license_.strip()


def load_citation(root: Path | None = None) -> dict[str, Any]:
    """Parse ``CITATION.cff`` into a mapping.

    Raises:
        ConfigurationError: if the file is missing or is not a mapping.
    """
    root = root or find_repo_root()
    path = root / _CITATION_FILE
    if not path.is_file():
        raise ConfigurationError(f"no {_CITATION_FILE} at {root}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigurationError(f"{_CITATION_FILE} is not a mapping")
    return data


def check_version_parity(root: Path | None = None) -> list[str]:
    """Compare the citation files' versions against ``pyproject.toml``.

    Returns:
        A list of human-readable drift messages. Empty means every file agrees
        with the package version.
    """
    root = root or find_repo_root()
    canonical = project_version(root)
    drift: list[str] = []

    citation_version = load_citation(root).get("version")
    if str(citation_version) != canonical:
        drift.append(f"{_CITATION_FILE} version {citation_version!r} != pyproject {canonical!r}")

    zenodo = _load_zenodo(root)
    if zenodo is not None:
        zenodo_version = zenodo.get("version")
        if str(zenodo_version) != canonical:
            drift.append(f"{_ZENODO_FILE} version {zenodo_version!r} != pyproject {canonical!r}")

    return drift


def check_license_parity(root: Path | None = None) -> list[str]:
    """Compare the citation files' licences against ``pyproject.toml``.

    SPDX identifiers are case-insensitive, and Zenodo spells its own ids in
    lower case (``apache-2.0``), so case is ignored. A file that states no
    licence counts as drift, since its citation would then carry none.

    Returns:
        A list of human-readable drift messages. Empty means every file agrees
        with the package licence.
    """
    root = root or find_repo_root()
    canonical = project_license(root)
    stated = {_CITATION_FILE: load_citation(root).get("license")}
    zenodo = _load_zenodo(root)
    if zenodo is not None:
        stated[_ZENODO_FILE] = zenodo.get("license")
    return [
        f"{name} license {value!r} != pyproject {canonical!r}"
        for name, value in stated.items()
        if not isinstance(value, str) or value.strip().casefold() != canonical.casefold()
    ]


def check_changelog_parity(root: Path | None = None) -> list[str]:
    """Check that the CHANGELOG dates this version as CITATION.cff does.

    The release workflow takes the GitHub Release notes from the CHANGELOG
    section for the tagged version, so that section must exist and be dated. Its
    date must also be the citation's ``date-released``, or the citation names a
    different release day than the notes. A repository with no CHANGELOG has
    nothing to check.

    Returns:
        A list of human-readable drift messages. Empty means the CHANGELOG has a
        dated section for the package version and the dates agree.
    """
    root = root or find_repo_root()
    path = root / _CHANGELOG_FILE
    if not path.is_file():
        return []
    version = project_version(root)
    heading = re.compile(rf"^## \[{re.escape(version)}\] - (\d{{4}}-\d{{2}}-\d{{2}})\s*$", re.M)
    match = heading.search(path.read_text(encoding="utf-8"))
    if match is None:
        return [f"{_CHANGELOG_FILE} has no dated section for {version}"]
    released = load_citation(root).get("date-released")
    if str(released) != match.group(1):
        return [
            f"{_CHANGELOG_FILE} dates {version} {match.group(1)} but "
            f"{_CITATION_FILE} date-released is {released}"
        ]
    return []


def check_unreleased_empty(root: Path | None = None) -> list[str]:
    """Check that nothing in the CHANGELOG sits above this version's section.

    A release ships everything merged so far, but its notes come only from the
    version's own section. Any entry above that section, usually under
    ``## [Unreleased]``, would ship without being announced. The check reads
    every section above the version's, whatever its heading says, so a
    misspelt or unbracketed ``## Unreleased`` cannot hide entries. Blank lines,
    headings, link definitions and HTML comments are not entries. A repository
    with no CHANGELOG, or with no section for this version, has nothing to check
    here; :func:`check_changelog_parity` reports the missing section.

    Returns:
        A list with one message naming where unreleased entries sit, or an
        empty list.
    """
    root = root or find_repo_root()
    path = root / _CHANGELOG_FILE
    if not path.is_file():
        return []
    version = project_version(root)
    own_section = re.compile(rf"^## \[{re.escape(version)}\]")
    # Comments go first, so a commented-out template heading cannot end a section.
    lines = _HTML_COMMENT.sub("", path.read_text(encoding="utf-8-sig")).splitlines()
    if not any(own_section.match(line) for line in lines):
        return []
    holding: list[str] = []
    place: str | None = None  # None until the first section heading
    for line in lines:
        if own_section.match(line):
            break
        heading = _SECTION.match(line) or _SUBHEADING.match(line)
        if heading is not None:
            place = _heading_name(heading.group(1))
            continue
        if place is None or not line.strip() or _LINK_REFERENCE.match(line):
            continue
        if place not in holding:
            holding.append(place)
    if not holding:
        return []
    return [
        f"{_CHANGELOG_FILE} has unreleased entries ({', '.join(holding)}); "
        f"move them into the {version} section before releasing"
    ]


def check_release_date(released_on: str, root: Path | None = None) -> list[str]:
    """Check that the citation dates the release on the given day.

    The release workflow passes the day the version was tagged. Only
    ``CITATION.cff`` is compared, because :func:`check_changelog_parity`
    already requires the CHANGELOG to date the version the same way.

    Args:
        released_on: The release day as ``YYYY-MM-DD``.
        root: Repository root; found from the working directory when omitted.

    Returns:
        A list with one message when the dates differ, or an empty list.

    Raises:
        ConfigurationError: if ``released_on`` is not a ``YYYY-MM-DD`` date.
    """
    if _ISO_DAY.fullmatch(released_on) is None:
        raise ConfigurationError(f"release date {released_on!r} is not a YYYY-MM-DD date")
    try:
        day = date.fromisoformat(released_on).isoformat()
    except ValueError as exc:
        raise ConfigurationError(f"release date {released_on!r} is not a real date") from exc
    root = root or find_repo_root()
    stated = load_citation(root).get("date-released")
    if str(stated) == day:
        return []
    return [
        f"{_CITATION_FILE} date-released is {stated} but the release is tagged {day}; "
        f"re-date {_CHANGELOG_FILE} and {_CITATION_FILE}"
    ]


def _heading_name(text: str) -> str:
    """Name a heading for a message: ``[Unreleased] - x`` becomes ``Unreleased``."""
    bracketed = re.match(r"\[([^\]]*)\]", text)
    return bracketed.group(1) if bracketed is not None else text


def _load_zenodo(root: Path) -> dict[str, Any] | None:
    """Parse ``.zenodo.json``, or return ``None`` when the repository has none."""
    path = root / _ZENODO_FILE
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigurationError(f"{_ZENODO_FILE} is not a JSON object")
    return data


def _authors(citation: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return ``(family, given)`` name pairs from the citation, in file order."""
    pairs: list[tuple[str, str]] = []
    for author in citation.get("authors", []):
        if isinstance(author, Mapping):
            pairs.append((str(author.get("family-names", "")), str(author.get("given-names", ""))))
    return pairs


def _year(citation: Mapping[str, Any]) -> str:
    """The release year, taken from ``date-released`` (``YYYY-MM-DD``)."""
    released = str(citation.get("date-released", ""))
    return released.split("-", 1)[0] if released else ""


def _initials(given: str) -> str:
    """Render given names as APA initials (``Anna Maria`` -> ``A. M.``)."""
    return " ".join(f"{part[0]}." for part in given.split() if part)


def _url(citation: Mapping[str, Any]) -> str:
    """The project URL, preferring ``url`` and falling back to ``repository-code``."""
    return str(citation.get("url") or citation.get("repository-code", ""))


def format_bibtex(citation: Mapping[str, Any]) -> str:
    """Render a ``@software`` BibTeX entry from parsed citation metadata."""
    authors = " and ".join(f"{family}, {given}".strip(", ") for family, given in _authors(citation))
    fields = {
        "author": authors,
        "title": str(citation.get("title", "")),
        "year": _year(citation),
        "version": str(citation.get("version", "")),
        "url": _url(citation),
        "license": str(citation.get("license", "")),
    }
    body = ",\n".join(f"  {key} = {{{value}}}" for key, value in fields.items() if value)
    return f"@software{{tulip,\n{body}\n}}"


def format_apa(citation: Mapping[str, Any]) -> str:
    """Render an APA reference string from parsed citation metadata."""
    names = "; ".join(
        f"{family}, {_initials(given)}".strip(", ") for family, given in _authors(citation)
    )
    year = _year(citation)
    title = str(citation.get("title", ""))
    version = str(citation.get("version", ""))
    url = _url(citation)
    version_note = f" (Version {version})" if version else ""
    return f"{names} ({year}). {title}{version_note} [Computer software]. {url}".strip()


def render_citation(style: str, root: Path | None = None) -> str:
    """Render the committed citation in ``bibtex`` or ``apa`` style.

    Raises:
        ConfigurationError: if ``style`` is not a supported format.
    """
    citation = load_citation(root)
    if style == "bibtex":
        return format_bibtex(citation)
    if style == "apa":
        return format_apa(citation)
    raise ConfigurationError(f"unknown citation style {style!r}; use 'bibtex' or 'apa'")
