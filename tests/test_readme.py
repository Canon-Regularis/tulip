"""Keep the README usable as the PyPI project page, and the extras lists complete.

``pyproject.toml`` publishes ``README.md`` as the long description, so it is
rendered on pypi.org, where a relative link has nothing to resolve against. The
README and the quickstart also list the optional extras by hand, so a new extra
in ``pyproject.toml`` must show up in both.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import tomllib

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_README = (_ROOT / "README.md").read_text(encoding="utf-8")
_QUICKSTART = (_ROOT / "docs" / "guide" / "quickstart.md").read_text(encoding="utf-8")

# The target of every inline markdown link or image: [text](target).
_LINK_TARGET = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)")


def _extras() -> list[str]:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        optional: dict[str, list[str]] = tomllib.load(handle)["project"]["optional-dependencies"]
    return sorted(optional)


def _install_section(readme: str) -> str:
    match = re.search(r"^## Install\n(.*?)(?=^## )", readme, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, "README.md has no '## Install' section"
    return match.group(1)


def test_readme_links_are_absolute() -> None:
    relative = [
        target
        for target in _LINK_TARGET.findall(_README)
        if not target.startswith(("https://", "http://", "#"))
    ]
    assert relative == [], f"relative links break on PyPI: {relative}"


@pytest.mark.parametrize("extra", _extras())
def test_readme_install_section_lists_every_extra(extra: str) -> None:
    assert f"`{extra}`" in _install_section(_README)


@pytest.mark.parametrize("extra", _extras())
def test_quickstart_lists_every_extra(extra: str) -> None:
    assert f"`{extra}`" in _QUICKSTART


def test_readme_install_commands_use_double_quotes() -> None:
    # Single quotes break the brackets of an extra in Windows cmd.exe.
    assert re.search(r"pip install[^\n]*'[^'\n]*\[", _README) is None
