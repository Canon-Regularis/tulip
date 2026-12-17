"""Keep mypy's ignore comments out of the code: use real types, or ``cast``
where a value is deliberately the wrong type (a stub, an invalid input under
test).

An ignore silences every error on its line, including ones nobody meant to
accept, and it outlives the reason it was added. A cast names the type it
asserts, so a reader and the type checker both see the claim.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_TREES = ("src", "tests")

# Built in two pieces so this file does not match its own pattern.
_IGNORE = re.compile(r"#\s*type" + r":\s*ignore\b")


def _offenders(tree: Path) -> list[str]:
    found = []
    for path in sorted(tree.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if _IGNORE.search(line):
                found.append(f"{path.relative_to(_ROOT).as_posix()}:{number}")
    return found


@pytest.mark.parametrize("tree", _TREES)
def test_no_type_ignore_comments(tree: str) -> None:
    offenders = _offenders(_ROOT / tree)
    assert not offenders, f"replace these with real types or cast: {offenders}"


def test_the_pattern_matches_the_forms_mypy_reads() -> None:
    marker = "type" + ":"
    for line in (
        f"x = 1  # {marker} ignore",
        f"x = 1  # {marker} ignore[arg-type]",
        f"x = 1  #{marker}ignore",
    ):
        assert _IGNORE.search(line), line
    assert not _IGNORE.search("x = 1  # the type is ignored here on purpose")
