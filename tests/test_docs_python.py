"""Run the Python examples in the README and the docs.

Each example runs in a temporary folder that holds what a clone would: the
``configs/`` folder, and a trained model at the path the serving guide names. An
example that cannot run, such as one that needs the network, has a comment above
it that says why. The comment does not show on the rendered page::

    <!-- not run: needs a repository on the Hub -->
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]

# A line with more backticks after the first ones is inline code, not a fence.
_FENCE = re.compile(
    r"(?P<indent>[ \t]*)(?P<ticks>`{3,}(?!.*`)|~{3,})[ \t]*\{?[ \t]*\.?(?P<language>[\w+-]*)"
)
#: Anything that looks like the start of a Python block, in a quote or a list too.
_LOOKS_PYTHON = re.compile(r"[\s>*+\-\d.)]*(?:`{3,}|~{3,})\s*\{?\s*\.?py", re.IGNORECASE)
_PYTHON = {"py", "python", "python3", "pycon"}
_NOT_RUN = re.compile(r"<!--\s*not run\b:?\s*(?P<reason>.*?)\s*-->")

#: The pages whose examples need an optional extra, and a module it installs. The
#: examples on every other page have to run on the core install.
_NEEDS_MODULE = {"docs/guide/serving.md": "fastapi"}


@dataclass(frozen=True)
class _Example:
    source: str
    #: The line of the opening fence, counted from 1.
    line: int
    code: str
    #: Why the example does not run, or ``None`` when it does.
    not_run: str | None = None

    def __str__(self) -> str:
        return f"{self.source}:{self.line}"


def _examples(text: str, source: str) -> list[_Example]:
    """The Python blocks of a markdown page, in order."""
    found: list[_Example] = []
    lines = text.splitlines()
    above = ""  # the last line with text on it before the block
    index = 0
    while index < len(lines):
        opening = _FENCE.match(lines[index])
        if opening is None:
            above = lines[index].strip() or above
            index += 1
            continue
        start, indent, ticks = index, len(opening["indent"]), opening["ticks"]
        index += 1
        while index < len(lines) and not _closes(lines[index], ticks):
            index += 1
        if opening["language"].lower() in _PYTHON:
            marker = _NOT_RUN.fullmatch(above)
            code = "\n".join(line[indent:] for line in lines[start + 1 : index])
            found.append(_Example(source, start + 1, code, marker["reason"] if marker else None))
        above = ""
        index += 1
    return found


def _closes(line: str, ticks: str) -> bool:
    """Whether ``line`` ends a block that ``ticks`` opened."""
    stripped = line.strip()
    return len(stripped) >= len(ticks) and set(stripped) == {ticks[0]}


def _pages() -> dict[str, str]:
    """The text of the README and of every page in the docs, by its path."""
    paths = [_ROOT / "README.md", *sorted((_ROOT / "docs").rglob("*.md"))]
    return {path.relative_to(_ROOT).as_posix(): path.read_text(encoding="utf-8") for path in paths}


_DOCUMENTED = [example for source, text in _pages().items() for example in _examples(text, source)]
_RUNNABLE = [example for example in _DOCUMENTED if example.not_run is None]


def _run(example: _Example) -> None:
    # The blank lines make a traceback point at the line in the page. Without
    # dont_inherit, this file's annotations import would hide a name that an
    # example's annotations use but the example never imports.
    code = "\n" * example.line + example.code
    module = {"__name__": "__main__"}
    compiled = compile(code, str(_ROOT / example.source), "exec", dont_inherit=True)
    exec(compiled, module)  # noqa: S102 - our own docs


@pytest.fixture
def clone(tmp_path: Path, trained_text_artifact: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Work in a folder laid out like a clone that has trained the synthetic model."""
    shutil.copytree(_ROOT / "configs", tmp_path / "configs")
    shutil.copytree(trained_text_artifact, tmp_path / "artifacts" / "synthetic-text" / "model")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.usefixtures("clone")
@pytest.mark.parametrize("example", _RUNNABLE, ids=str)
def test_documented_example_runs(example: _Example) -> None:
    if example.source in _NEEDS_MODULE:
        pytest.importorskip(_NEEDS_MODULE[example.source])
    _run(example)


@pytest.mark.usefixtures("clone")
@pytest.mark.parametrize("source", ["README.md", "docs/guide/quickstart.md"])
def test_the_first_examples_predict_what_they_say(
    source: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # The sentence is Silesian, and the README's comment gives this answer.
    (example,) = (example for example in _RUNNABLE if example.source == source)
    _run(example)
    assert capsys.readouterr().out.startswith("silesia ")


def test_an_example_that_does_not_run_says_why() -> None:
    silent = [str(example) for example in _DOCUMENTED if example.not_run == ""]
    assert silent == [], f"give a reason in the 'not run' comment above: {silent}"


def test_no_python_block_is_overlooked() -> None:
    # The finder does not read a block in a quote or on the line of a list marker.
    looks = [
        f"{source}:{number}"
        for source, text in _pages().items()
        for number, line in enumerate(text.splitlines(), start=1)
        if _LOOKS_PYTHON.match(line)
    ]
    assert looks == [str(example) for example in _DOCUMENTED]


# --- finding the examples ---------------------------------------------------------


def test_finds_each_python_block_and_its_line() -> None:
    page = "Text.\n\n```python\na = 1\n\nb = 2\n```\n\n```bash\nls\n```\n\n~~~py\nc = 3\n~~~\n"
    assert _examples(page, "page.md") == [
        _Example("page.md", 3, "a = 1\n\nb = 2"),
        _Example("page.md", 13, "c = 3"),
    ]


def test_an_indented_block_loses_its_indent() -> None:
    page = '!!! note\n    ``` python title="x.py"\n    if a:\n        b()\n    ```\n'
    (example,) = _examples(page, "page.md")
    assert example.code == "if a:\n    b()"


def test_a_block_inside_a_longer_fence_is_text() -> None:
    page = "````text\n```bash\nls\n```\n```python\na = 1\n```\n````\n"
    assert _examples(page, "page.md") == []


def test_inline_code_does_not_open_a_block() -> None:
    page = "```pip install x``` works.\n\n```python\na = 1\n```\n"
    assert [example.line for example in _examples(page, "page.md")] == [3]


def test_the_language_may_be_in_braces() -> None:
    (example,) = _examples('``` {.python title="x.py"}\na = 1\n```\n', "page.md")
    assert example.code == "a = 1"


@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_the_comment_directly_above_a_block_keeps_it_from_running(gap: str) -> None:
    page = f"<!-- not run: needs a network -->{gap}```python\na = 1\n```\n\n```python\nb = 2\n```\n"
    assert [example.not_run for example in _examples(page, "page.md")] == ["needs a network", None]


def test_a_comment_further_up_does_not_count() -> None:
    page = "<!-- not run: needs a network -->\nText.\n```python\na = 1\n```\n"
    assert [example.not_run for example in _examples(page, "page.md")] == [None]


@pytest.mark.parametrize("comment", ["<!-- not run -->", "<!-- not run: -->"])
def test_a_comment_without_a_reason_is_noticed(comment: str) -> None:
    (example,) = _examples(f"{comment}\n```python\na = 1\n```\n", "page.md")
    assert example.not_run == ""
