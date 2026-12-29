"""The shipped examples stay runnable end to end on the core install.

They execute the real train/evaluate/predict path on the synthetic corpus, so a
break in the public API (a renamed helper, a changed signature) fails here
instead of in a user's first five minutes.
"""

from __future__ import annotations

import json
import re
import runpy
import shutil
from pathlib import Path

import pytest

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.mark.parametrize("script", ["train_and_predict.py", "compare_models.py"])
def test_example_script_runs(script: str, capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(_EXAMPLES / script), run_name="__main__")
    assert capsys.readouterr().out.strip()  # it produced output


_ROOT = _EXAMPLES.parent
_FENCE = re.compile(
    r"(?P<manual>^<!-- skip-test: [^\n]+ -->\n)?"
    r"^```python[ \t]*\n(?P<code>.*?)^```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def _python_examples() -> dict[str, tuple[str, bool]]:
    cases = {}
    for doc in [_ROOT / "README.md", *sorted((_ROOT / "docs" / "guide").glob("*.md"))]:
        text = doc.read_text(encoding="utf-8")
        for block in _FENCE.finditer(text):
            line = text.count("\n", 0, block.start("code")) + 1
            key = f"{doc.relative_to(_ROOT).as_posix()}:{line}"
            cases[key] = (block["code"], bool(block["manual"]))
    return cases


_CASES = _python_examples()


def test_core_examples_are_present() -> None:
    runnable = {key.split(":")[0] for key, (_, manual) in _CASES.items() if not manual}
    assert {"README.md", "docs/guide/quickstart.md"} <= runnable


@pytest.mark.parametrize("location", _CASES)
def test_python_example(location: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, manual = _CASES[location]
    if manual:
        # Examples with an explicit prerequisite still have to parse.
        compile(code, location, "exec")
        return

    monkeypatch.chdir(tmp_path)
    shutil.copytree(_ROOT / "configs", tmp_path / "configs")
    script = tmp_path / "example.py"
    script.write_text(code, encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")


def test_tutorial_notebook_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    notebook = json.loads((_EXAMPLES / "tutorial.ipynb").read_text(encoding="utf-8"))
    code = "\n\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    # Share one namespace across cells, as in a fresh kernel.
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "tutorial.py"
    script.write_text(code, encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
    assert "predicted dialect:" in capsys.readouterr().out
