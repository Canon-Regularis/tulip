"""The shipped examples stay runnable end to end on the core install.

They execute the real train/evaluate/predict path on the synthetic corpus, so a
break in the public API (a renamed helper, a changed signature) fails here
instead of in a user's first five minutes.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.mark.parametrize("script", ["train_and_predict.py", "compare_models.py"])
def test_example_script_runs(script: str, capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(_EXAMPLES / script), run_name="__main__")
    assert capsys.readouterr().out.strip()  # it produced output


def test_tutorial_notebook_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The cells are plain Python, so they run in order in one namespace, as in
    # Jupyter, without a kernel.
    notebook = json.loads((_EXAMPLES / "tutorial.ipynb").read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "__main__"}
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] == "code":
            name = f"tutorial.ipynb, cell {number}"
            code = compile("".join(cell["source"]), name, "exec", dont_inherit=True)
            exec(code, namespace)  # noqa: S102 - our own notebook
    # The last cell classifies a sentence from Podhale.
    assert "predicted dialect: podhale" in capsys.readouterr().out
