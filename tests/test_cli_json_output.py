"""With ``--json``, a command prints one JSON document on standard output and nothing else.

The two streams are read with ``capsys``: the test runner of the oldest supported
click mixes them.
"""

from __future__ import annotations

import io
import json
import sys
from typing import TYPE_CHECKING, Any

import pytest
import typer
from rich.console import Console

from conftest import make_manifest_experiment_config, make_samples, write_manifest_corpus
from test_cli_analyze import _save_predictions
from test_pipeline_fusion_comparison import _complementary_samples, _KeyedStub
from tulip.cli import _context
from tulip.cli.app import app
from tulip.config import save_experiment_config
from tulip.config.schemas import SplitConfig
from tulip.core.types import TaskType
from tulip.data import save_splits
from tulip.data.splitting import speaker_disjoint_split
from tulip.pipeline import DialectClassifier

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_TEXT = "Jo żech je z Katowic, kaj idziesz?"
_VOTING = {"name": "voting", "params": {"estimators": ["logistic_regression", "naive_bayes"]}}

#: Every command with ``--json``. ``{name}`` is an entry of the workspace.
_COMMANDS: dict[str, tuple[str, ...]] = {
    "acquire": ("{single}", "{test}"),
    "active-loop": ("{config}", "--seed-size", "6", "--batch-size", "6", "--rounds", "1"),
    "analyze": ("{predictions}",),
    "contrast": ("{train}", "podhale", "silesia", "--min-support", "1"),
    "data validate": ("{train}",),
    "distill": ("{single}", "{train}", "{test}", "--student", "naive_bayes"),
    "doctor": (),
    "efficiency": ("{single}", "{test}", "--repeats", "1"),
    "evaluate": ("{single}", "{test}"),
    "explain-global": ("{train}",),
    "fusion-compare": ("{text_stub}", "{audio_stub}", "{multimodal}"),
    "isogloss-diagnostics": ("{single}", "{test}", "--min-support", "1"),
    "learning-curve": ("{config}", "--fractions", "1.0"),
    "predict": ("{single}", _TEXT),
}

#: What each command with ``--out`` calls the file it writes.
_NOTES = {
    "active-loop": "active-loop curve",
    "analyze": "analysis",
    "contrast": "contrast report",
    "distill": "distillation report",
    "efficiency": "efficiency",
    "explain-global": "evidence report",
    "fusion-compare": "modality comparison",
    "isogloss-diagnostics": "isogloss diagnostics",
    "learning-curve": "learning curve",
}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """The files the commands read: two models, splits, a config and predictions."""
    root = tmp_path_factory.mktemp("json-output")
    splits = speaker_disjoint_split(make_samples(repeats=6), SplitConfig(seed=0))
    paths = save_splits(splits, root / "splits")
    for name, model in (("single", "logistic_regression"), ("ensemble", _VOTING)):
        DialectClassifier(model=model, features=["char_tfidf"], seed=0).fit(splits.train).save(
            root / name
        )
    corpus = write_manifest_corpus(root / "corpus", speakers=5, variants=2)
    save_experiment_config(
        make_manifest_experiment_config(corpus, root / "artifacts"), root / "config.yaml"
    )
    _save_predictions(root / "predictions.json")
    (root / "multimodal.jsonl").write_text(
        "".join(f"{sample.model_dump_json()}\n" for sample in _complementary_samples()),
        encoding="utf-8",
    )
    names = {
        "config": "config.yaml",
        "predictions": "predictions.json",
        "multimodal": "multimodal.jsonl",
        "text_stub": "text",
        "audio_stub": "audio",
    }
    files = {key: str(root / name) for key, name in names.items()}
    return {
        **files,
        "single": str(root / "single"),
        "ensemble": str(root / "ensemble"),
        "train": str(paths["train"]),
        "test": str(paths["test"]),
    }


@pytest.fixture
def fusion_stubs(monkeypatch: pytest.MonkeyPatch, workspace: dict[str, str]) -> None:
    """Load a stand-in for each fusion model, so no audio model has to be trained."""
    load = DialectClassifier.load
    stubs = {
        workspace["text_stub"]: _KeyedStub(TaskType.TEXT),
        workspace["audio_stub"]: _KeyedStub(TaskType.AUDIO),
    }

    def fake(path: Path) -> Any:
        return stubs.get(str(path)) or load(path)

    monkeypatch.setattr(DialectClassifier, "load", staticmethod(fake))


def _run(command: str, workspace: dict[str, str], *extra: str) -> None:
    args = [arg.format(**workspace) for arg in _COMMANDS[command]]
    assert app([*command.split(), *args, *extra], standalone_mode=False) in (None, 0)


def _commands(group: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[str, set[str]]]:
    """Every command of the program, with its option names."""
    for name, command in group.commands.items():
        if hasattr(command, "commands"):
            yield from _commands(command, (*path, name))
        else:
            options = {option for param in command.params for option in param.opts}
            yield " ".join((*path, name)), options


def test_every_command_with_json_is_covered() -> None:
    found = dict(_commands(typer.main.get_command(app)))
    with_json = {name for name, options in found.items() if "--json" in options}
    assert with_json == set(_COMMANDS)
    assert {name for name in with_json if "--out" in found[name]} == set(_NOTES)


@pytest.mark.usefixtures("fusion_stubs")
@pytest.mark.parametrize("command", _COMMANDS)
def test_json_is_all_that_is_printed(
    command: str, workspace: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    _run(command, workspace, "--json")
    assert json.loads(capsys.readouterr().out)


@pytest.mark.usefixtures("fusion_stubs")
@pytest.mark.parametrize("command", _NOTES)
def test_the_file_note_goes_to_stderr_with_json_only(
    command: str, workspace: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out.json"
    note = f"{_NOTES[command]} written to"

    _run(command, workspace, "--json", "--out", str(out))
    captured = capsys.readouterr()
    assert note in captured.err
    if command == "analyze":  # its --out replaces the printed report
        assert captured.out == ""
    else:
        assert json.loads(captured.out)
    assert json.loads(out.read_text(encoding="utf-8"))

    _run(command, workspace, "--out", str(out))
    assert note in capsys.readouterr().out


def _predict(
    workspace: dict[str, str], capsys: pytest.CaptureFixture[str], model: str, *extra: str
) -> tuple[dict[str, Any], str]:
    assert app(["predict", workspace[model], _TEXT, "--json", *extra], standalone_mode=False) in (
        None,
        0,
    )
    captured = capsys.readouterr()
    return json.loads(captured.out), captured.err


def test_predict_adds_a_field_only_for_an_option_that_is_used(
    workspace: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    plain, _ = _predict(workspace, capsys, "ensemble")
    assert set(plain) == {"label", "level", "probabilities", "abstained"}

    uncertain, _ = _predict(workspace, capsys, "ensemble", "--uncertainty")
    split = uncertain.pop("uncertainty")
    assert uncertain == plain
    assert split["members"] == 2
    assert split["total"] == pytest.approx(split["aleatoric"] + split["epistemic"])

    explained, _ = _predict(workspace, capsys, "ensemble", "--explain", "dialect_evidence")
    explanation = explained.pop("explanation")
    assert explanation["method"] == "dialect_evidence"
    assert explained == plain


def test_the_predict_fields_match_the_library(
    workspace: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    from tulip.evaluation import decompose_uncertainty, member_probabilities

    single = DialectClassifier.load(workspace["single"])
    explained, _ = _predict(workspace, capsys, "single", "--explain", "top_tfidf")
    expected = single.explain(_TEXT, method="top_tfidf")
    assert explained["explanation"] == json.loads(expected.model_dump_json())
    assert len(expected.attributions) > 10  # more than the table shows
    assert any("ż" in item["token"] for item in explained["explanation"]["attributions"])

    ensemble = DialectClassifier.load(workspace["ensemble"])
    parts = decompose_uncertainty(member_probabilities(ensemble, [_TEXT]))
    uncertain, _ = _predict(workspace, capsys, "ensemble", "--uncertainty")
    names = ("total", "aleatoric", "epistemic")
    assert [uncertain["uncertainty"][name] for name in names] == pytest.approx(
        [float(part[0]) for part in parts]
    )


def test_predict_with_every_option_prints_one_document(
    workspace: dict[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("folium")
    target = tmp_path / "map.html"
    options = ("--uncertainty", "--explain", "dialect_evidence", "--map", str(target))

    payload, notes = _predict(workspace, capsys, "ensemble", *options)

    assert {"uncertainty", "explanation"} <= set(payload)
    assert "map written to" in notes
    assert target.is_file()


def test_a_failing_option_leaves_no_partial_json(
    workspace: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["predict", workspace["single"], _TEXT, "--json", "--uncertainty"]
    assert app(args, standalone_mode=False) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ensemble" in captured.err


@pytest.mark.parametrize(
    ("encoding", "raw_letter"),
    # cp1252 has no "ż". cp1250 has it, but as a byte that is not UTF-8.
    [("cp1252", False), ("cp1250", False), ("utf-8", True)],
)
def test_a_redirect_with_any_encoding_gets_json_that_reads_as_utf8(
    encoding: str, raw_letter: bool, workspace: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding=encoding))

    _run("predict", workspace, "--json", "--explain", "top_tfidf")
    sys.stdout.flush()

    text = written.getvalue().decode("utf-8")
    tokens = [item["token"] for item in json.loads(text)["explanation"]["attributions"]]
    assert any("ż" in token for token in tokens)
    assert ("ż" in text) is raw_letter


@pytest.mark.parametrize("terminal", [True, False])
def test_only_a_real_terminal_gets_colours(terminal: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: terminal, raising=False)
    # What rich does on Linux and macOS when FORCE_COLOR is set.
    forced = Console(
        file=stream, force_terminal=True, color_system="standard", legacy_windows=False
    )
    monkeypatch.setattr(_context, "_console", forced)

    _context._print_json('{"label": "silesia"}')

    assert ("\x1b[" in stream.getvalue()) is terminal
    if not terminal:
        assert json.loads(stream.getvalue()) == {"label": "silesia"}
