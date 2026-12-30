"""CLI smoke tests for the card commands (dataset and model cards)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from conftest import make_manifest_experiment_config, write_manifest_corpus
from tulip.cli.app import app

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


@pytest.fixture
def prepared(tmp_path: Path):
    """Train a model and build splits, returning (model_dir, build_manifest_path)."""
    from tulip.config import load_experiment_config, save_experiment_config
    from tulip.data import BUILD_MANIFEST_NAME, DatasetBuilder
    from tulip.pipeline import DialectClassifier

    corpus = write_manifest_corpus(tmp_path / "corpus", speakers=6, variants=3)
    config = make_manifest_experiment_config(corpus, tmp_path / "artifacts", name="card-cli")
    save_experiment_config(config, tmp_path / "config.yaml")
    config = load_experiment_config(tmp_path / "config.yaml")

    splits_dir = tmp_path / "splits"
    splits = DatasetBuilder(config.data).build(
        config.split, target=config.target, output_dir=splits_dir
    )
    model_dir = tmp_path / "model"
    DialectClassifier(model="logistic_regression", features=["char_tfidf"], seed=42).fit(
        splits.train
    ).save(model_dir)
    return model_dir, splits_dir / BUILD_MANIFEST_NAME


def test_card_model(prepared) -> None:
    model_dir, _ = prepared
    result = runner.invoke(app, ["card", "model", str(model_dir)])
    assert result.exit_code == 0, result.output
    assert "logistic_regression" in result.output


def test_card_datasheet(tmp_path: Path) -> None:
    from tulip.config import load_experiment_config, save_experiment_config
    from tulip.data import DatasetBuilder

    corpus = write_manifest_corpus(tmp_path / "corpus", speakers=6, variants=3)
    config = make_manifest_experiment_config(corpus, tmp_path / "artifacts", name="ds-cli")
    save_experiment_config(config, tmp_path / "config.yaml")
    config = load_experiment_config(tmp_path / "config.yaml")
    splits_dir = tmp_path / "splits"
    DatasetBuilder(config.data).build(config.split, target=config.target, output_dir=splits_dir)

    spec = tmp_path / "spec.yaml"
    spec.write_text("motivation: benchmark study\nuses: research only\n", encoding="utf-8")
    result = runner.invoke(
        app,
        ["card", "datasheet", str(splits_dir), "--spec", str(spec), "--dataset", "dialektarium"],
    )
    assert result.exit_code == 0, result.output
    assert "# Datasheet: dialektarium" in result.output
    assert "## Composition" in result.output
    assert "## Geographic distribution" in result.output


def test_card_benchmark(tmp_path: Path) -> None:
    board = tmp_path / "board"
    board.mkdir()
    (board / "leaderboard.md").write_text(
        "| Experiment | Model | F1 (macro) |\n| :--- | ---: | ---: |\n| real | majority | 0.1 |\n",
        encoding="utf-8",
    )
    out = tmp_path / "benchmark.md"
    result = runner.invoke(app, ["card", "benchmark", str(board), "--synthetic", "--out", str(out)])
    assert result.exit_code == 0, result.output
    doc = out.read_text(encoding="utf-8")
    assert "## Label hierarchy" in doc and "## Protocol" in doc and "## Results" in doc
    assert "Synthetic fixture" in doc


def test_card_model_to_file(prepared, tmp_path: Path) -> None:
    model_dir, _ = prepared
    out = tmp_path / "model_card.md"
    result = runner.invoke(app, ["card", "model", str(model_dir), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert out.is_file() and out.read_text(encoding="utf-8").strip()


def test_card_model_with_a_spec(prepared, tmp_path: Path) -> None:
    model_dir, _ = prepared
    spec = tmp_path / "model-card.yaml"
    spec.write_text("license: MIT\nintended_use: Teaching.\n", encoding="utf-8")
    result = runner.invoke(app, ["card", "model", str(model_dir), "--spec", str(spec)])
    assert result.exit_code == 0, result.output
    assert "- **Licence:** mit" in result.output
    assert "## Intended use\n\nTeaching." in result.output


def test_card_model_refuses_placeholders_unless_a_draft_is_asked_for(
    prepared, tmp_path: Path
) -> None:
    model_dir, _ = prepared
    spec = tmp_path / "model-card.yaml"
    spec.write_text("license: 'TODO: choose'\n", encoding="utf-8")
    out = tmp_path / "card.md"
    argv = ["card", "model", str(model_dir), "--spec", str(spec), "--out", str(out)]

    refused = runner.invoke(app, argv)
    assert refused.exit_code == 1
    assert "TODO placeholders in: license" in " ".join(refused.output.split())
    assert "--allow-placeholders" in refused.output
    assert not out.exists()

    draft = runner.invoke(app, [*argv, "--allow-placeholders"])
    assert draft.exit_code == 0, draft.output
    text = out.read_text(encoding="utf-8")
    assert "> **Draft.** These spec fields still hold placeholder text: license." in text


def test_card_dataset(prepared) -> None:
    _, build_manifest = prepared
    assert build_manifest.is_file(), "data build should have written a build manifest"
    result = runner.invoke(app, ["card", "dataset", str(build_manifest)])
    assert result.exit_code == 0, result.output
    assert result.output.strip()


# ------------------------------------------------- one datasheet per merged corpus


def _two_source_build(directory: Path) -> Path:
    """A merged build: three samples from corpus ``a``, two from corpus ``b``."""
    from tulip.core.types import DialectLabels, Sample
    from tulip.data.splitting import DatasetSplits, save_splits

    def sample(source: str, index: int, speaker: str, dialect: str) -> Sample:
        return Sample(
            id=f"{source}-{index}",
            text=f"tekst {source} {index} gwara",
            speaker_id=speaker,
            labels=DialectLabels(dialect=dialect),
            source=source,
        )

    splits = DatasetSplits(
        train=[sample("a", 0, "a1", "podhale"), sample("b", 0, "b1", "kurpie")],
        validation=[sample("a", 1, "a2", "podhale")],
        test=[sample("a", 2, "a3", "silesia"), sample("b", 1, "b2", "kurpie")],
    )
    save_splits(splits, directory)
    return directory


def _spec(tmp_path: Path) -> Path:
    spec = tmp_path / "spec.yaml"
    spec.write_text("motivation: benchmark study\n", encoding="utf-8")
    return spec


def test_card_datasheet_source_keeps_one_corpus_of_a_merged_build(tmp_path: Path) -> None:
    build = _two_source_build(tmp_path / "build")

    result = runner.invoke(
        app,
        [
            "card",
            "datasheet",
            str(build),
            "--spec",
            str(_spec(tmp_path)),
            "--source",
            "a",
            "--dataset",
            "dialektarium",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Kurpie" not in result.output and "kurpie" not in result.output  # corpus b's class
    assert "Podhale" in result.output or "podhale" in result.output


def test_card_datasheet_without_source_still_counts_both(tmp_path: Path) -> None:
    build = _two_source_build(tmp_path / "build")

    result = runner.invoke(
        app,
        [
            "card",
            "datasheet",
            str(build),
            "--spec",
            str(_spec(tmp_path)),
            "--dataset",
            "dialektarium",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Kurpie" in result.output or "kurpie" in result.output


def test_card_datasheet_unknown_source_lists_the_sources(tmp_path: Path) -> None:
    build = _two_source_build(tmp_path / "build")

    result = runner.invoke(
        app, ["card", "datasheet", str(build), "--spec", str(_spec(tmp_path)), "--source", "c"]
    )

    assert result.exit_code == 1
    assert "'a', 'b'" in result.output


def test_card_benchmark_embeds_every_datasheet(tmp_path: Path) -> None:
    board = tmp_path / "board"
    board.mkdir()
    (board / "leaderboard.md").write_text("| Model |\n| --- |\n| majority |\n", encoding="utf-8")
    first, second = tmp_path / "one.md", tmp_path / "two.md"
    first.write_text("# Datasheet: dialektarium\n\n## Composition\n\nA", encoding="utf-8")
    second.write_text("# Datasheet: dgp\n\n## Composition\n\nB", encoding="utf-8")
    out = tmp_path / "benchmark.md"

    result = runner.invoke(
        app,
        [
            "card",
            "benchmark",
            str(board),
            "--datasheet",
            str(first),
            "--datasheet",
            str(second),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    doc = out.read_text(encoding="utf-8")
    assert "### Datasheet: dialektarium" in doc and "### Datasheet: dgp" in doc


def test_card_datasheet_refuses_another_corpus_metadata(tmp_path: Path) -> None:
    # --source dgp with --dataset dialektarium would title dgp's counts as dialektarium.
    build = _two_source_build(tmp_path / "build")

    result = runner.invoke(
        app,
        [
            "card",
            "datasheet",
            str(build),
            "--spec",
            str(_spec(tmp_path)),
            "--source",
            "dgp",
            "--dataset",
            "dialektarium",
        ],
    )

    assert result.exit_code == 1
    assert "name different corpora" in result.output


def test_card_datasheet_explains_an_uncatalogued_source(tmp_path: Path) -> None:
    build = _two_source_build(tmp_path / "build")

    result = runner.invoke(
        app, ["card", "datasheet", str(build), "--spec", str(_spec(tmp_path)), "--source", "a"]
    )

    assert result.exit_code == 1
    assert "--dataset manifest" in result.output


def _todo_spec(tmp_path: Path) -> Path:
    spec = tmp_path / "todo-spec.yaml"
    spec.write_text(
        "motivation: benchmark study\nfunding: \"TODO: funding source(s), or 'none'.\"\n",
        encoding="utf-8",
    )
    return spec


def test_card_datasheet_refuses_a_spec_with_placeholders(tmp_path: Path) -> None:
    build = _two_source_build(tmp_path / "build")
    out = tmp_path / "datasheet.md"

    result = runner.invoke(
        app,
        [
            "card",
            "datasheet",
            str(build),
            "--spec",
            str(_todo_spec(tmp_path)),
            "--source",
            "a",
            "--dataset",
            "dialektarium",
            "--out",
            str(out),
        ],
    )

    assert result.exit_code != 0
    assert "funding" in result.output
    assert not out.exists()


def test_card_datasheet_allow_placeholders_writes_a_marked_draft(tmp_path: Path) -> None:
    build = _two_source_build(tmp_path / "build")
    out = tmp_path / "datasheet.md"

    result = runner.invoke(
        app,
        [
            "card",
            "datasheet",
            str(build),
            "--spec",
            str(_todo_spec(tmp_path)),
            "--source",
            "a",
            "--dataset",
            "dialektarium",
            "--allow-placeholders",
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Datasheet: dialektarium\n\n> **Draft.**")
    assert "placeholder text: funding." in text


def _benchmark_with(tmp_path: Path, datasheet_text: str, *extra: str):
    board = tmp_path / "board"
    board.mkdir()
    (board / "leaderboard.md").write_text("| Model |\n| :--- |\n| majority |\n", encoding="utf-8")
    sheet = tmp_path / "datasheet-dgp.md"
    sheet.write_text(datasheet_text, encoding="utf-8")
    out = tmp_path / "benchmark.md"
    args = ["card", "benchmark", str(board), "--datasheet", str(sheet), "--out", str(out), *extra]
    return runner.invoke(app, args), out


_DRAFT_DATASHEET = (
    "# Datasheet: dgp\n\n> **Draft.** These spec fields still hold placeholder text: "
    "funding. Fill them in and render again before publishing.\n\n## Motivation\n\nTODO: x"
)


def test_card_benchmark_refuses_a_draft_datasheet(tmp_path: Path) -> None:
    result, out = _benchmark_with(tmp_path, _DRAFT_DATASHEET)

    assert result.exit_code != 0
    assert "datasheet-dgp.md" in result.output.replace("\n", "")
    assert not out.exists()


def test_card_benchmark_allow_placeholders_embeds_a_draft(tmp_path: Path) -> None:
    result, out = _benchmark_with(tmp_path, _DRAFT_DATASHEET, "--allow-placeholders")

    assert result.exit_code == 0, result.output
    assert "> **Draft.**" in out.read_text(encoding="utf-8")


def test_card_benchmark_accepts_a_finished_datasheet(tmp_path: Path) -> None:
    result, out = _benchmark_with(tmp_path, "# Datasheet: dgp\n\n## Motivation\n\nDone.")

    assert result.exit_code == 0, result.output
    assert "### Datasheet: dgp" in out.read_text(encoding="utf-8")


def test_card_benchmark_names_only_the_draft_datasheets(tmp_path: Path) -> None:
    board = tmp_path / "board"
    board.mkdir()
    (board / "leaderboard.md").write_text("| Model |\n| :--- |\n| majority |\n", encoding="utf-8")
    finished = tmp_path / "finished.md"
    finished.write_text("# Datasheet: dialektarium\n\n## Motivation\n\nDone.", encoding="utf-8")
    draft = tmp_path / "draft.md"
    draft.write_text(_DRAFT_DATASHEET, encoding="utf-8")

    result = runner.invoke(
        app,
        ["card", "benchmark", str(board), "--datasheet", str(finished), "--datasheet", str(draft)],
    )

    assert result.exit_code != 0
    output = result.output.replace("\n", "")
    assert "draft.md" in output
    assert "finished.md" not in output


# ------------------------------------------- a manifest check inside a datasheet


def _datasheet_with_manifest(tmp_path: Path, rows: list[str]) -> tuple[Path, str]:
    """Render a datasheet that checks a manifest; return its file and what was printed."""
    manifest = tmp_path / "corpus-entries.csv"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    build = _two_source_build(tmp_path / "build")
    out = tmp_path / "datasheet.md"
    args = ["card", "datasheet", str(build), "--spec", str(_spec(tmp_path))]
    args += ["--dataset", "dialektarium", "--manifest", str(manifest), "--out", str(out)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return out, result.output


def test_a_manifest_check_reaches_the_report_without_ids_or_paths(tmp_path: Path) -> None:
    sheet, printed = _datasheet_with_manifest(
        tmp_path,
        [
            "id,text,speaker_id,dialect,audio_path",
            "sample-a,Baca.,informant-1,martian,clips/one.wav",
            "sample-a,Kaj.,informant-2,podhale,clips/two.wav",
        ],
    )
    board = tmp_path / "board"
    board.mkdir()
    (board / "leaderboard.md").write_text("# Leaderboard: b\n", encoding="utf-8")
    report = tmp_path / "benchmark.md"
    args = ["card", "benchmark", str(board), "--datasheet", str(sheet), "--out", str(report)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output

    for document in (sheet, report):
        text = document.read_text(encoding="utf-8")
        assert "| error | duplicate-id | 1 |" in text
        assert "| warning | missing-audio | 2 |" in text
        for private in ("sample-a", "informant", "clips", "martian", "corpus-entries"):
            assert private not in text, (document.name, private)
        assert str(tmp_path) not in text
    pointer = next(line for line in printed.splitlines() if "error(s)" in line)
    assert "1 error(s) and 3 warning(s)" in pointer
    assert "tulip data validate" in pointer  # where the details are
    assert "sample-a" not in pointer
    assert "corpus-entries" not in pointer


def test_the_pointer_to_the_details_stays_out_of_a_redirected_datasheet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tulip.cli.commands.cards import _point_to_the_full_report
    from tulip.data.validation import validate_manifest

    _point_to_the_full_report(validate_manifest(tmp_path / "absent.csv"))

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "1 error(s) and 0 warning(s)" in captured.err


def test_a_manifest_without_problems_prints_no_pointer(tmp_path: Path) -> None:
    sheet, printed = _datasheet_with_manifest(
        tmp_path, ["id,text,speaker_id,dialect", "sample-a,Baca.,informant-1,podhale"]
    )
    assert "| Status | OK |" in sheet.read_text(encoding="utf-8")
    assert "data validate" not in printed
