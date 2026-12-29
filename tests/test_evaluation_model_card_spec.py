"""Tests for the model-card spec: its fields, its checks, and the shipped files."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tulip.core.exceptions import ConfigurationError
from tulip.evaluation import ModelCardSpec, load_model_card_spec, model_card
from tulip.evaluation.model_card_spec import ETHICS_NOTICE, PROFILING_NOTICE

_SHIPPED = Path(__file__).parent.parent / "benchmarks" / "model-cards"


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "spec.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------- licence


def test_the_licence_takes_the_form_the_hub_uses() -> None:
    assert ModelCardSpec(license=" Apache-2.0 ").license == "apache-2.0"
    assert ModelCardSpec(license="openrail++").license_metadata() == {"license": "openrail++"}


@pytest.mark.parametrize("value", ["", "unknown", "Unknown"])
def test_no_licence_is_not_stated(value: str) -> None:
    spec = ModelCardSpec(license=value)
    assert not spec.states_license
    assert spec.license_text() == "Not stated"
    assert spec.license_metadata() == {}


def test_a_custom_licence_carries_its_name_and_link() -> None:
    spec = ModelCardSpec(
        license="other", license_name=" Corpus \n terms ", license_link="https://example.org/t"
    )
    assert spec.license_text() == "[Corpus terms](https://example.org/t)"
    assert spec.license_metadata() == {
        "license": "other",
        "license_name": "Corpus terms",
        "license_link": "https://example.org/t",
    }


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"license": "Apache 2.0"}, "not a Hub licence id"),
        ({"license": "other"}, "needs both license_name and license_link"),
        ({"license": "other", "license_name": "x"}, "needs both"),
        ({"license": "other", "license_link": "https://example.org"}, "needs both"),
        ({"license": "mit", "license_name": "x"}, "only go with license: other"),
        ({"license_link": "https://example.org"}, "only go with license: other"),
        (
            {"license": "other", "license_name": "x", "license_link": "LICENSE"},
            "not an https:// link",
        ),
        (
            {"license": "other", "license_name": "x", "license_link": "http://example.org"},
            "not an https:// link",
        ),
        ({"datasets": ["dialektarium"]}, "not a Hub dataset id"),
        ({"datasets": ["a/b/c"]}, "not a Hub dataset id"),
        ({"licence": "mit"}, "Extra inputs are not permitted"),
    ],
)
def test_a_field_the_hub_cannot_use_is_refused(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ModelCardSpec.model_validate(fields)


def test_placeholders_are_held_for_a_draft_and_not_checked_for_form() -> None:
    # A draft must be able to show an unfilled licence, link and dataset id.
    spec = ModelCardSpec(
        license="TODO: choose one", license_link="TODO: a link", datasets=("TODO: an id",)
    )
    assert spec.placeholder_fields() == ("license", "license_link", "datasets")


@pytest.mark.parametrize("entry", ["TODO", "me/data\nTODO: add the rest\n", "\tTODO"])
def test_a_placeholder_anywhere_in_a_dataset_entry_is_found(entry: str) -> None:
    assert ModelCardSpec(datasets=("a/b", entry)).placeholder_fields() == ("datasets",)


# --------------------------------------------------- text that hides the notices


@pytest.mark.parametrize(
    "text",
    [
        "<!-- note",
        "<!-- a closed one too -->",
        "Texts.\n\n<details>\n<summary>More</summary>",
        "</section>",
        "Fails on:\n\n```\nfoo",
        "~~~ text\nfoo\n```",
        "````\nfoo\n```",
        "```\nfoo\n``` text",
    ],
)
@pytest.mark.parametrize("field", ["intended_use", "limitations", "ethical_considerations"])
def test_markdown_that_would_hide_the_warnings_is_refused(field: str, text: str) -> None:
    with pytest.raises(ValidationError, match=r"raw HTML|never closed"):
        ModelCardSpec.model_validate({field: text})


@pytest.mark.parametrize(
    "text",
    [
        "See <https://example.org>.",
        "Fails when a < b or 3 <4.",
        "Example:\n\n```\nfoo\n```\n\nand\n\n~~~ python\nbar\n~~~~",
        "```inline``` code",
    ],
)
def test_ordinary_markdown_is_kept(text: str) -> None:
    assert ModelCardSpec(limitations=text).limitations == text


# -------------------------------------------------------------------- loading


def test_a_misspelt_key_names_the_real_fields(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="licence") as caught:
        load_model_card_spec(_write(tmp_path, "licence: mit\n"))
    assert "The fields of this spec are: license, license_name" in str(caught.value)


@pytest.mark.parametrize(
    ("text", "message"),
    [("- a\n", "must be a YAML mapping"), ("a: [\n", "could not read model-card spec")],
)
def test_a_broken_file_is_a_clean_error(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        load_model_card_spec(_write(tmp_path, text))


def test_an_empty_file_is_an_empty_spec(tmp_path: Path) -> None:
    assert load_model_card_spec(_write(tmp_path, "")) == ModelCardSpec()


# ----------------------------------------------------------------- publishing


def test_everything_that_blocks_a_push_is_listed_at_once() -> None:
    spec = ModelCardSpec(intended_use="TODO", training_data="Some texts.")
    with pytest.raises(ConfigurationError) as caught:
        spec.require_publishable()
    message = str(caught.value)
    assert "set license to the licence the model is published under" in message
    assert "replace the TODO placeholders in: intended_use" in message
    assert "write the blank sections: evaluation_data, limitations" in message


def test_optional_sections_do_not_block_a_push() -> None:
    ModelCardSpec(
        license="mit", intended_use="a", training_data="b", evaluation_data="c", limitations="d"
    ).require_publishable()


# ------------------------------------------------------------------- the card


def test_a_card_without_a_spec_says_what_is_missing_and_still_warns() -> None:
    card = model_card({}, {})
    assert "- **Licence:** Not stated" in card
    for heading in ("Intended use", "Training data", "Evaluation data", "Limitations"):
        assert f"## {heading}\n\n_Not documented._" in card
    assert f"## Out-of-scope uses\n\n{PROFILING_NOTICE}" in card
    assert f"## Ethical considerations\n\n{ETHICS_NOTICE}" in card


def test_the_warnings_rule_out_identifying_and_profiling() -> None:
    assert "identify, track or profile people" in PROFILING_NOTICE
    assert "do not use the result to work out who they are" in ETHICS_NOTICE


def test_the_specs_own_text_follows_the_warnings_and_cannot_replace_them() -> None:
    spec = ModelCardSpec(out_of_scope_uses="Not for Czech.", ethical_considerations="Ask first.")
    card = model_card({}, {}, spec)
    assert f"## Out-of-scope uses\n\n{PROFILING_NOTICE}\n\nNot for Czech." in card
    assert f"## Ethical considerations\n\n{ETHICS_NOTICE}\n\nAsk first." in card


def test_hub_datasets_are_listed_with_the_training_data() -> None:
    card = model_card({}, {}, ModelCardSpec(training_data="Texts.", datasets=("a/b", "c/d")))
    assert "## Training data\n\nTexts.\n\nHugging Face Hub datasets: `a/b`, `c/d`." in card


def test_recorded_metrics_stand_in_for_missing_reports() -> None:
    card = model_card({}, {}, recorded_metrics={"f1_macro": 0.5, "accuracy": 0.75})
    assert "| `accuracy` | 0.7500 |\n| `f1_macro` | 0.5000 |" in card
    assert "No evaluation reports available." not in card
    assert "No evaluation reports available." in model_card({}, {}, recorded_metrics={})


def test_a_spec_with_placeholders_is_refused_unless_a_draft_is_asked_for() -> None:
    spec = ModelCardSpec(limitations="TODO: say where it fails")
    with pytest.raises(ConfigurationError, match=r"model-card spec still has TODO.*limitations"):
        model_card({}, {}, spec)
    draft = model_card({}, {}, spec, allow_placeholders=True)
    assert draft.startswith("# Model card: model\n\n> **Draft.** ")
    assert "placeholder text: limitations." in draft


# ---------------------------------------------------------- the shipped files


def test_the_synthetic_spec_is_ready_to_publish() -> None:
    load_model_card_spec(_SHIPPED / "synthetic.yaml").require_publishable()


def test_the_real_text_spec_is_refused_until_it_is_filled_in() -> None:
    spec = load_model_card_spec(_SHIPPED / "real-text.yaml")
    with pytest.raises(ConfigurationError, match="TODO placeholders in: license, intended_use"):
        spec.require_publishable()


def test_every_shipped_spec_is_covered_above() -> None:
    assert {path.name for path in _SHIPPED.iterdir()} == {"real-text.yaml", "synthetic.yaml"}
