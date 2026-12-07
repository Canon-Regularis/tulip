"""Tests for the Gebru-style dataset datasheet generator."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tulip.core.types import DatasetInfo, DialectLabels, Sample
from tulip.data.splitting import DatasetSplits
from tulip.evaluation.datasheet import DatasheetSpec, datasheet, load_datasheet_spec

if TYPE_CHECKING:
    from pathlib import Path

_INFO = DatasetInfo(
    name="dialektarium",
    description="Real dialectal Polish text.",
    url="https://example.org",
    tier=1,
    tasks=("text",),
    contents=("transcribed speech",),
    label_levels=("family", "dialect"),
    license="CC-BY-4.0",
)


def _sample(
    idx: int,
    dialect: str,
    *,
    voivodeship: str | None = None,
    age: str | None = None,
    gender: str | None = None,
) -> Sample:
    metadata: dict[str, str] = {}
    if age is not None:
        metadata["age"] = age
    if gender is not None:
        metadata["gender"] = gender
    return Sample(
        id=f"s{idx}",
        text="hej baca sie pyto",
        speaker_id=f"spk{idx % 4}",
        source="dialektarium",
        labels=DialectLabels(dialect=dialect, voivodeship=voivodeship),
        metadata=metadata,
    )


def _splits(*, with_demographics: bool = True, with_out_of_taxonomy: bool = False) -> DatasetSplits:
    demo = {"age": "34", "gender": "F"} if with_demographics else {}
    train = [_sample(i, "podhale", voivodeship="malopolskie", **demo) for i in range(6)]
    if with_out_of_taxonomy:
        train.append(_sample(99, "atlantis"))  # a corpus-specific label with no centroid
    validation = [_sample(i + 10, "spisz") for i in range(3)]
    test = [_sample(i + 20, "podhale") for i in range(3)]
    return DatasetSplits(train=train, validation=validation, test=test)


_SPEC = DatasheetSpec(motivation="To benchmark Polish dialect ID.", uses="Benchmarking only.")


class TestDatasheet:
    def test_byte_stable(self) -> None:
        splits = _splits()
        assert datasheet(_INFO, splits, _SPEC) == datasheet(_INFO, splits, _SPEC)

    def test_class_distribution_at_every_level(self) -> None:
        doc = datasheet(_INFO, _splits(), _SPEC)
        assert "### Class distribution: family" in doc
        assert "### Class distribution: dialect" in doc
        assert "### Class distribution: voivodeship" in doc
        # Family auto-derives from dialect: podhale + spisz are both lesser_polish.
        assert "Lesser Polish" in doc

    def test_speaker_disjoint_counts_in_composition(self) -> None:
        doc = datasheet(_INFO, _splits(), _SPEC)
        assert "Distinct speakers" in doc and "## Composition" in doc

    def test_geographic_section_lists_only_in_taxonomy_labels(self) -> None:
        doc = datasheet(_INFO, _splits(with_out_of_taxonomy=True), _SPEC)
        geo = doc.split("## Geographic distribution", 1)[1].split("## Demographic", 1)[0]
        assert "Podhale" in geo and "49.35" in geo  # in-taxonomy centroid rendered
        assert "malopolskie" in geo and "49.90" in geo  # voivodeship centroid
        assert "atlantis" not in geo.lower()  # out-of-taxonomy: no centroid, excluded
        # ...but the out-of-taxonomy label still counts in the class distribution.
        assert "atlantis" in doc.lower()

    def test_demographic_section_present_and_absent(self) -> None:
        with_demo = datasheet(_INFO, _splits(with_demographics=True), _SPEC)
        assert "### Age band" in with_demo and "30-44" in with_demo
        assert "### Gender" in with_demo and "| f |" in with_demo  # lowercased

        without = datasheet(_INFO, _splits(with_demographics=False), _SPEC)
        assert "No demographic metadata" in without

    def test_absent_prose_fields_degrade(self) -> None:
        doc = datasheet(_INFO, _splits(), DatasheetSpec())  # every prose field blank
        assert "_Not documented._" in doc
        assert "## Preprocessing" in doc  # section still rendered

    def test_license_in_distribution(self) -> None:
        doc = datasheet(_INFO, _splits(), _SPEC)
        assert "CC-BY-4.0" in doc


class TestLoadSpec:
    def test_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "spec.yaml"
        path.write_text("motivation: hello\nuses: research\n", encoding="utf-8")
        spec = load_datasheet_spec(path)
        assert spec.motivation == "hello" and spec.uses == "research"

    def test_empty_file_is_valid(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        assert load_datasheet_spec(path) == DatasheetSpec()


def test_load_datasheet_spec_rejects_unparsable_yaml(tmp_path) -> None:
    import pytest

    from tulip.core.exceptions import ConfigurationError
    from tulip.evaluation.datasheet import load_datasheet_spec

    bad = tmp_path / "spec.yaml"
    bad.write_text("motivation: [unclosed list\n", encoding="utf-8")  # invalid YAML
    with pytest.raises(ConfigurationError, match="could not read datasheet spec"):
        load_datasheet_spec(bad)


def test_load_datasheet_spec_rejects_a_non_mapping(tmp_path) -> None:
    import pytest

    from tulip.core.exceptions import ConfigurationError
    from tulip.evaluation.datasheet import load_datasheet_spec

    bad = tmp_path / "spec.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="must be a YAML mapping"):
        load_datasheet_spec(bad)


# ------------------------------------------------------------------ placeholders

_DRAFT_SPEC = DatasheetSpec(
    motivation="To benchmark Polish dialect ID.",
    funding="TODO: funding source(s), or 'none'.",
    uses="Benchmarking only. TODO: note any out-of-scope uses.",
)
_ALL_FIELDS = (
    "motivation",
    "funding",
    "collection_process",
    "sampling_strategy",
    "preprocessing",
    "uses",
    "distribution_terms",
    "maintenance_contact",
    "ethical_legal",
)


def _shipped_spec(name: str) -> DatasheetSpec:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    return load_datasheet_spec(root / "benchmarks" / "datasheets" / f"{name}.yaml")


class TestPlaceholders:
    def test_placeholder_fields_are_named_in_field_order(self) -> None:
        assert _DRAFT_SPEC.placeholder_fields() == ("funding", "uses")

    def test_a_filled_or_blank_spec_has_none(self) -> None:
        assert _SPEC.placeholder_fields() == ()
        assert DatasheetSpec().placeholder_fields() == ()

    def test_the_marker_counts_inside_markdown_emphasis(self) -> None:
        for text in ("_TODO_: fill", "__TODO__", "*TODO*", "**TODO:** x", "[TODO]"):
            assert DatasheetSpec(funding=text).placeholder_fields() == ("funding",), text

    def test_the_marker_is_case_sensitive_and_a_whole_word(self) -> None:
        spec = DatasheetSpec(uses="Not for a todo list or a TODOS table.")
        assert spec.placeholder_fields() == ()

    def test_rendering_refuses_a_spec_with_placeholders(self) -> None:
        import pytest

        from tulip.core.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="funding, uses") as caught:
            datasheet(_INFO, _splits(), _DRAFT_SPEC)
        assert "--allow-placeholders" in str(caught.value)

    def test_a_draft_opens_with_a_banner_naming_the_fields(self) -> None:
        doc = datasheet(_INFO, _splits(), _DRAFT_SPEC, allow_placeholders=True)
        heading, banner = doc.split("\n\n")[:2]
        assert heading == "# Datasheet: dialektarium"
        assert banner.startswith("> **Draft.**")
        assert "funding, uses" in banner
        assert sum(line.startswith("# ") for line in doc.split("\n")) == 1

    def test_a_filled_spec_renders_the_same_bytes_either_way(self) -> None:
        plain = datasheet(_INFO, _splits(), _SPEC)
        assert datasheet(_INFO, _splits(), _SPEC, allow_placeholders=True) == plain
        assert "Draft" not in plain

    def test_the_shipped_real_corpus_specs_are_refused_with_every_field(self) -> None:
        import pytest

        from tulip.core.exceptions import ConfigurationError

        for name in ("dgp", "dialektarium"):
            spec = _shipped_spec(name)
            assert spec.placeholder_fields() == _ALL_FIELDS
            with pytest.raises(ConfigurationError) as caught:
                datasheet(_INFO, _splits(), spec)
            assert ", ".join(_ALL_FIELDS) in str(caught.value)

    def test_the_shipped_synthetic_spec_has_no_placeholders(self) -> None:
        assert _shipped_spec("synthetic").placeholder_fields() == ()


def test_is_draft_spots_only_the_draft_banner() -> None:
    from tulip.evaluation.datasheet import is_draft

    assert is_draft(datasheet(_INFO, _splits(), _DRAFT_SPEC, allow_placeholders=True))
    assert not is_draft(datasheet(_INFO, _splits(), _SPEC))
    assert not is_draft("# Datasheet: x\n\nA note on what a **Draft.** means.")
    assert not is_draft("# Datasheet: x\n\nProse quoting > **Draft.** mid-line.")
