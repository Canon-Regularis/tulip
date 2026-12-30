"""Assemble a paper-style benchmark report from the harness's own outputs.

The review that motivated Phase 1 asked for a document, not just a leaderboard:
"Computational Identification of Polish Dialect Variation: A Speaker-Disjoint
Benchmark", covering the dataset methodology, the label hierarchy, the geographic
distribution, the demographic bias, the protocol, and the results.

This composes that document from artifacts already written elsewhere: one
datasheet per corpus (:mod:`tulip.evaluation.datasheet`), the committed
``leaderboard.md`` and ``significance-*.md`` from a board directory, an optional
fairness/bias section, and the static taxonomy and protocol prose. It recomputes
nothing, so the report is byte-stable and regenerates cleanly whenever its
inputs change.

Each embedded document is a complete markdown file with its own top heading. So
that the report keeps a single H1 and a sensible outline, every one is nested
under the section it belongs to: its headings shift down, keeping their relative
depths, and each significance file sits under a subsection named for its
experiment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tulip._serialize import markdown_table, nest_markdown
from tulip.evaluation._identities import identifying_content
from tulip.labels.taxonomy import (
    REGION_TO_FAMILY,
    DialectFamily,
    LabelLevel,
    display_name,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

__all__ = ["DEFAULT_ABSTRACT", "DEFAULT_TITLE", "benchmark_report"]

DEFAULT_TITLE = (
    "Computational Identification of Polish Dialect Variation: A Speaker-Disjoint Benchmark"
)

DEFAULT_ABSTRACT = (
    "Polish dialect identification is a fine-grained classification problem "
    "grounded in phonology, morphology, lexicon, and geography. This report "
    "presents a reproducible, speaker-disjoint benchmark: models are trained and "
    "evaluated on frozen, content-fingerprinted splits in which no speaker appears "
    "in more than one partition, so a reported score reflects generalisation to "
    "unseen speakers rather than memorised voices. It documents the dataset, the "
    "label hierarchy, the geographic footprint, and the evaluation protocol, then "
    "reports each model's accuracy, macro-averaged F1, and calibration alongside "
    "paired significance tests against the majority-class floor."
)

#: The evaluation protocol, stated once so the report is byte-stable.
_PROTOCOL = (
    "Every model is trained and scored on one identical, frozen split. The split "
    "is speaker-disjoint and label-stratified: whole speaker groups are assigned "
    "to train, validation, or test, so no speaker crosses partitions and a score "
    "measures generalisation to unseen speakers, not recall of a memorised voice. "
    "The split is content-fingerprinted (a per-split BLAKE2b digest recorded in "
    "each config's split lock), so any silent change to the data is caught and the exact "
    "split behind a reported number can be reconstructed and verified.\n\n"
    "Reported metrics are accuracy, macro-averaged F1 (which weights every dialect "
    "equally, so a strong score cannot come from the majority class alone), "
    "weighted F1, one-versus-rest ROC AUC where probabilities allow it, and "
    "top-label calibration (expected calibration error and Brier score). Models are "
    "ranked by macro F1, ties broken deterministically, and each is compared to the "
    "majority-class floor with a paired bootstrap confidence interval and an exact "
    "McNemar test, Holm-corrected across the comparison set."
)

_LIMITATIONS = (
    "The taxonomy is a discrete approximation of a dialect continuum: real dialect "
    "boundaries are gradients, and a single hard label per sample understates that. "
    "Coverage is uneven across regions and speakers, so per-class and per-subgroup "
    "results with low support are flagged and must not be read as headline findings. "
    "Text-based identification cannot capture the phonetic cues that live only in "
    "audio, and self-reported or surrogate speaker and demographic metadata is "
    "imperfect. The benchmark measures identification accuracy under these "
    "constraints; it makes no claim about the sociolinguistic reality of any "
    "speaker or community."
)

#: File-name prefix of a board's per-experiment significance reports.
_SIGNIFICANCE_PREFIX = "significance-"


def benchmark_report(
    board_dir: Path,
    *,
    title: str = DEFAULT_TITLE,
    abstract: str = DEFAULT_ABSTRACT,
    datasheets: Sequence[str] = (),
    bias_md: str | None = None,
    synthetic: bool = False,
) -> str:
    """Render the benchmark report as one byte-stable markdown document.

    The report has a single H1, the title. Every embedded document is nested
    under its section, and each ``significance-<experiment>.md`` appears under
    a ``### <experiment>`` subsection.

    Args:
        board_dir: A leaderboard output directory holding ``leaderboard.md`` and
            (optionally) ``significance-*.md``.
        title: Report title.
        abstract: Report abstract.
        datasheets: The datasheet markdown of each corpus the benchmark uses,
            embedded in order in the Dataset section; with none, a pointer to
            ``tulip card datasheet`` is shown.
        bias_md: A fairness/bias analysis markdown (e.g. from
            ``tulip analyze --fairness --aggregates-only``) to embed; when ``None``
            a pointer is shown, because the analysis needs predictions the board
            does not carry.
        synthetic: When ``True``, stamp a prominent caption that the results are a
            synthetic fixture, not real dialect accuracy.

    Raises:
        ConfigurationError: if ``bias_md`` lists single samples or named speakers,
            which the published report must not.
        DataError: if ``board_dir`` has no ``leaderboard.md``.
    """
    from tulip.core.exceptions import DataError

    leaderboard_path = board_dir / "leaderboard.md"
    if not leaderboard_path.is_file():
        raise DataError(f"no leaderboard.md in board directory {board_dir}")
    leaderboard_md = nest_markdown(leaderboard_path.read_text(encoding="utf-8").strip(), 3)
    significance_md = "\n\n".join(
        f"### {path.stem.removeprefix(_SIGNIFICANCE_PREFIX)}\n\n"
        + nest_markdown(path.read_text(encoding="utf-8").strip(), 4)
        for path in sorted(board_dir.glob(f"{_SIGNIFICANCE_PREFIX}*.md"))
    )

    parts = [f"# {title}"]
    if synthetic:
        parts.append(
            "> **Synthetic fixture, not real dialect accuracy.** These numbers come "
            "from a procedurally generated corpus that exercises the pipeline; they "
            "say nothing about real dialect classification. See the caption on the "
            "results table."
        )
    parts.append(f"## Abstract\n\n{abstract}")
    parts.append(_label_hierarchy_section())
    parts.append(_dataset_section(datasheets))
    parts.append(f"## Protocol\n\n{_PROTOCOL}")
    parts.append(f"## Results\n\n{leaderboard_md}")
    if significance_md:
        parts.append(f"## Significance\n\n{significance_md}")
    parts.append(_bias_section(bias_md))
    parts.append(f"## Limitations\n\n{_LIMITATIONS}")
    return "\n\n".join(parts)


def _label_hierarchy_section() -> str:
    """The taxonomy: the five levels, then each family and its regional dialects."""
    levels = ", ".join(level.value for level in LabelLevel)
    by_family: dict[DialectFamily, list[str]] = {}
    for dialect, family in REGION_TO_FAMILY.items():
        by_family.setdefault(family, []).append(dialect.value)
    rows = []
    for family in sorted(by_family, key=lambda item: item.value):
        dialects = ", ".join(display_name(value) for value in sorted(by_family[family]))
        rows.append((display_name(family.value), dialects))
    families_without_regions = sorted(
        display_name(family.value) for family in DialectFamily if family not in by_family
    )
    lines = [
        "## Label hierarchy",
        f"Labels are hierarchical across {len(LabelLevel)} levels ({levels}); a "
        "family label auto-derives from a dialect label, and a corpus may carry "
        "labels at whichever levels it annotated. The regional dialects group into "
        "families as follows.",
        markdown_table(("Family", "Regional dialects"), rows),
    ]
    if families_without_regions:
        lines.append(
            "Families with no regional-dialect members in the taxonomy "
            f"(used at family level only): {', '.join(families_without_regions)}."
        )
    return "\n\n".join(lines)


def _dataset_section(datasheets: Sequence[str]) -> str:
    """Embed each corpus's datasheet, or point at how to generate one."""
    bodies = [nest_markdown(text.strip(), 3) for text in datasheets if text.strip()]
    if bodies:
        return "## Dataset\n\n" + "\n\n".join(bodies)
    return (
        "## Dataset\n\nGenerate one datasheet per corpus with "
        "`tulip card datasheet <build-dir> --spec <spec.yaml> --source <corpus>` and "
        "embed them here, with one `--datasheet` each; a datasheet documents "
        "provenance, splits and speaker counts, the class distribution at every "
        "level, the geographic footprint, and the demographic composition."
    )


def _bias_section(bias_md: str | None) -> str:
    """Embed the bias analysis, or point at how to produce it."""
    if bias_md and bias_md.strip():
        found = identifying_content(bias_md)
        if found is not None:
            from tulip.core.exceptions import ConfigurationError

            raise ConfigurationError(
                f"the bias analysis holds {found}, and the report may name no sample and no "
                "speaker; make one that is safe to publish with `tulip analyze "
                "<predictions> --fairness --aggregates-only --out bias.md`"
            )
        return f"## Demographic and geographic bias\n\n{nest_markdown(bias_md.strip(), 3)}"
    return (
        "## Demographic and geographic bias\n\nSubgroup disparity is measured with "
        "`tulip analyze <predictions> --fairness --aggregates-only`, which reports the "
        "best-versus-worst group gap over the geographic (region, voivodeship, family, "
        "dialect) and demographic (age band, gender) slices, with Holm-corrected two-proportion "
        "tests and low-support groups flagged. It runs on the per-sample predictions "
        "the board does not commit, so it is produced locally. Its output names no "
        "sample and no speaker, so `tulip card benchmark --bias` can embed it here."
    )
