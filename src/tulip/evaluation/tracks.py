"""Multi-track leaderboards: one ranking per input modality.

The benchmark covers three input modalities: written text, raw audio, and the
text transcribed from speech. Ranking them all in one table is misleading,
because a text model and an audio model never compete on the same input. A track
is one such competition: a named set of experiments and competitor models that do
share an input modality, ranked among themselves.

A track is declarative, not behavioural, so it is a pydantic model rather than a
registry: a :class:`TrackedSuite` lists its :class:`Track` entries, each of which
is a :class:`~tulip.evaluation.leaderboard.LeaderboardSuite` in all but name plus
the modality it covers. Running and rendering reuse the leaderboard machinery
unchanged, so a track's ranking is deterministic and byte-stable exactly as the
single-table leaderboard is. The combined artifact keys every row by ``(track,
experiment, model)``.

On disk a tracked board is a combined ranking plus one full board per track::

    <suite>/
        leaderboard-tracks.md        every track's ranking, one section each
        <track>/
            leaderboard.md           the same artifacts a single-table board has,
            leaderboard.json         written by the same functions, so a track can
            provenance.json          be verified, diffed, and fed to
            significance-<exp>.md    ``tulip card benchmark`` like any board
            significance-<exp>.json
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tulip._serialize import write_markdown
from tulip.config.schemas import ComponentConfig
from tulip.core.types import TaskType
from tulip.evaluation._suite_loader import load_yaml_model
from tulip.evaluation.leaderboard import (
    LeaderboardSuite,
    render_leaderboard_markdown,
    run_leaderboard,
    write_leaderboard,
    write_significance,
)
from tulip.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tulip.evaluation.benchmark import BenchmarkResult

_logger = get_logger(__name__)

#: Artifact name for the combined multi-track ranking (deterministic).
TRACKS_MD = "leaderboard-tracks.md"

__all__ = [
    "TRACKS_MD",
    "Track",
    "TrackResult",
    "TrackedSuite",
    "load_tracked_suite",
    "render_tracked_markdown",
    "run_tracked_leaderboard",
    "write_tracked_leaderboard",
    "write_tracked_significance",
]


class Track(BaseModel):
    """One modality-homogeneous competition within a tracked leaderboard.

    Attributes:
        name: Track identifier (e.g. ``text``, ``audio``, ``transcribed_speech``),
            used as the section heading and the per-track subdirectory.
        task: The input modality every experiment in the track shares. Text and
            transcribed speech both use :attr:`~tulip.core.types.TaskType.TEXT`;
            the track name carries the distinction the task type cannot.
        configs: Experiment YAMLs benchmarked in this track.
        models: Competitors applied to every config: registry names, or
            ``{name, params}`` entries (empty uses each config's own model).
        calibration_bins: Calibration bin count, or ``None`` to leave it off.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    task: TaskType
    configs: list[Path]
    models: list[str | ComponentConfig] = Field(default_factory=list)
    calibration_bins: int | None = Field(default=None, ge=1)

    def as_suite(self, *, name: str | None = None, caption: str | None = None) -> LeaderboardSuite:
        """View this track as a :class:`LeaderboardSuite` for the existing runner.

        Args:
            name: The suite name to record (default: the track name).
            caption: A note to render above the track's ``leaderboard.md``.
        """
        return LeaderboardSuite(
            name=self.name if name is None else name,
            configs=self.configs,
            models=self.models,
            calibration_bins=self.calibration_bins,
            caption=caption,
        )


class TrackedSuite(BaseModel):
    """A leaderboard split into per-modality tracks.

    Attributes:
        name: Suite identifier, used as the artifact root and echoed into output.
        tracks: The tracks, ranked and rendered in declared order.
        caption: An optional note rendered above the combined ranking and above
            every track's ``leaderboard.md``, for example to label the board a
            synthetic fixture. Presentation only: it never enters provenance.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    tracks: list[Track] = Field(min_length=1)
    caption: str | None = None

    @model_validator(mode="after")
    def _reject_duplicate_track_names(self) -> TrackedSuite:
        # A track name is both a section heading and a per-track subdirectory, so
        # a duplicate would silently overwrite one track's dump with another's.
        names = [track.name for track in self.tracks]
        if len(names) != len(set(names)):
            duplicated = sorted({name for name in names if names.count(name) > 1})
            raise ValueError(f"track names must be unique; duplicated: {duplicated}")
        return self

    def suite_for(self, track: Track) -> LeaderboardSuite:
        """The single-table suite one track is run and written as.

        It is named ``<suite>/<track>``, so a track's ``provenance.json`` says which
        board and which track it belongs to, and it carries the suite's caption.
        """
        return track.as_suite(name=f"{self.name}/{track.name}", caption=self.caption)


@dataclass(frozen=True)
class TrackResult:
    """One track's benchmark results, paired with the track that produced them."""

    track: Track
    results: tuple[BenchmarkResult, ...]


def load_tracked_suite(path: Path | str) -> TrackedSuite:
    """Load and validate a :class:`TrackedSuite` from a YAML file.

    Raises:
        ConfigurationError: if the file is missing, unparsable, not a mapping, or
            fails schema validation.
    """
    return load_yaml_model(path, TrackedSuite, noun="tracked suite")


def run_tracked_leaderboard(
    suite: TrackedSuite, *, output_dir: Path | None = None, n_jobs: int = 1
) -> list[TrackResult]:
    """Run every track's ``(config, model)`` pairs on their frozen splits.

    Each track is run through the untouched
    :func:`~tulip.evaluation.leaderboard.run_leaderboard`, so competitors within a
    track see byte-identical speaker-disjoint splits.

    Args:
        suite: The tracked leaderboard declaration.
        output_dir: When set, every config builds its splits and models here
            instead of its declared ``output_dir`` (an isolated reproduction).
        n_jobs: Competitors to train in parallel within each config; the results
            are byte-identical to the sequential run.

    Returns:
        One :class:`TrackResult` per track, in declared order.
    """
    track_results: list[TrackResult] = []
    for track in suite.tracks:
        _logger.info("tracked leaderboard %r: running track %r", suite.name, track.name)
        results = run_leaderboard(suite.suite_for(track), output_dir=output_dir, n_jobs=n_jobs)
        track_results.append(TrackResult(track=track, results=tuple(results)))
    return track_results


def render_tracked_markdown(
    track_results: Sequence[TrackResult], *, name: str, caption: str | None = None
) -> str:
    """Render the combined multi-track ranking as deterministic markdown.

    Each track becomes its own ranked section (reusing
    :func:`~tulip.evaluation.leaderboard.render_leaderboard_markdown`), so the
    combined document is byte-stable when its inputs are. ``caption``, when given,
    sits under the title, above every track.
    """
    parts = [f"# Leaderboard: {name}"]
    if caption and caption.strip():
        parts.append(caption.strip())
    for track_result in track_results:
        track = track_result.track
        parts.append(f"## Track: {track.name} ({track.task.value})")
        parts.append(render_leaderboard_markdown(track_result.results))
    return "\n\n".join(parts)


def write_tracked_leaderboard(
    track_results: Sequence[TrackResult],
    out_dir: Path | str,
    *,
    suite: TrackedSuite,
    build_dir: Path | None = None,
) -> None:
    """Write the combined ranking plus one full leaderboard per track.

    Emits ``leaderboard-tracks.md`` (deterministic, the combined ranking) at the
    root, and under ``<track>/`` exactly what
    :func:`~tulip.evaluation.leaderboard.write_leaderboard` writes for a
    single-table board: the deterministic ``leaderboard.md`` and
    ``provenance.json``, and the raw ``leaderboard.json``, which keeps
    machine-dependent timings and is therefore not byte-guaranteed. Significance is
    written separately by :func:`write_tracked_significance`.

    Args:
        track_results: The per-track results, in declared order.
        out_dir: The board directory (created if needed).
        suite: The tracked suite that produced the results.
        build_dir: Where the run built its splits, when that differs from each
            config's declared ``output_dir`` (see
            :func:`~tulip.evaluation.leaderboard.write_leaderboard`).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    markdown = render_tracked_markdown(track_results, name=suite.name, caption=suite.caption)
    write_markdown(out_dir / TRACKS_MD, markdown)

    for track_result in track_results:
        track = track_result.track
        write_leaderboard(
            track_result.results,
            out_dir / track.name,
            suite=suite.suite_for(track),
            build_dir=build_dir,
        )
    _logger.info("wrote tracked leaderboard artifacts to %s", out_dir)


def write_tracked_significance(
    track_results: Sequence[TrackResult], out_dir: Path | str, *, seed: int = 0
) -> dict[str, list[str]]:
    """Write each track's paired significance into its own directory.

    Models only pair up within a track (the same experiment, the same split), so
    this is :func:`~tulip.evaluation.leaderboard.write_significance` once per
    track, under ``<track>/``.

    Returns:
        For each track with at least one report, the experiments written.
    """
    out_dir = Path(out_dir)
    written: dict[str, list[str]] = {}
    for track_result in track_results:
        experiments = write_significance(
            track_result.results, out_dir / track_result.track.name, seed=seed
        )
        if experiments:
            written[track_result.track.name] = experiments
    return written
