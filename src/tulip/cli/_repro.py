"""Reproducibility gate: does the suite still regenerate the committed board?

The leaderboard's headline promise is that ``leaderboard.md`` and
``provenance.json`` regenerate byte-for-byte. Today that is only ever checked by
a human running a manual diff. This module makes it a function (and, via the
CLI, a CI job): regenerate the whole suite into a scratch directory and compare
the guaranteed artifacts against the committed ones. Any hidden nondeterminism,
a moved generator default, an environment shift, or a silent metric regression
then fails loudly instead of shipping.

Both kinds of board are covered: a single-table suite, and a tracked suite whose
board holds one full leaderboard per track in a subdirectory. A board knows how to
run itself and write its artifacts; the comparison is shared and walks the
committed directory recursively.

Only the *guaranteed* artifacts are compared. ``leaderboard.json`` is
deliberately excluded at every depth: it retains wall-clock timings and is
documented as not part of the byte-identical guarantee.

When a drifted file is a JSON object (``provenance.json``, a significance
report), the report also names the top-level fields that differ. That tells an
environment change (``environment``, ``configs``, ``split``) apart from a metric
that moved in a late digit (``results``), which a reader or a CI job can then
treat differently.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Protocol

from tulip.evaluation.leaderboard import (
    LEADERBOARD_JSON,
    load_suite,
    run_leaderboard,
    write_leaderboard,
    write_significance,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tulip.evaluation.leaderboard import LeaderboardSuite
    from tulip.evaluation.tracks import TrackedSuite

__all__ = ["EXCLUDED_ARTIFACTS", "reproduce_from_scratch", "verify_reproduction"]

#: Committed artifacts NOT byte-compared: ``leaderboard.json`` retains wall-clock
#: timings and is documented as outside the byte-identical guarantee.
EXCLUDED_ARTIFACTS = frozenset({LEADERBOARD_JSON})


class _Board(Protocol):
    """A leaderboard that can regenerate its own committed artifacts."""

    @property
    def name(self) -> str:
        """The board's directory name under the artifact root."""
        ...

    def regenerate(self, fresh_dir: Path, *, build_dir: Path | None) -> None:
        """Run the suite and write every artifact into ``fresh_dir``.

        ``build_dir``, when set, isolates the build tree (splits, models) too.
        """
        ...


class _SingleBoard:
    """A single-table suite: one ranking plus its significance."""

    def __init__(self, suite: LeaderboardSuite) -> None:
        self._suite = suite

    @property
    def name(self) -> str:
        return self._suite.name

    def regenerate(self, fresh_dir: Path, *, build_dir: Path | None) -> None:
        results = run_leaderboard(self._suite, output_dir=build_dir)
        write_leaderboard(results, fresh_dir, suite=self._suite, build_dir=build_dir)
        write_significance(results, fresh_dir)


class _TrackedBoard:
    """A tracked suite: a combined ranking plus one full board per track."""

    def __init__(self, suite: TrackedSuite) -> None:
        self._suite = suite

    @property
    def name(self) -> str:
        return self._suite.name

    def regenerate(self, fresh_dir: Path, *, build_dir: Path | None) -> None:
        from tulip.evaluation.tracks import (
            run_tracked_leaderboard,
            write_tracked_leaderboard,
            write_tracked_significance,
        )

        track_results = run_tracked_leaderboard(self._suite, output_dir=build_dir)
        write_tracked_leaderboard(track_results, fresh_dir, suite=self._suite, build_dir=build_dir)
        write_tracked_significance(track_results, fresh_dir)


def _load_board(suite_path: Path, *, tracked: bool) -> _Board:
    """Load ``suite_path`` as the kind of board the caller named."""
    if tracked:
        from tulip.evaluation.tracks import load_tracked_suite

        return _TrackedBoard(load_tracked_suite(suite_path))
    return _SingleBoard(load_suite(suite_path))


def verify_reproduction(
    suite_path: Path, committed_root: Path, work_dir: Path, *, tracked: bool = False
) -> list[str]:
    """Regenerate ``suite_path`` and compare its artifacts with the committed ones.

    Regenerates the full artifact set (leaderboard + provenance + significance,
    per track for a tracked suite) into ``work_dir`` and byte-compares every
    committed file except :data:`EXCLUDED_ARTIFACTS`. A committed file that is
    missing from the fresh run, or differs, is reported as drift. Each config
    builds under its own declared ``output_dir``; use
    :func:`reproduce_from_scratch` to isolate that too.

    Args:
        suite_path: The leaderboard suite YAML to run.
        committed_root: Directory that holds the committed ``<suite>/`` artifacts
            (the ``--out`` root, e.g. ``benchmarks/results``).
        work_dir: A scratch directory to regenerate into (its contents are the
            caller's to clean up).
        tracked: Read ``suite_path`` as a tracked (multi-modality) suite.

    Returns:
        A list of human-readable drift descriptions. An empty list means the
        suite reproduced the committed board exactly.
    """
    board = _load_board(suite_path, tracked=tracked)
    return _regenerate_and_compare(board, committed_root, work_dir, build_dir=None)


def reproduce_from_scratch(
    suite_path: Path, committed_root: Path, work_dir: Path, *, tracked: bool = False
) -> list[str]:
    """Reproduce the committed board in full isolation, then match it byte-for-byte.

    Stronger than :func:`verify_reproduction`: every build artifact (splits,
    trained models) is redirected under ``work_dir`` too, so the run reads and
    writes nothing outside it. That proves the committed board depends only on the
    committed source and configs, not on any pre-existing artifacts tree, which is
    exactly what a fresh checkout in a clean container does. The provenance records
    only content digests and seeds, never an output path, so an isolated run still
    reproduces the committed board byte-for-byte on the platform that produced it.

    Args:
        suite_path: The leaderboard suite YAML to run.
        committed_root: Directory holding the committed ``<suite>/`` artifacts.
        work_dir: A scratch directory for both the build tree and the artifacts.
        tracked: Read ``suite_path`` as a tracked (multi-modality) suite.

    Returns:
        Drift descriptions; an empty list means an exact, isolated reproduction.
    """
    board = _load_board(suite_path, tracked=tracked)
    return _regenerate_and_compare(board, committed_root, work_dir, build_dir=work_dir / "build")


def _regenerate_and_compare(
    board: _Board, committed_root: Path, work_dir: Path, *, build_dir: Path | None
) -> list[str]:
    """Regenerate ``board`` and byte-compare it with the committed set.

    ``build_dir`` is where the run builds its splits, threaded to provenance so an
    isolated run reads its sizes and dataset digest from the isolated build rather
    than a stale artifacts tree.
    """
    fresh_dir = work_dir / board.name
    board.regenerate(fresh_dir, build_dir=build_dir)

    committed_dir = committed_root / board.name
    if not committed_dir.is_dir():
        return [f"no committed artifacts directory at {committed_dir}"]
    return _compare_trees(committed_dir, fresh_dir)


def _compare_trees(committed_dir: Path, fresh_dir: Path) -> list[str]:
    """Drift between every guarded committed file and its fresh counterpart.

    Files are matched by their path relative to the board, so a tracked board's
    ``audio/provenance.json`` is compared with the fresh ``audio/provenance.json``.
    """
    guarded = sorted(
        path.relative_to(committed_dir).as_posix()
        for path in committed_dir.rglob("*")
        if path.is_file() and path.name not in EXCLUDED_ARTIFACTS
    )
    drift: list[str] = []
    for name in guarded:
        fresh = fresh_dir / name
        if not fresh.is_file():
            drift.append(f"{name}: committed artifact was not regenerated")
            continue
        committed_bytes = (committed_dir / name).read_bytes()
        fresh_bytes = fresh.read_bytes()
        if committed_bytes != fresh_bytes:
            message = f"{name}: regenerated output differs from the committed artifact"
            fields = _differing_fields(committed_bytes, fresh_bytes)
            drift.append(f"{message} (in {', '.join(fields)})" if fields else message)
    return drift


def _differing_fields(committed: bytes, fresh: bytes) -> list[str]:
    """Top-level keys whose values differ, when both sides are JSON objects.

    Returns an empty list for anything else (not JSON, not an object, or equal
    as data and different only in formatting), so the caller keeps the plain
    message and no reader mistakes it for a narrower drift.
    """
    committed_data = _json_object(committed)
    fresh_data = _json_object(fresh)
    if committed_data is None or fresh_data is None:
        return []
    keys = committed_data.keys() | fresh_data.keys()
    return sorted(
        key
        for key in keys
        if key not in committed_data
        or key not in fresh_data
        or committed_data[key] != fresh_data[key]
    )


def _json_object(data: bytes) -> dict[str, Any] | None:
    """``data`` parsed as a JSON object, or ``None`` if it is not one."""
    try:
        parsed = json.loads(data)
    except (UnicodeDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None
