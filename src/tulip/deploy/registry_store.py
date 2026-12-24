"""Content-addressed model registry with a staging -> production promotion flow.

A trained model is a directory artifact (``model.joblib`` + ``metadata.json``,
see :mod:`tulip.models.persistence`) but nothing above it records *identity*: no
version, no integrity digest, and no notion of which artifact is the one in
production. This module adds that thin layer, and only that layer, reusing the
persistence format verbatim rather than re-implementing it:

* **Content addressing.** Every artifact is stored under
  ``<root>/artifacts/<sha256>/`` keyed by a SHA-256 over its bytes, so identical
  models deduplicate and bit-rot is caught as a digest mismatch rather than an
  opaque unpickle error.
* **Versioned entries.** Each ``(name, version)`` is an immutable
  :class:`RegistryEntry` recording the digest, the model class, and the labels,
  read straight from the persisted sidecar.
* **Promotion & rollback.** ``promote`` moves a version to ``production`` (the
  previous production is archived); ``rollback`` restores it in one call, using a
  per-name promotion stack so "the previous production" is unambiguous.
* **Resolution.** ``resolve("name@production")`` (or ``name@<version>``, or bare
  ``name`` for production) returns the entry, so the serving layer can bind to a
  moving target and report ``X-Model-Version`` / ``X-Model-Digest``.

The index (``<root>/registry.json``) is written with the shared deterministic
JSON writer (sorted keys, no timestamps) so the same operation sequence
reproduces byte-identical bytes, like the leaderboard provenance. That writer
replaces the file atomically, so a crash mid write never truncates the index.

Artifacts are stored the same way: each is copied into a temporary folder,
checked against its digest, and only then renamed into place, so a copy cut
short never sits under a digest it does not have. The index is still only a
claim about the bytes on disk, which can be edited or damaged later, so the
callers that load or publish an artifact (``tulip serve --registry`` and
``tulip registry push``) go through :meth:`ModelRegistry.verified_path`, which
hashes the folder again first.
"""

from __future__ import annotations

import secrets
import shutil
from pathlib import Path
from typing import Any

from tulip._jsonio import read_json_object
from tulip._serialize import retry_while_held, write_sorted_json
from tulip.core.exceptions import ConfigurationError, DataError
from tulip.deploy._registry_model import (
    _ARTIFACT_FILES,
    HubPublication,
    RegistryEntry,
    Stage,
    _by_stage,
    _find,
    _Index,
    _meta,
    _require,
    _restage,
    _with_publication,
    artifact_digest,
)
from tulip.models.persistence import METADATA_FILENAME
from tulip.utils.logging import get_logger

__all__ = [
    "REGISTRY_INDEX_NAME",
    "HubPublication",
    "ModelRegistry",
    "RegistryEntry",
    "Stage",
    "artifact_digest",
]

logger = get_logger(__name__)

#: Index file name written under the registry root.
REGISTRY_INDEX_NAME = "registry.json"
#: Sub-directory holding the content-addressed artifacts.
_ARTIFACTS_DIR = "artifacts"


class ModelRegistry:
    """A content-addressed store of versioned models with a promotion flow.

    Args:
        root: Directory holding the index and the content-addressed artifacts;
            created on first write.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    # ---------------------------------------------------------------- public

    def add(
        self,
        model_dir: Path | str,
        *,
        name: str,
        version: str,
        stage: Stage = Stage.STAGING,
        metrics: dict[str, float] | None = None,
    ) -> RegistryEntry:
        """Register a persisted model artifact under ``(name, version)``.

        Copies the artifact into content-addressed storage (deduplicating on
        digest) and appends an entry. Re-adding the identical artifact under the
        same ``(name, version)`` is idempotent, and repairs the stored copy if it
        no longer matches its digest.

        Raises:
            DataError: if ``model_dir`` is not a valid artifact.
            ConfigurationError: if ``(name, version)`` already exists with a
                *different* digest.
        """
        digest = artifact_digest(model_dir)
        sidecar = self._read_sidecar(model_dir)
        index = self._load_index()
        existing = _find(index.entries, name, version)
        if existing is not None:
            if existing.digest != digest:
                raise ConfigurationError(
                    f"{name}@{version} already exists with digest {existing.digest[:12]}; "
                    f"refusing to overwrite with {digest[:12]}"
                )
            self._store_artifact(model_dir, digest)
            return existing

        self._store_artifact(model_dir, digest)
        entry = RegistryEntry(
            name=name,
            version=version,
            digest=digest,
            stage=stage,
            model_class=str(sidecar.get("model_class", "unknown")),
            tulip_version=str(sidecar.get("tulip_version", "unknown")),
            target=_meta(sidecar, "target"),
            task=_meta(sidecar, "task"),
            classes=tuple(str(label) for label in sidecar.get("classes") or ()),
            metrics=metrics,
        )
        index.entries.append(entry)
        if stage is Stage.PRODUCTION:
            index = self._apply_promotion(index, name, version)
        self._save_index(index)
        logger.info("registered %s@%s (%s) digest=%s", name, version, stage.value, digest[:12])
        return _require(index.entries, name, version)

    def promote(self, name: str, version: str, *, stage: Stage = Stage.PRODUCTION) -> RegistryEntry:
        """Move ``(name, version)`` to ``stage``.

        Promoting to ``production`` archives the current production version of
        ``name`` and records the move on the promotion stack (so it can be rolled
        back). Promoting to ``staging``/``archived`` just relabels the entry.

        Raises:
            DataError: if ``(name, version)`` is not registered.
        """
        index = self._load_index()
        _require(index.entries, name, version)
        if stage is Stage.PRODUCTION:
            index = self._apply_promotion(index, name, version)
        else:
            index.entries = [
                entry.model_copy(update={"stage": stage})
                if entry.name == name and entry.version == version
                else entry
                for entry in index.entries
            ]
        self._save_index(index)
        logger.info("promoted %s@%s to %s", name, version, stage.value)
        return _require(index.entries, name, version)

    def rollback(self, name: str) -> RegistryEntry:
        """Restore the previous production version of ``name`` in one step.

        Archives the current production version and re-promotes the one below it
        on the promotion stack.

        Raises:
            DataError: if ``name`` has no earlier production version to restore.
        """
        index = self._load_index()
        stack = index.history.get(name, [])
        if len(stack) < 2:
            raise DataError(f"{name} has no previous production version to roll back to")
        current = stack.pop()  # archive the version currently in production
        previous = stack[-1]
        index.entries = [
            _restage(entry, name, current=current, previous=previous) for entry in index.entries
        ]
        self._save_index(index)
        logger.info("rolled %s back to %s", name, previous)
        return _require(index.entries, name, previous)

    def record_publication(
        self, name: str, version: str, publication: HubPublication
    ) -> RegistryEntry:
        """Record that ``(name, version)`` was published to the Hub.

        A record for the same repository and tag replaces the earlier one.

        Raises:
            DataError: if ``(name, version)`` is not registered.
        """
        index = self._load_index()
        index.entries = _with_publication(index.entries, name, version, publication)
        self._save_index(index)
        logger.info(
            "recorded %s@%s on the Hub at %s (%s)",
            name,
            version,
            publication.repo_id,
            publication.tag,
        )
        return _require(index.entries, name, version)

    def resolve(self, reference: str) -> RegistryEntry:
        """Resolve a reference to a registered entry.

        Accepts ``name`` (the production version), ``name@production`` /
        ``name@staging`` / ``name@archived`` (a stage; staging/archived pick the
        most recently added), or ``name@<version>`` (an exact version).

        Raises:
            DataError: if nothing matches the reference.
        """
        name, _, qualifier = reference.partition("@")
        entries = [entry for entry in self._load_index().entries if entry.name == name]
        if not entries:
            raise DataError(f"no registered model named {name!r}")
        if not qualifier or qualifier == Stage.PRODUCTION.value:
            return _by_stage(entries, Stage.PRODUCTION, reference)
        if qualifier in (Stage.STAGING.value, Stage.ARCHIVED.value):
            return _by_stage(entries, Stage(qualifier), reference)
        exact = _find(entries, name, qualifier)
        if exact is None:
            raise DataError(f"{reference} does not match any registered version")
        return exact

    def path_for(self, entry: RegistryEntry) -> Path:
        """Return the content-addressed artifact directory for ``entry``.

        The path is not checked. Use :meth:`verified_path` before loading or
        publishing what is there.
        """
        return self.root / _ARTIFACTS_DIR / entry.digest

    def verified_path(self, entry: RegistryEntry) -> Path:
        """Return ``entry``'s artifact directory after checking its bytes.

        Hashes the stored files again and compares them with the digest the index
        recorded, so a model edited, damaged or only partly copied since it was
        added is refused before anything unpickles or uploads it.

        Raises:
            DataError: if a file is missing or unreadable, or the files hash to a
                different digest.
        """
        path = self.path_for(entry)
        label = f"{entry.name}@{entry.version}"
        try:
            found = artifact_digest(path)
        except DataError as exc:
            raise DataError(
                f"{label}: the stored artifact is incomplete ({exc}); "
                "add the same model again to restore it"
            ) from exc
        if found != entry.digest:
            raise DataError(
                f"{label}: the files in {path} hash to {found[:12]}, not the registered "
                f"digest {entry.digest[:12]}; the artifact was changed or damaged after "
                "it was added. Add the same model again to restore it"
            )
        return path

    def entries(self) -> list[RegistryEntry]:
        """Every registered entry, in registration order."""
        return list(self._load_index().entries)

    def versions_of(self, name: str) -> list[RegistryEntry]:
        """Every registered version of ``name``, in registration order."""
        return [entry for entry in self._load_index().entries if entry.name == name]

    # --------------------------------------------------------------- internal

    def _apply_promotion(self, index: _Index, name: str, version: str) -> _Index:
        """Archive the current production of ``name`` and promote ``version``."""
        stack = index.history.setdefault(name, [])
        current = stack[-1] if stack else None
        if current == version:
            return index  # already in production; nothing to do
        index.entries = [
            _restage(entry, name, current=current, previous=version) for entry in index.entries
        ]
        stack.append(version)
        return index

    def _store_artifact(self, model_dir: Path | str, digest: str) -> None:
        """Make ``<root>/artifacts/<digest>/`` hold a verified copy of the artifact.

        An existing folder is kept only if its files still hash to ``digest``.
        Otherwise (a copy cut short, or files changed by hand) it is replaced. The
        copy is built in a temporary sibling folder and checked before it is
        renamed into place, so the digest folder never holds a partial copy.

        Raises:
            DataError: if the source files changed while they were being copied.
        """
        artifacts = self.root / _ARTIFACTS_DIR
        destination = artifacts / digest
        if destination.exists():
            if _digest_or_none(destination) == digest:
                return  # content-addressed and verified: the same bytes are stored
            logger.warning(
                "stored artifact %s does not match its digest; replacing it with a fresh copy",
                destination,
            )
        artifacts.mkdir(parents=True, exist_ok=True)
        staging = _temporary_name(artifacts, ".tmp")
        # A plain mkdir, not tempfile.mkdtemp: mkdtemp makes the folder owner-only
        # (0o700), so a service running as another user could not read the model.
        staging.mkdir()
        try:
            source = Path(model_dir)
            for name in _ARTIFACT_FILES:
                shutil.copy2(source / name, staging / name)
            copied = artifact_digest(staging)
            if copied != digest:
                raise DataError(
                    f"the model files in {source} changed while they were being copied "
                    f"(expected {digest[:12]}, copied {copied[:12]}); add the model again"
                )
            _swap_into_place(staging, destination)
        finally:
            _discard(staging)  # already gone after a successful swap
        # The copy was checked in its short-named staging folder. Check it again
        # under its final, longer name, which Windows may be unable to open.
        if _digest_or_none(destination) != digest:
            _discard(destination)
            raise DataError(
                f"the artifact stored at {destination} cannot be read back. On Windows "
                "this happens when a path is longer than 260 characters and long paths "
                "are turned off; use a registry root with a shorter path"
            )

    def _read_sidecar(self, model_dir: Path | str) -> dict[str, Any]:
        """Read a persisted artifact's ``metadata.json`` as a dict."""
        path = Path(model_dir) / METADATA_FILENAME
        # add() digests the artifact first via artifact_digest, which already reads
        # metadata.json and fails if it is absent, so this guard is unreachable
        # through the one public caller; kept so a direct call still fails cleanly.
        if not path.is_file():  # pragma: no cover
            raise DataError(f"{Path(model_dir)} is not a model artifact (no {METADATA_FILENAME})")
        return read_json_object(path, what="model sidecar")

    def _index_path(self) -> Path:
        return self.root / REGISTRY_INDEX_NAME

    def _load_index(self) -> _Index:
        path = self._index_path()
        if not path.is_file():
            return _Index()
        from pydantic import ValidationError

        data = read_json_object(path, what="registry index")
        if "entries" not in data:
            raise DataError(f"{path} is not a tulip registry index")
        try:
            return _Index.model_validate(data)
        except ValidationError as exc:
            raise DataError(f"{path} is not a valid tulip registry index: {exc}") from exc

    def _save_index(self, index: _Index) -> None:
        write_sorted_json(self._index_path(), index.model_dump(mode="json"))


def _digest_or_none(directory: Path) -> str | None:
    """Return ``directory``'s artifact digest, or ``None`` if it cannot be read."""
    try:
        return artifact_digest(directory)
    except DataError:
        return None


def _swap_into_place(staging: Path, destination: Path) -> None:
    """Rename the ``staging`` folder to ``destination``, replacing any old one.

    A folder cannot be renamed onto an existing one on every platform, so an old
    ``destination`` is first renamed aside, then deleted once the new copy is in
    place. If the final rename fails, the old folder is moved back.
    """
    if not destination.exists():
        _rename_when_free(staging, destination)
        return
    aside = _temporary_name(destination.parent, ".old")
    _rename_when_free(destination, aside)
    try:
        _rename_when_free(staging, destination)
    except BaseException:
        _rename_when_free(aside, destination)
        raise
    _discard(aside)


def _temporary_name(folder: Path, suffix: str) -> Path:
    """A fresh dot-prefixed name in ``folder`` for a temporary folder.

    Kept shorter than a digest, so a temporary path is never longer than the
    final ``artifacts/<digest>/`` path and stays within the Windows path length
    limit wherever the final path does.
    """
    return folder / f".{secrets.token_hex(6)}{suffix}"


def _rename_when_free(source: Path, target: Path) -> None:
    """Rename ``source`` to ``target``, retrying briefly while a file is held.

    On Windows a folder holding a file that was just written or read (often by
    a virus scanner) cannot be renamed for a moment.
    """
    retry_while_held(lambda: source.rename(target))


def _discard(folder: Path) -> None:
    """Delete ``folder``, retrying briefly while a file in it is held.

    Leaving a temporary folder behind is harmless (the registry never reads dot
    folders), so one that stays held is reported and left rather than failing.
    """

    def remove() -> None:
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            raise PermissionError(f"{folder} is still held")

    try:
        retry_while_held(remove)
    except PermissionError:
        logger.warning("could not delete the folder %s; it is safe to delete by hand", folder)
