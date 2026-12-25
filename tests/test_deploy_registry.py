"""Tests for the content-addressed model registry (tulip.deploy.registry_store)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from sklearn.linear_model import LogisticRegression

from tulip.core.exceptions import ConfigurationError, DataError
from tulip.deploy import HubPublication, ModelRegistry, Stage, artifact_digest
from tulip.models.persistence import save_model


def _save_model(path: Path, *, seed: int) -> Path:
    """Save a tiny fitted estimator as a persisted artifact (distinct per seed)."""
    features = [[0.0], [1.0], [float(seed)]]
    model = LogisticRegression().fit(features, ["a", "b", "a"])
    return save_model(model, path, metadata={"target": "dialect", "task": "text"})


@pytest.fixture
def model_a(tmp_path: Path) -> Path:
    return _save_model(tmp_path / "model_a", seed=1)


@pytest.fixture
def model_b(tmp_path: Path) -> Path:
    return _save_model(tmp_path / "model_b", seed=99)


class TestArtifactDigest:
    def test_is_deterministic(self, model_a: Path) -> None:
        assert artifact_digest(model_a) == artifact_digest(model_a)

    def test_changes_when_bytes_change(self, model_a: Path) -> None:
        before = artifact_digest(model_a)
        (model_a / "metadata.json").write_text("{}", encoding="utf-8")  # tamper
        assert artifact_digest(model_a) != before

    def test_missing_artifact_raises(self, tmp_path: Path) -> None:
        with pytest.raises(DataError, match="cannot digest"):
            artifact_digest(tmp_path / "nope")


class TestAdd:
    def test_records_a_self_describing_entry(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        assert entry.name == "dialect" and entry.version == "1"
        assert entry.stage is Stage.STAGING
        assert entry.digest == artifact_digest(model_a)
        assert entry.target == "dialect" and entry.task == "text"
        assert set(entry.classes) == {"a", "b"}

    def test_is_content_addressed_and_dedupes(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")
        registry.add(model_a, name="dialect", version="2")  # same bytes, new version
        artifact_dirs = list((tmp_path / "reg" / "artifacts").iterdir())
        assert len(artifact_dirs) == 1  # one stored artifact, two entries

    def test_reject_version_conflict_with_different_digest(
        self, model_a: Path, model_b: Path, tmp_path: Path
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")
        with pytest.raises(ConfigurationError, match="already exists"):
            registry.add(model_b, name="dialect", version="1")

    def test_re_add_identical_is_idempotent(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        first = registry.add(model_a, name="dialect", version="1")
        again = registry.add(model_a, name="dialect", version="1")
        assert first == again


class TestPromotionAndResolution:
    @pytest.fixture
    def registry(self, model_a: Path, model_b: Path, tmp_path: Path) -> ModelRegistry:
        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")
        registry.add(model_b, name="dialect", version="2")
        return registry

    def test_resolve_before_promotion_has_no_production(self, registry: ModelRegistry) -> None:
        with pytest.raises(DataError, match="production"):
            registry.resolve("dialect")

    def test_promote_and_resolve(self, registry: ModelRegistry) -> None:
        registry.promote("dialect", "1")
        assert registry.resolve("dialect").version == "1"
        assert registry.resolve("dialect@production").version == "1"
        assert registry.resolve("dialect@2").version == "2"  # exact version
        assert registry.resolve("dialect@staging").version == "2"  # latest staging

    def test_promoting_a_second_version_archives_the_first(self, registry: ModelRegistry) -> None:
        registry.promote("dialect", "1")
        registry.promote("dialect", "2")
        assert registry.resolve("dialect").version == "2"
        archived = {e.version for e in registry.versions_of("dialect") if e.stage is Stage.ARCHIVED}
        assert archived == {"1"}

    def test_rollback_restores_previous_production(self, registry: ModelRegistry) -> None:
        registry.promote("dialect", "1")
        registry.promote("dialect", "2")
        restored = registry.rollback("dialect")
        assert restored.version == "1"
        assert registry.resolve("dialect").version == "1"
        # v2 (the rolled-back version) is archived; there is only one production.
        production = [e for e in registry.versions_of("dialect") if e.stage is Stage.PRODUCTION]
        assert [e.version for e in production] == ["1"]

    def test_rollback_without_history_raises(self, registry: ModelRegistry) -> None:
        registry.promote("dialect", "1")
        with pytest.raises(DataError, match="roll back"):
            registry.rollback("dialect")

    def test_path_for_points_at_the_content_address(self, registry: ModelRegistry) -> None:
        entry = registry.resolve("dialect@1")
        path = registry.path_for(entry)
        assert path.name == entry.digest
        assert (path / "model.joblib").is_file()

    def test_resolve_unknown_name_raises(self, registry: ModelRegistry) -> None:
        with pytest.raises(DataError, match="no registered model"):
            registry.resolve("ghost")


class TestIndexDeterminism:
    def test_index_regenerates_byte_identically(self, model_a: Path, tmp_path: Path) -> None:
        # Same operation sequence into two registries -> byte-identical index.
        for root in ("reg_a", "reg_b"):
            registry = ModelRegistry(tmp_path / root)
            registry.add(model_a, name="dialect", version="1")
            registry.promote("dialect", "1")
        a = (tmp_path / "reg_a" / "registry.json").read_bytes()
        b = (tmp_path / "reg_b" / "registry.json").read_bytes()
        assert a == b

    def test_index_round_trips_after_reload(self, model_a: Path, tmp_path: Path) -> None:
        ModelRegistry(tmp_path / "reg").add(model_a, name="dialect", version="1")
        reopened = ModelRegistry(tmp_path / "reg")
        assert reopened.resolve("dialect@1").version == "1"


class TestRequire:
    def test_returns_the_registered_entry(self, model_a: Path, tmp_path: Path) -> None:
        from tulip.deploy._registry_model import _require

        entry = ModelRegistry(tmp_path / "reg").add(model_a, name="dialect", version="1")
        assert _require([entry], "dialect", "1") is entry

    def test_a_missing_version_names_what_is_absent(self) -> None:
        from tulip.deploy._registry_model import _require

        with pytest.raises(DataError, match=r"^dialect@2 is not registered$"):
            _require([], "dialect", "2")


class TestRegistryErrorBranches:
    def test_promote_an_unregistered_version_raises(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        with pytest.raises(DataError, match="not registered"):
            registry.promote("ghost", "1")

    def test_resolve_an_unknown_reference_raises(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")
        with pytest.raises(DataError, match="does not match"):
            registry.resolve("dialect@999")

    def test_promoting_the_same_version_twice_stays_production(
        self, model_a: Path, tmp_path: Path
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")
        first = registry.promote("dialect", "1")
        again = registry.promote("dialect", "1")  # already production: a no-op path
        assert first.stage is Stage.PRODUCTION
        assert again.stage is Stage.PRODUCTION

    def test_reading_a_sidecar_without_metadata_raises(self, tmp_path: Path) -> None:
        # artifact_digest already requires metadata.json, so _read_sidecar's guard is
        # reached directly rather than through add().
        registry = ModelRegistry(tmp_path / "reg")
        with pytest.raises(DataError, match="not a model artifact"):
            registry._read_sidecar(tmp_path / "no_metadata_here")

    def test_a_registry_index_without_entries_key_raises(self, tmp_path: Path) -> None:
        root = tmp_path / "reg"
        root.mkdir(parents=True)
        (root / "registry.json").write_text('{"history": {}}', encoding="utf-8")
        with pytest.raises(DataError, match="not a tulip registry index"):
            ModelRegistry(root).entries()

    def test_a_schema_invalid_registry_index_raises(self, tmp_path: Path) -> None:
        root = tmp_path / "reg"
        root.mkdir(parents=True)
        (root / "registry.json").write_text('{"entries": [{"bad": "entry"}]}', encoding="utf-8")
        with pytest.raises(DataError, match="not a valid"):
            ModelRegistry(root).entries()


class TestPublications:
    def test_an_index_from_before_publications_still_loads(
        self, model_a: Path, tmp_path: Path
    ) -> None:
        import json

        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")
        index_path = tmp_path / "reg" / "registry.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for entry in index["entries"]:
            del entry["publications"]
        index_path.write_text(json.dumps(index), encoding="utf-8")

        assert registry.resolve("dialect@1").publications == ()

    def test_recording_on_an_unregistered_version_raises(self, tmp_path: Path) -> None:
        publication = HubPublication(
            repo_id="someone/x", tag="dialect-1", commit="0" * 40, url="https://hf.co/someone/x"
        )
        with pytest.raises(DataError, match="is not registered"):
            ModelRegistry(tmp_path / "reg").record_publication("dialect", "1", publication)

    def test_each_repository_and_tag_is_recorded_once(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")

        def published(repo_id: str, commit: str) -> HubPublication:
            return HubPublication(
                repo_id=repo_id, tag="dialect-1", commit=commit, url=f"https://hf.co/{repo_id}"
            )

        registry.record_publication("dialect", "1", published("a/x", "1" * 40))
        registry.record_publication("dialect", "1", published("b/y", "2" * 40))
        registry.record_publication("dialect", "1", published("a/x", "3" * 40))

        recorded = registry.resolve("dialect@1").publications
        assert [(p.repo_id, p.commit[0]) for p in recorded] == [("b/y", "2"), ("a/x", "3")]


def _artifact_folders(registry: ModelRegistry) -> list[str]:
    """Every name in the artifacts folder, temporary folders included."""
    return sorted(entry.name for entry in (registry.root / "artifacts").iterdir())


class TestVerifiedPath:
    def test_returns_the_path_of_an_intact_artifact(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        assert registry.verified_path(entry) == registry.path_for(entry)

    def test_refuses_a_tampered_model(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        stored = registry.path_for(entry) / "model.joblib"
        stored.write_bytes(stored.read_bytes() + b"tampered")
        found = artifact_digest(registry.path_for(entry))
        with pytest.raises(DataError, match="dialect@1") as caught:
            registry.verified_path(entry)
        message = str(caught.value)
        assert entry.digest[:12] in message and found[:12] in message
        assert "add the same model again" in message.lower()

    def test_refuses_an_artifact_with_a_missing_file(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        (registry.path_for(entry) / "model.joblib").unlink()
        with pytest.raises(DataError, match=r"dialect@1: the stored artifact is incomplete"):
            registry.verified_path(entry)


class TestStoredArtifactIntegrity:
    def test_add_leaves_only_the_digest_folder(self, model_a: Path, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        assert _artifact_folders(registry) == [entry.digest]

    def test_re_adding_repairs_a_tampered_copy(
        self, model_a: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        stored = registry.path_for(entry) / "model.joblib"
        stored.write_bytes(b"truncated")
        with caplog.at_level("WARNING", logger="tulip"):
            again = registry.add(model_a, name="dialect", version="1")
        assert again == entry
        assert registry.verified_path(entry) == registry.path_for(entry)
        assert "does not match its digest" in caplog.text
        assert _artifact_folders(registry) == [entry.digest]

    def test_a_partial_copy_left_by_a_crash_is_replaced(
        self, model_a: Path, tmp_path: Path
    ) -> None:
        # A folder holding only the sidecar, as an interrupted copy used to leave.
        registry = ModelRegistry(tmp_path / "reg")
        digest = artifact_digest(model_a)
        partial = registry.root / "artifacts" / digest
        partial.mkdir(parents=True)
        (partial / "metadata.json").write_bytes((model_a / "metadata.json").read_bytes())
        entry = registry.add(model_a, name="dialect", version="1")
        assert registry.verified_path(entry) == partial
        assert _artifact_folders(registry) == [digest]

    def test_an_intact_copy_is_not_copied_again(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        registry.add(model_a, name="dialect", version="1")

        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("an intact artifact was copied again")

        monkeypatch.setattr("tulip.deploy.registry_store.shutil.copy2", refuse)
        registry.add(model_a, name="dialect", version="1")
        registry.add(model_a, name="dialect", version="2")

    def test_a_source_changed_during_the_copy_is_refused(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import shutil

        registry = ModelRegistry(tmp_path / "reg")
        real_copy = shutil.copy2

        def copy_then_damage(source: Path, target: Path) -> object:
            result = real_copy(source, target)
            if Path(target).name == "model.joblib":
                Path(target).write_bytes(b"changed underneath")
            return result

        monkeypatch.setattr("tulip.deploy.registry_store.shutil.copy2", copy_then_damage)
        with pytest.raises(DataError, match="changed while they were being copied"):
            registry.add(model_a, name="dialect", version="1")
        assert _artifact_folders(registry) == []
        assert registry.entries() == []

    def test_a_failed_repair_puts_the_old_folder_back(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        stored = registry.path_for(entry) / "model.joblib"
        stored.write_bytes(b"broken")
        real_rename = Path.rename

        def fail_staging_rename(self: Path, target: Path) -> Path:
            if self.name.endswith(".tmp"):
                raise OSError("rename refused")
            return real_rename(self, target)

        monkeypatch.setattr(Path, "rename", fail_staging_rename)
        with pytest.raises(OSError, match="rename refused"):
            registry.add(model_a, name="dialect", version="1")
        assert stored.read_bytes() == b"broken"
        assert _artifact_folders(registry) == [entry.digest]

    def test_a_briefly_held_old_folder_is_still_deleted(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Windows can hold a just-deleted file for a moment, so the first delete
        # of the replaced folder fails and a retry is needed.
        import shutil

        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        (registry.path_for(entry) / "model.joblib").write_bytes(b"broken")
        real_rmtree = shutil.rmtree
        refused: list[str] = []

        def held_once(path: Path, ignore_errors: bool = False) -> None:
            if Path(path).name.endswith(".old") and not refused:
                refused.append(Path(path).name)
                return  # nothing deleted, error ignored, as rmtree does
            real_rmtree(path, ignore_errors=ignore_errors)

        monkeypatch.setattr("tulip.deploy.registry_store.shutil.rmtree", held_once)
        monkeypatch.setattr("tulip._serialize.HOLD_DELAYS", (0.0, 0.0))
        registry.add(model_a, name="dialect", version="1")
        assert refused
        assert _artifact_folders(registry) == [entry.digest]

    def test_a_folder_that_stays_held_is_left_with_a_warning(
        self,
        model_a: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        (registry.path_for(entry) / "model.joblib").write_bytes(b"broken")

        def always_held(path: Path, ignore_errors: bool = False) -> None:
            return None

        monkeypatch.setattr("tulip.deploy.registry_store.shutil.rmtree", always_held)
        monkeypatch.setattr("tulip._serialize.HOLD_DELAYS", (0.0, 0.0))
        with caplog.at_level("WARNING", logger="tulip"):
            registry.add(model_a, name="dialect", version="1")
        assert registry.verified_path(entry) == registry.path_for(entry)
        assert "safe to delete by hand" in caplog.text

    def test_repair_works_when_the_stored_path_is_near_the_length_limit(
        self, model_a: Path, tmp_path: Path
    ) -> None:
        # The temporary folders must be no longer than the final one, or a repair
        # under a deep registry root fails on Windows, which caps paths at 260.
        digest = artifact_digest(model_a)
        tail = len(f"/artifacts/{digest}/metadata.json")
        room = 250 - len(str(tmp_path)) - tail
        if room < 4:
            pytest.skip("the temporary folder is already too deep for this check")
        registry = ModelRegistry(tmp_path / ("r" * (room - 1)))
        entry = registry.add(model_a, name="dialect", version="1")
        (registry.path_for(entry) / "model.joblib").write_bytes(b"broken")
        registry.add(model_a, name="dialect", version="1")
        assert registry.verified_path(entry) == registry.path_for(entry)
        assert _artifact_folders(registry) == [entry.digest]

    def test_temporary_folders_are_never_longer_than_the_digest_folder(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The same guarantee as the test above, checked on every platform.
        import shutil

        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
        (registry.path_for(entry) / "model.joblib").write_bytes(b"broken")
        names: list[str] = []
        real_copy, real_rename = shutil.copy2, Path.rename

        def copy(source: Path, target: Path) -> object:
            names.append(Path(target).parent.name)
            return real_copy(source, target)

        def rename(self: Path, target: Path) -> Path:
            names.extend([self.name, Path(target).name])
            return real_rename(self, target)

        monkeypatch.setattr("tulip.deploy.registry_store.shutil.copy2", copy)
        monkeypatch.setattr(Path, "rename", rename)
        registry.add(model_a, name="dialect", version="1")
        temporary = {name for name in names if name != entry.digest}
        assert {name[-4:] for name in temporary} == {".tmp", ".old"}
        assert all(len(name) < len(entry.digest) for name in temporary)

    def test_a_briefly_held_rename_is_retried(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        real_rename = Path.rename
        refused: list[str] = []

        def held_once(self: Path, target: Path) -> Path:
            if self.name.endswith(".tmp") and not refused:
                refused.append(self.name)
                raise PermissionError("a virus scanner holds model.joblib")
            return real_rename(self, target)

        monkeypatch.setattr(Path, "rename", held_once)
        monkeypatch.setattr("tulip._serialize.HOLD_DELAYS", (0.0, 0.0))
        entry = registry.add(model_a, name="dialect", version="1")
        assert refused
        assert registry.verified_path(entry) == registry.path_for(entry)
        assert _artifact_folders(registry) == [entry.digest]

    def test_a_rename_that_stays_held_fails_and_cleans_up(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "reg")
        real_rename = Path.rename

        def always_held(self: Path, target: Path) -> Path:
            if self.name.endswith(".tmp"):
                raise PermissionError("held")
            return real_rename(self, target)

        monkeypatch.setattr(Path, "rename", always_held)
        monkeypatch.setattr("tulip._serialize.HOLD_DELAYS", (0.0, 0.0))
        with pytest.raises(PermissionError):
            registry.add(model_a, name="dialect", version="1")
        assert _artifact_folders(registry) == []
        assert registry.entries() == []

    def test_a_copy_that_cannot_be_read_back_is_not_registered(
        self, model_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The staging copy checks out, but the final folder cannot be opened, as
        # when its longer path goes over the Windows limit.
        from tulip.core.exceptions import DataError as Refused
        from tulip.deploy import registry_store

        digest = artifact_digest(model_a)
        real_digest = registry_store.artifact_digest

        def unreadable_final(model_dir: Path | str) -> str:
            if Path(model_dir).name == digest:
                raise Refused("cannot digest artifact: path too long")
            return real_digest(model_dir)

        monkeypatch.setattr(registry_store, "artifact_digest", unreadable_final)
        registry = ModelRegistry(tmp_path / "reg")
        with pytest.raises(DataError, match="cannot be read back"):
            registry.add(model_a, name="dialect", version="1")
        assert registry.entries() == []
        assert _artifact_folders(registry) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_stored_artifacts_get_the_usual_folder_permissions(model_a: Path, tmp_path: Path) -> None:
    # tempfile.mkdtemp would make the folder owner-only, so a server running as
    # another user (the serve image's own user, say) could not read the model.
    umask = os.umask(0o022)
    try:
        registry = ModelRegistry(tmp_path / "reg")
        entry = registry.add(model_a, name="dialect", version="1")
    finally:
        os.umask(umask)
    assert stat.S_IMODE(registry.path_for(entry).stat().st_mode) == 0o755
