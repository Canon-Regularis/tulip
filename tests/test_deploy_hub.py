"""Tests for pushing registered models to the Hugging Face Hub (fully offline).

The Hub is replaced by a small in-memory model repository that keeps commits,
the main branch, and tags, so the tests can check what each tag holds after a
series of pushes, not just which calls were made.
"""

from __future__ import annotations

import inspect
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

from conftest import block_imports
from tulip.core.exceptions import ConfigurationError, DataError, MissingDependencyError
from tulip.deploy import HubPublication, ModelRegistry, hub_readme, hub_tag, push_to_hub
from tulip.evaluation import ModelCardSpec
from tulip.evaluation.model_card_spec import ETHICS_NOTICE, PROFILING_NOTICE
from tulip.models.persistence import save_model

runner = CliRunner()

_REPO = "someone/tulip-dia"

#: A spec that is complete enough to publish.
_SPEC = ModelCardSpec(
    license="cc-by-nc-4.0",
    intended_use="Research on dialect texts.",
    training_data="Forty made-up texts.",
    evaluation_data="Ten made-up texts by other speakers.",
    limitations="It knows two classes.",
)


@dataclass(frozen=True)
class _Add:
    path_in_repo: str
    path_or_fileobj: Any


@dataclass(frozen=True)
class _Delete:
    path_in_repo: str


def _content(source: Any) -> bytes:
    if isinstance(source, bytes):
        return source
    return Path(source).read_bytes()  # a path to a local artifact file


class _FakeHfApi:
    """An in-memory Hub model repository that records every call.

    It has no ``upload_folder`` or ``upload_file``: a push must be one
    ``create_commit``, so going back to the old two-upload flow fails loudly.
    """

    last: ClassVar[_FakeHfApi | None] = None
    # Shared across instances so successive pushes see the same repository.
    commits: ClassVar[dict[str, dict[str, bytes]]] = {}
    titles: ClassVar[dict[str, str]] = {}
    main: ClassVar[str | None] = None
    tags: ClassVar[dict[str, str]] = {}
    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self) -> None:
        _FakeHfApi.last = self

    @classmethod
    def reset(cls) -> None:
        cls.commits = {}
        cls.titles = {}
        cls.main = None
        cls.tags = {}
        cls.calls = []

    @classmethod
    def tree(cls, revision: str) -> dict[str, bytes]:
        commit = cls.tags.get(revision, revision)
        return cls.commits[commit]

    @classmethod
    def call_names(cls) -> list[str]:
        return [name for name, _ in cls.calls]

    @classmethod
    def commit_to_main(cls, files: dict[str, bytes], title: str = "by hand") -> str:
        oid = f"{len(cls.commits):040x}"
        cls.commits[oid] = files
        cls.titles[oid] = title
        cls.main = oid
        return oid

    def create_repo(self, repo_id: str, **kwargs: Any) -> str:
        _FakeHfApi.calls.append(("create_repo", {"repo_id": repo_id, **kwargs}))
        if _FakeHfApi.main is None:
            # A new Hub repository starts with one commit holding .gitattributes.
            self.commit_to_main({".gitattributes": b"*.joblib filter=lfs\n"}, "initial commit")
        return f"https://huggingface.co/{repo_id}"

    def list_repo_refs(self, repo_id: str, **kwargs: Any) -> Any:
        _FakeHfApi.calls.append(("list_repo_refs", {"repo_id": repo_id, **kwargs}))
        return types.SimpleNamespace(
            tags=[types.SimpleNamespace(name=name) for name in _FakeHfApi.tags]
        )

    def list_repo_files(self, repo_id: str, **kwargs: Any) -> list[str]:
        _FakeHfApi.calls.append(("list_repo_files", {"repo_id": repo_id, **kwargs}))
        assert _FakeHfApi.main is not None
        return sorted(_FakeHfApi.commits[_FakeHfApi.main])

    def list_repo_commits(self, repo_id: str, **kwargs: Any) -> list[Any]:
        _FakeHfApi.calls.append(("list_repo_commits", {"repo_id": repo_id, **kwargs}))
        newest = _FakeHfApi.tags[kwargs["revision"]]
        return [types.SimpleNamespace(commit_id=newest, title=_FakeHfApi.titles[newest])]

    def create_commit(self, repo_id: str, **kwargs: Any) -> Any:
        _FakeHfApi.calls.append(("create_commit", {"repo_id": repo_id, **kwargs}))
        assert _FakeHfApi.main is not None
        files = dict(_FakeHfApi.commits[_FakeHfApi.main])
        for operation in kwargs["operations"]:
            if isinstance(operation, _Add):
                files[operation.path_in_repo] = _content(operation.path_or_fileobj)
            else:
                del files[operation.path_in_repo]
        if files == _FakeHfApi.commits[_FakeHfApi.main]:
            # Like the real Hub, a commit that changes nothing is skipped and
            # the current head is returned.
            return types.SimpleNamespace(oid=_FakeHfApi.main)
        return types.SimpleNamespace(oid=self.commit_to_main(files, kwargs["commit_message"]))

    def create_tag(self, repo_id: str, **kwargs: Any) -> None:
        _FakeHfApi.calls.append(("create_tag", {"repo_id": repo_id, **kwargs}))
        if kwargs["tag"] in _FakeHfApi.tags:
            raise OSError(f"tag {kwargs['tag']} already exists")
        _FakeHfApi.tags[kwargs["tag"]] = kwargs["revision"]

    def delete_tag(self, repo_id: str, **kwargs: Any) -> None:
        _FakeHfApi.calls.append(("delete_tag", {"repo_id": repo_id, **kwargs}))
        del _FakeHfApi.tags[kwargs["tag"]]


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> type[_FakeHfApi]:
    _FakeHfApi.reset()
    module = types.SimpleNamespace(
        HfApi=_FakeHfApi, CommitOperationAdd=_Add, CommitOperationDelete=_Delete
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return _FakeHfApi


def _model_dir(tmp_path: Path, name: str, labels: tuple[str, str]) -> Path:
    model = LogisticRegression().fit([[0.0], [1.0]], list(labels))
    return save_model(model, tmp_path / name, metadata={"target": "dialect", "task": "text"})


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    store = ModelRegistry(tmp_path / "registry")
    store.add(
        _model_dir(tmp_path, "model", ("a", "b")),
        name="dia",
        version="1",
        metrics={"f1_macro": 0.912345},
    )
    return store


def _add_second_version(registry: ModelRegistry, tmp_path: Path) -> None:
    registry.add(_model_dir(tmp_path, "model2", ("a", "c")), name="dia", version="2")


def test_push_is_one_commit_tagged_with_the_version(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    publication = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)

    entry = registry.resolve("dia@1")
    assert fake_hub.call_names().count("create_commit") == 1
    create_repo = fake_hub.calls[0]
    assert create_repo == (
        "create_repo",
        {"repo_id": _REPO, "private": True, "exist_ok": True, "repo_type": "model"},
    )
    commit_call = dict(fake_hub.calls)["create_commit"]
    assert entry.digest[:12] in commit_call["commit_message"]
    added = {op.path_in_repo for op in commit_call["operations"] if isinstance(op, _Add)}
    assert added == {"model.joblib", "metadata.json", "README.md"}

    # The tag points at the exact commit that push made.
    assert publication == HubPublication(
        repo_id=_REPO,
        tag="dia-1",
        commit=fake_hub.main or "",
        url=f"https://huggingface.co/{_REPO}",
    )
    assert fake_hub.tags == {"dia-1": fake_hub.main}
    tagged = fake_hub.tree("dia-1")
    artifact = registry.path_for(entry)
    assert tagged["model.joblib"] == (artifact / "model.joblib").read_bytes()
    assert tagged["metadata.json"] == (artifact / "metadata.json").read_bytes()


def test_the_readme_pins_the_snippet_to_the_tag(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)

    entry = registry.resolve("dia@1")
    readme = fake_hub.tree("dia-1")["README.md"].decode("utf-8")
    assert "library_name: tulip" in readme
    assert entry.digest in readme
    assert "## Registry provenance" in readme
    assert "- Hub tag: `dia-1`" in readme
    assert "| `f1_macro` | 0.9123 |" in readme
    assert "No evaluation reports available." not in readme
    # This artifact was saved with save_model, so it loads through load_model,
    # and the download is pinned to this version's tag, not the moving head.
    assert f'snapshot_download("{_REPO}", revision="dia-1")' in readme
    assert "load_model" in readme
    assert "DialectClassifier.load" not in readme


def _assert_warned_before_the_snippet(readme: str) -> None:
    warning = readme.index("**Only load this model if you trust its publisher.**")
    assert readme.index("## Usage") < warning < readme.index("snapshot_download")
    text = " ".join(readme[warning:].split())
    assert "pickle" in text
    assert "loading a pickle can run any code it contains" in text


def test_the_pushed_readme_warns_about_pickles_before_the_snippet(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    readme = fake_hub.tree("dia-1")["README.md"].decode("utf-8")
    assert "load_model(path)" in readme
    _assert_warned_before_the_snippet(readme)


def test_a_classifier_snippet_is_pinned_to_the_tag_too(tmp_path: Path) -> None:
    # An artifact saved by DialectClassifier.save loads through the facade, and
    # that snippet must download the version's tag as well.
    model = LogisticRegression().fit([[0.0], [1.0]], ["a", "b"])
    model_dir = save_model(
        model, tmp_path / "clf", metadata={"kind": "DialectClassifier", "task": "text"}
    )
    store = ModelRegistry(tmp_path / "registry")
    entry = store.add(model_dir, name="dia", version="1")
    readme = hub_readme(entry, store.path_for(entry), _SPEC, repo_id=_REPO, revision="dia-1")
    assert "DialectClassifier.load(path)" in readme
    assert f'snapshot_download("{_REPO}", revision="dia-1")' in readme
    assert f'snapshot_download("{_REPO}")' not in readme
    _assert_warned_before_the_snippet(readme)


def test_two_versions_leave_two_tags_each_holding_only_its_own_files(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], tmp_path: Path
) -> None:
    _add_second_version(registry, tmp_path)
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    push_to_hub(registry, "dia@2", repo_id=_REPO, spec=_SPEC)

    assert set(fake_hub.tags) == {"dia-1", "dia-2"}
    assert fake_hub.tags["dia-1"] != fake_hub.tags["dia-2"]
    for version in ("1", "2"):
        tag = f"dia-{version}"
        tree = fake_hub.tree(tag)
        artifact = registry.path_for(registry.resolve(f"dia@{version}"))
        assert set(tree) == {".gitattributes", "model.joblib", "metadata.json", "README.md"}
        assert tree["model.joblib"] == (artifact / "model.joblib").read_bytes()
        readme = tree["README.md"].decode("utf-8")
        assert f'snapshot_download("{_REPO}", revision="{tag}")' in readme
    # The head of the repository is the newest push.
    assert fake_hub.main == fake_hub.tags["dia-2"]


def test_a_push_deletes_every_file_the_version_does_not_hold(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    fake_hub().create_repo(_REPO)
    # A file an older artifact had, and one added by hand on the Hub.
    head = dict(fake_hub.tree(fake_hub.main or ""))
    fake_hub.commit_to_main(head | {"old_weights.bin": b"stale", "notes/extra.txt": b"by hand"})
    fake_hub.calls.clear()

    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)

    tree = fake_hub.tree("dia-1")
    assert set(tree) == {".gitattributes", "model.joblib", "metadata.json", "README.md"}
    assert tree[".gitattributes"] == b"*.joblib filter=lfs\n"
    commit_call = dict(fake_hub.calls)["create_commit"]
    deleted = {op.path_in_repo for op in commit_call["operations"] if isinstance(op, _Delete)}
    assert deleted == {"old_weights.bin", "notes/extra.txt"}


def test_an_existing_tag_is_refused_before_anything_changes(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    head, tags = fake_hub.main, dict(fake_hub.tags)

    with pytest.raises(DataError, match=r"already has tag 'dia-1'.*--force"):
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)

    assert fake_hub.call_names().count("create_commit") == 1
    assert (fake_hub.main, fake_hub.tags) == (head, tags)
    assert len(registry.resolve("dia@1").publications) == 1


def test_force_moves_the_tag_to_the_new_commit(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    first = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    # Something else moves the head, so the forced push makes a new commit.
    fake_hub.commit_to_main(fake_hub.tree(first.commit) | {"extra.txt": b"later"})
    second = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC, force=True)

    assert second.commit not in (first.commit, None)
    assert fake_hub.tags == {"dia-1": second.commit}
    assert "extra.txt" not in fake_hub.tree("dia-1")
    # The old tag is removed only after the new commit exists, then recreated.
    names = fake_hub.call_names()
    last_commit = len(names) - 1 - names[::-1].index("create_commit")
    assert names[last_commit:] == ["create_commit", "delete_tag", "create_tag"]
    # The registry keeps one record per repository and tag: the latest.
    assert registry.resolve("dia@1").publications == (second,)


def test_an_unchanged_forced_push_keeps_one_commit_and_one_record(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    first = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    again = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC, force=True)
    # The Hub skips an empty commit, so the tag is recreated on the same one.
    assert again.commit == first.commit
    assert fake_hub.tags == {"dia-1": first.commit}
    assert registry.resolve("dia@1").publications == (again,)


def test_a_tag_holding_another_version_is_refused_even_with_force(
    fake_hub: type[_FakeHfApi], tmp_path: Path
) -> None:
    # dia-x@1 and dia@x-1 both map to the tag dia-x-1.
    store = ModelRegistry(tmp_path / "registry")
    store.add(_model_dir(tmp_path, "m1", ("a", "b")), name="dia-x", version="1")
    store.add(_model_dir(tmp_path, "m2", ("a", "c")), name="dia", version="x-1")
    push_to_hub(store, "dia-x@1", repo_id=_REPO, spec=_SPEC)
    tags = dict(fake_hub.tags)

    for force in (False, True):
        with pytest.raises(DataError, match=r"tag 'dia-x-1' holds dia-x@1, not dia@x-1"):
            push_to_hub(store, "dia@x-1", repo_id=_REPO, spec=_SPEC, force=force)
    assert fake_hub.tags == tags
    assert fake_hub.call_names().count("create_commit") == 1


def test_a_tag_made_by_hand_needs_force(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    fake_hub().create_repo(_REPO)
    fake_hub.tags["dia-1"] = fake_hub.main or ""
    with pytest.raises(DataError, match=r"has a tag not made by tulip.*--force"):
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    moved = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC, force=True)
    assert fake_hub.tags == {"dia-1": moved.commit}


class _ConnectError(Exception):
    """Stands in for httpx.ConnectError, which is not an OSError."""


def test_a_dropped_connection_while_tagging_still_names_the_commit(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], monkeypatch: pytest.MonkeyPatch
) -> None:
    def drop(self: _FakeHfApi, repo_id: str, **kwargs: Any) -> None:
        raise _ConnectError("connection reset")

    monkeypatch.setattr(_FakeHfApi, "create_tag", drop)
    with pytest.raises(DataError, match=r"as [0-9a-f]{12}, but could not tag it 'dia-1'"):
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)


def test_a_forced_push_that_loses_the_tag_says_so(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], monkeypatch: pytest.MonkeyPatch
) -> None:
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)

    def refuse(self: _FakeHfApi, repo_id: str, **kwargs: Any) -> None:
        raise OSError("500 Server Error")

    working = _FakeHfApi.create_tag
    monkeypatch.setattr(_FakeHfApi, "create_tag", refuse)
    with pytest.raises(DataError, match=r"previous tag 'dia-1' was already removed.*again"):
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC, force=True)
    assert fake_hub.tags == {}
    # A plain re-run, with tagging working again, tags the commit.
    monkeypatch.setattr(_FakeHfApi, "create_tag", working)
    retried = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    assert fake_hub.tags == {"dia-1": retried.commit}


def test_a_tag_failure_after_the_commit_names_the_commit(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: _FakeHfApi, repo_id: str, **kwargs: Any) -> None:
        raise OSError("403 Forbidden")

    monkeypatch.setattr(_FakeHfApi, "create_tag", refuse)
    with pytest.raises(DataError, match=r"committed dia@1 .* as [0-9a-f]{12}, but could not tag"):
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    # Nothing is recorded for a version that has no tag.
    assert registry.resolve("dia@1").publications == ()


@pytest.mark.parametrize("version", ["1 beta", "a..b", "1/2", "1.lock", "1.", "v1:rc"])
def test_a_version_that_cannot_be_a_tag_is_refused_before_any_hub_call(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], tmp_path: Path, version: str
) -> None:
    registry.add(_model_dir(tmp_path, "odd", ("a", "d")), name="dia", version=version)
    with pytest.raises(DataError, match="is not a valid tag"):
        push_to_hub(registry, f"dia@{version}", repo_id=_REPO, spec=_SPEC)
    assert fake_hub.calls == []


def test_a_tampered_artifact_is_refused_before_any_hub_call(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    entry = registry.resolve("dia@1")
    stored = registry.path_for(entry) / "model.joblib"
    stored.write_bytes(stored.read_bytes() + b"tampered")
    with pytest.raises(DataError, match="not the registered digest"):
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    assert fake_hub.calls == []
    assert registry.resolve("dia@1").publications == ()


def test_hub_tag_joins_the_name_and_version(registry: ModelRegistry) -> None:
    assert hub_tag(registry.resolve("dia@1")) == "dia-1"


def test_the_readme_defaults_to_the_version_tag(registry: ModelRegistry) -> None:
    entry = registry.resolve("dia@1")
    readme = hub_readme(entry, registry.path_for(entry), _SPEC, repo_id=_REPO)
    assert f'snapshot_download("{_REPO}", revision="dia-1")' in readme


def test_the_push_is_recorded_on_the_registry_entry(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], tmp_path: Path
) -> None:
    publication = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    # Read back through a fresh store, so the record is on disk, not in memory.
    reloaded = ModelRegistry(tmp_path / "registry").resolve("dia@1")
    assert reloaded.publications == (publication,)


def test_public_flag_creates_a_public_repo(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC, private=False)
    assert dict(fake_hub.calls)["create_repo"]["private"] is False


def test_readme_front_matter_carries_the_text_pipeline_tag(registry: ModelRegistry) -> None:
    entry = registry.resolve("dia@1")
    readme = hub_readme(entry, registry.path_for(entry), _SPEC, repo_id=_REPO, revision="dia-1")
    assert readme.startswith("---\n")
    assert "pipeline_tag: text-classification" in readme
    assert "language:" in readme


def _front_matter(readme: str) -> dict[str, Any]:
    _, block, _ = readme.split("---\n", 2)
    parsed = yaml.safe_load(block)
    assert isinstance(parsed, dict)
    return parsed


def test_the_readme_front_matter_holds_the_licence(registry: ModelRegistry) -> None:
    entry = registry.resolve("dia@1")
    readme = hub_readme(entry, registry.path_for(entry), _SPEC, repo_id=_REPO)
    assert _front_matter(readme) == {
        "library_name": "tulip",
        "language": ["pl"],
        "license": "cc-by-nc-4.0",
        "tags": ["dialect-identification", "polish"],
        "pipeline_tag": "text-classification",
    }


def test_a_custom_licence_and_the_datasets_reach_the_front_matter(
    registry: ModelRegistry,
) -> None:
    entry = registry.resolve("dia@1")
    spec = ModelCardSpec(
        **{
            **_SPEC.model_dump(),
            "license": "other",
            "license_name": "Corpus terms: źródło",
            "license_link": "https://example.org/terms",
            "datasets": ("someone/dialects", "someone/more"),
        }
    )
    readme = hub_readme(entry, registry.path_for(entry), spec, repo_id=_REPO)
    metadata = _front_matter(readme)
    assert metadata["license"] == "other"
    assert metadata["license_name"] == "Corpus terms: źródło"
    assert metadata["license_link"] == "https://example.org/terms"
    assert metadata["datasets"] == ["someone/dialects", "someone/more"]
    assert "- **Licence:** [Corpus terms: źródło](https://example.org/terms)" in readme


def test_the_readme_has_the_written_sections_and_the_profiling_warning(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    readme = fake_hub.tree("dia-1")["README.md"].decode("utf-8")
    assert "- **Licence:** cc-by-nc-4.0" in readme
    assert "## Intended use\n\nResearch on dialect texts." in readme
    assert "## Training data\n\nForty made-up texts." in readme
    assert "## Evaluation data\n\nTen made-up texts by other speakers." in readme
    assert "## Limitations\n\nIt knows two classes." in readme
    assert PROFILING_NOTICE in readme
    assert ETHICS_NOTICE in readme


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"license": ""}, "set license to the licence"),
        ({"license": "unknown"}, "set license to the licence"),
        ({"license": "TODO: choose"}, "replace the TODO placeholders in: license"),
        ({"limitations": "TODO: say"}, "replace the TODO placeholders in: limitations"),
        (
            {"ethical_considerations": "TODO"},
            "replace the TODO placeholders in: ethical_considerations",
        ),
        ({"intended_use": ""}, "blank sections: intended_use"),
        ({"training_data": " "}, "blank sections: training_data"),
        ({"evaluation_data": ""}, "blank sections: evaluation_data"),
        ({"limitations": "\n"}, "blank sections: limitations"),
    ],
)
def test_an_incomplete_spec_is_refused_before_any_hub_call(
    registry: ModelRegistry,
    fake_hub: type[_FakeHfApi],
    changes: dict[str, str],
    named: str,
) -> None:
    spec = ModelCardSpec(**{**_SPEC.model_dump(), **changes})
    with pytest.raises(ConfigurationError, match=named):
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=spec)
    assert fake_hub.calls == []
    assert registry.resolve("dia@1").publications == ()


def test_metadata_the_hub_rejects_is_a_clean_error(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _reject(self: _FakeHfApi, repo_id: str, **kwargs: Any) -> Any:
        raise ValueError('Invalid metadata in README.md.\n- "license" must be one of [...]')

    monkeypatch.setattr(fake_hub, "create_commit", _reject)
    with pytest.raises(DataError, match=r"license.*must be one of") as caught:
        push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    assert "https://huggingface.co/docs/hub/repositories-licenses" in str(caught.value)
    assert fake_hub.tags == {}
    assert registry.resolve("dia@1").publications == ()


def test_unknown_reference_raises_cleanly(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    with pytest.raises(DataError, match="no registered model"):
        push_to_hub(registry, "nope@9", repo_id="someone/x", spec=_SPEC)


def test_missing_dependency_names_the_hf_extra(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
    block_imports(monkeypatch, "huggingface_hub")
    # Match the install hint, not just "hf", which the module name also contains.
    with pytest.raises(MissingDependencyError, match=r"tulip-dialect\[hf\]"):
        push_to_hub(registry, "dia@1", repo_id="someone/x", spec=_SPEC)


def _spec_file(tmp_path: Path, **changes: Any) -> Path:
    """Write ``_SPEC`` as YAML, with some fields changed (``None`` drops one)."""
    fields = {**_SPEC.model_dump(mode="json", exclude_defaults=True), **changes}
    path = tmp_path / "model-card.yaml"
    path.write_text(
        yaml.safe_dump({key: value for key, value in fields.items() if value is not None}),
        encoding="utf-8",
    )
    return path


def _cli_push(tmp_path: Path, *extra: str, spec: Path | None = None) -> Any:
    from tulip.cli.app import app

    return runner.invoke(
        app,
        [
            "registry",
            "push",
            "dia@1",
            "--repo-id",
            _REPO,
            "--registry",
            str(tmp_path / "registry"),
            "--spec",
            str(spec or _spec_file(tmp_path)),
            *extra,
        ],
    )


def test_cli_registry_push_prints_the_tag(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], tmp_path: Path
) -> None:
    result = _cli_push(tmp_path)
    assert result.exit_code == 0, result.output
    assert "pushed dia@1" in result.output
    assert "as tag dia-1" in result.output


def test_cli_registry_push_without_a_spec_says_how_to_make_one(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], tmp_path: Path
) -> None:
    from tulip.cli.app import app

    result = runner.invoke(
        app,
        ["registry", "push", "dia@1", "--repo-id", _REPO, "--registry", str(tmp_path / "registry")],
    )
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    text = " ".join(result.output.split())
    assert "states the licence" in text
    assert "benchmarks/model-cards/real-text.yaml" in text
    assert "--spec FILE" in text
    assert fake_hub.calls == []


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"license": None}, "set license to the licence"),
        ({"limitations": "TODO: say"}, "replace the TODO placeholders in: limitations"),
    ],
)
def test_cli_registry_push_refuses_an_incomplete_spec(
    registry: ModelRegistry,
    fake_hub: type[_FakeHfApi],
    tmp_path: Path,
    changes: dict[str, Any],
    named: str,
) -> None:
    result = _cli_push(tmp_path, spec=_spec_file(tmp_path, **changes))
    assert result.exit_code == 1
    assert named in " ".join(result.output.split())
    assert fake_hub.calls == []


def test_cli_registry_push_needs_force_to_move_a_tag(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], tmp_path: Path
) -> None:
    assert _cli_push(tmp_path).exit_code == 0
    refused = _cli_push(tmp_path)
    assert refused.exit_code == 1
    assert "already has tag" in refused.output
    moved = _cli_push(tmp_path, "--force")
    assert moved.exit_code == 0, moved.output
    assert fake_hub.call_names().count("create_commit") == 2


def test_cli_registry_resolve_lists_the_hub_publication(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi], tmp_path: Path
) -> None:
    from tulip.cli.app import app

    publication = push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    result = runner.invoke(
        app, ["registry", "resolve", "dia@1", "--registry", str(tmp_path / "registry")]
    )
    assert result.exit_code == 0, result.output
    assert f"hub:    {_REPO}@dia-1 ({publication.commit[:12]})" in result.output


# The calls push_to_hub makes, exactly as it makes them. The contract test binds
# each against the real library, so the in-memory fake cannot drift from it.
_HUB_CALLS: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = [
    (
        "create_repo",
        (_REPO,),
        {"private": True, "exist_ok": True, "repo_type": "model"},
    ),
    ("list_repo_refs", (_REPO,), {"repo_type": "model"}),
    ("list_repo_files", (_REPO,), {"repo_type": "model"}),
    ("list_repo_commits", (_REPO,), {"revision": "dia-1", "repo_type": "model"}),
    (
        "create_commit",
        (_REPO,),
        {"operations": [], "commit_message": "m", "repo_type": "model"},
    ),
    ("delete_tag", (_REPO,), {"tag": "dia-1", "repo_type": "model"}),
    (
        "create_tag",
        (_REPO,),
        {"tag": "dia-1", "revision": "0" * 40, "tag_message": "m", "repo_type": "model"},
    ),
]


def test_the_fake_records_the_calls_the_contract_checks(
    registry: ModelRegistry, fake_hub: type[_FakeHfApi]
) -> None:
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC)
    push_to_hub(registry, "dia@1", repo_id=_REPO, spec=_SPEC, force=True)
    made = {(name, tuple(sorted(kwargs))) for name, kwargs in fake_hub.calls}
    pinned = {(name, tuple(sorted(["repo_id", *kwargs]))) for name, _, kwargs in _HUB_CALLS}
    assert made == pinned


def test_the_calls_match_the_real_huggingface_hub() -> None:
    hub = pytest.importorskip("huggingface_hub")
    for name, args, kwargs in _HUB_CALLS:
        method = getattr(hub.HfApi, name)
        inspect.signature(method).bind(object(), *args, **kwargs)
    hub.CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=b"card")
    hub.CommitOperationDelete(path_in_repo="old_weights.bin")
    assert "name" in inspect.signature(hub.hf_api.GitRefInfo).parameters
    assert "title" in inspect.signature(hub.hf_api.GitCommitInfo).parameters
