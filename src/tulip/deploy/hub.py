"""Publish a registered model version to the Hugging Face Hub.

The local registry stays the source of truth, and a Hub repository mirrors it
one version at a time. Each push is a single commit holding the
content-addressed artifact directory unchanged (the model file plus its
``metadata.json`` sidecar) and a ``README.md`` rendered from the model card. The
author's spec gives that card its licence, intended use, and limitations, and an
incomplete spec is refused before anything reaches the Hub. The
commit also deletes every other file in the repository except the Hub's own
``.gitattributes``, so the repository holds exactly that version. The commit is
then tagged ``<name>-<version>``, the README's usage snippet downloads that tag,
and the push is recorded on the registry entry. An existing tag is never moved
unless the caller forces it, so a published version stays what it was.

Credentials are resolved by the ``huggingface_hub`` library itself, from the
cached login or the ``HF_TOKEN`` environment variable. This module never reads,
stores, or logs a token.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import yaml

from tulip.core.exceptions import DataError
from tulip.deploy.registry_store import HubPublication
from tulip.utils.logging import get_logger
from tulip.utils.optional import optional_import

if TYPE_CHECKING:
    from pathlib import Path

    from tulip.deploy.registry_store import ModelRegistry, RegistryEntry
    from tulip.evaluation.model_card_spec import ModelCardSpec

__all__ = ["hub_readme", "hub_tag", "push_to_hub"]

_logger = get_logger(__name__)

#: The file the Hub creates with every repository; a push never deletes it.
_KEPT_FILES = frozenset({".gitattributes"})
#: The model card's place in the repository.
_README = "README.md"
#: The Hub task of each tulip modality.
_PIPELINE_TAGS = {"text": "text-classification", "audio": "audio-classification"}
#: Where the Hub lists the licence ids it accepts.
_LICENSE_LIST = "https://huggingface.co/docs/hub/repositories-licenses"
#: A conservative subset of git's ref-name rules, so every tag tulip makes is
#: valid on the Hub and in a URL without escaping.
_TAG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
#: The rule above, as a user reads it.
_TAG_RULE = (
    "use letters, digits, '.', '_' and '-', start the name with a letter or digit, "
    "and do not use '..' or end the version with '.' or '.lock'"
)
#: Shown right above the README's load snippet, so nobody copies it unwarned.
_TRUST_WARNING = (
    "**Only load this model if you trust its publisher.** The model file is a Python\n"
    "pickle (saved with joblib), and loading a pickle can run any code it contains. The\n"
    "digest above identifies this version. It does not make the file safe, because\n"
    "whoever controls this repository can change both."
)
#: The title of a commit tulip made, naming the version it holds.
_TULIP_COMMIT = re.compile(r"tulip (\S+@\S+) \(")


def hub_tag(entry: RegistryEntry) -> str:
    """The Hub tag that holds ``entry``: ``<name>-<version>``.

    Raises:
        DataError: if the name and version cannot form a tag (for example a
            version with a space, a slash, or ``..`` in it).
    """
    tag = f"{entry.name}-{entry.version}"
    if not _TAG_PATTERN.fullmatch(tag) or ".." in tag or tag.endswith((".", ".lock")):
        raise DataError(
            f"cannot tag {entry.name}@{entry.version} on the Hub: {tag!r} is not a valid tag; "
            f"{_TAG_RULE}"
        )
    return tag


def push_to_hub(
    registry: ModelRegistry,
    reference: str,
    *,
    repo_id: str,
    spec: ModelCardSpec,
    private: bool = True,
    force: bool = False,
) -> HubPublication:
    """Publish ``reference`` to a Hub model repo as one commit and one tag.

    Args:
        registry: The local model registry to resolve against.
        reference: A registry reference (``name@version`` or ``name@stage``).
        repo_id: Target repository, for example ``someone/tulip-dialect``.
        spec: The licence, intended use, data, and limitations for the README. It
            must be complete, because the README is public documentation.
        private: Visibility used when the repository is first created; an
            existing repository keeps its current visibility.
        force: Move the version's tag if it already exists. Without it, a
            version that was pushed before is refused before anything changes.

    Returns:
        The publication, as recorded on the registry entry.

    Raises:
        MissingDependencyError: if ``huggingface_hub`` is not installed
            (extra ``hf``).
        ConfigurationError: if the spec states no licence, still has ``TODO``
            placeholders, or leaves a required section blank. This is checked
            before anything reaches the Hub.
        DataError: if the reference does not resolve, the stored artifact no
            longer matches its registered digest, the artifact sidecar is
            unreadable, the name and version cannot form a tag, the tag
            already exists and ``force`` is off, the tag holds a different
            registry version (even with ``force``), the Hub rejects the README's
            metadata, or tagging fails after the commit was made.
    """
    hub = optional_import(
        "huggingface_hub", extra="hf", purpose="pushing models to the Hugging Face Hub"
    )
    entry = registry.resolve(reference)
    tag = hub_tag(entry)
    artifact_dir = registry.verified_path(entry)
    readme = hub_readme(entry, artifact_dir, spec, repo_id=repo_id, revision=tag)

    api = hub.HfApi()
    try:
        # huggingface_hub validates the repo id here and raises HFValidationError,
        # a ValueError subclass, for a malformed one; report it cleanly rather than
        # leaking a raw traceback past the CLI boundary.
        url = str(api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model"))
    except ValueError as exc:
        raise DataError(f"invalid Hub repository id {repo_id!r}: {exc}") from exc

    existing_tags = {ref.name for ref in api.list_repo_refs(repo_id, repo_type="model").tags}
    retagging = tag in existing_tags
    if retagging:
        _check_existing_tag(api, repo_id, tag, entry, force=force)

    operations = _commit_operations(
        hub, artifact_dir, readme, api.list_repo_files(repo_id, repo_type="model")
    )
    try:
        # huggingface_hub asks the Hub to check the README's metadata before it
        # uploads anything, and raises a bare ValueError for a rejected one.
        commit = api.create_commit(
            repo_id,
            operations=operations,
            commit_message=_commit_title(entry),
            repo_type="model",
        ).oid
    except ValueError as exc:
        raise DataError(
            f"could not commit {entry.name}@{entry.version} to {repo_id}: {exc}\n"
            f"If this is about the licence, set license in the model-card spec to an id from "
            f"{_LICENSE_LIST}"
        ) from exc
    removed_old_tag = False
    try:
        if retagging:
            api.delete_tag(repo_id, tag=tag, repo_type="model")
            removed_old_tag = True
        api.create_tag(
            repo_id,
            tag=tag,
            revision=commit,
            tag_message=f"tulip {entry.name}@{entry.version} (digest {entry.digest})",
            repo_type="model",
        )
    except Exception as exc:
        # Any failure here, an HTTP error or a dropped connection (which
        # huggingface_hub 1.x raises as an httpx error, not an OSError), comes
        # after the commit, so the message must still name it.
        recovery = (
            f" The previous tag {tag!r} was already removed; run the push again "
            "(no --force needed) to tag the new commit."
            if removed_old_tag
            else ""
        )
        raise DataError(
            f"committed {entry.name}@{entry.version} to {repo_id} as {commit[:12]}, "
            f"but could not tag it {tag!r}: {exc}.{recovery}"
        ) from exc

    publication = HubPublication(repo_id=repo_id, tag=tag, commit=commit, url=url)
    registry.record_publication(entry.name, entry.version, publication)
    _logger.info("pushed %s@%s to %s as %s (%s)", entry.name, entry.version, url, tag, commit[:12])
    return publication


def _commit_title(entry: RegistryEntry) -> str:
    """The commit title of a push, naming the version and its digest."""
    return f"tulip {entry.name}@{entry.version} ({entry.digest[:12]})"


def _check_existing_tag(
    api: Any, repo_id: str, tag: str, entry: RegistryEntry, *, force: bool
) -> None:
    """Refuse to touch an existing tag unless it is this version's and ``force`` is on.

    Two registry versions can map to one tag (``a-b@1`` and ``a@b-1`` are both
    ``a-b-1``), so the tagged commit's title, which names the version tulip
    pushed, decides whose tag it is. A tag holding another version is never
    moved, even with ``force``.

    Raises:
        DataError: if the tag holds another version, or ``force`` is off.
    """
    reference = f"{entry.name}@{entry.version}"
    title = api.list_repo_commits(repo_id, revision=tag, repo_type="model")[0].title
    holder = _TULIP_COMMIT.match(title)
    if holder is not None and holder.group(1) != reference:
        raise DataError(
            f"{repo_id} tag {tag!r} holds {holder.group(1)}, not {reference}: both map to the "
            "same tag. Push to another repository, or register one of them under another name"
        )
    if not force:
        made_by = "was pushed before" if holder is not None else "has a tag not made by tulip"
        raise DataError(
            f"{repo_id} already has tag {tag!r}; {reference} {made_by}. "
            "Pass --force (force=True) to move the tag to a new commit"
        )


def _commit_operations(
    hub: Any, artifact_dir: Path, readme: str, current_files: list[str]
) -> list[Any]:
    """The additions and deletions that make the repository hold one version.

    Adds every artifact file and the README, and deletes every other file
    already in the repository except the ones the Hub itself keeps.
    """
    artifact_files = sorted(path for path in artifact_dir.iterdir() if path.is_file())
    operations: list[Any] = [
        hub.CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path))
        for path in artifact_files
    ]
    operations.append(
        hub.CommitOperationAdd(path_in_repo=_README, path_or_fileobj=readme.encode("utf-8"))
    )
    wanted = {path.name for path in artifact_files} | {_README} | _KEPT_FILES
    operations.extend(
        hub.CommitOperationDelete(path_in_repo=stale)
        for stale in sorted(current_files)
        if stale not in wanted
    )
    return operations


def hub_readme(
    entry: RegistryEntry,
    artifact_dir: Path,
    spec: ModelCardSpec,
    *,
    repo_id: str,
    revision: str | None = None,
) -> str:
    """Render the Hub ``README.md`` for one registry entry.

    A YAML front matter block carries the Hub metadata with the licence, followed
    by the same model card the ``tulip card model`` command renders (with the
    metrics recorded on the entry), a registry section (version, stage, digest,
    Hub tag), a warning that the model
    is a pickle and must come from a trusted publisher, and a load snippet that
    downloads ``revision`` of the given repository, so a copied snippet keeps
    loading this exact version after newer ones are pushed. ``revision``
    defaults to the version's own tag (:func:`hub_tag`).

    Raises:
        ConfigurationError: if ``spec`` is not complete enough to publish.
    """
    from tulip._jsonio import read_json_object
    from tulip.evaluation.cards import model_card
    from tulip.models.persistence import METADATA_FILENAME

    spec.require_publishable()
    revision = hub_tag(entry) if revision is None else revision
    sidecar_path = artifact_dir / METADATA_FILENAME
    sidecar = read_json_object(sidecar_path, what="artifact sidecar")

    stored = sidecar.get("metadata", {})
    is_dialect_classifier = isinstance(stored, dict) and stored.get("kind") == "DialectClassifier"
    front_matter = _front_matter(entry, spec)
    card = model_card(sidecar, {}, spec, recorded_metrics=entry.metrics)
    registry_section = _registry_section(entry, revision=revision)
    usage = _usage_section(repo_id, revision=revision, dialect_classifier=is_dialect_classifier)
    return "\n".join([front_matter, card, registry_section, usage])


def _front_matter(entry: RegistryEntry, spec: ModelCardSpec) -> str:
    """The Hub metadata block. Only fields with known values are emitted."""
    metadata: dict[str, Any] = {
        "library_name": "tulip",
        "language": ["pl"],
        **spec.license_metadata(),
        "tags": ["dialect-identification", "polish"],
    }
    if spec.datasets:
        metadata["datasets"] = list(spec.datasets)
    if entry.task in _PIPELINE_TAGS:
        metadata["pipeline_tag"] = _PIPELINE_TAGS[entry.task]
    # Dumped, not joined by hand, so a licence name with a colon stays one value.
    block = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
    return f"---\n{block}---\n"


def _registry_section(entry: RegistryEntry, *, revision: str) -> str:
    """The provenance block tying the Hub repo back to the local registry."""
    lines = [
        "",
        "## Registry provenance",
        "",
        f"- Name: `{entry.name}`",
        f"- Version: `{entry.version}`",
        f"- Stage: `{entry.stage.value}`",
        f"- Content digest: `{entry.digest}`",
        f"- tulip version: `{entry.tulip_version}`",
        f"- Hub tag: `{revision}`",
    ]
    return "\n".join(lines) + "\n"


def _usage_section(repo_id: str, *, revision: str, dialect_classifier: bool) -> str:
    """How to load the pushed model back into tulip.

    The download is pinned to ``revision``, the version's own tag. Artifacts
    saved by ``DialectClassifier.save`` load through the classifier facade;
    anything else saved with ``save_model`` loads through ``load_model``, which
    the snippet must reflect or it would raise. A warning to load the model only
    from a trusted publisher comes before either snippet.
    """
    if dialect_classifier:
        load = [
            "from tulip.pipeline import DialectClassifier",
            "",
            f'path = snapshot_download("{repo_id}", revision="{revision}")',
            "classifier = DialectClassifier.load(path)",
            'print(classifier.predict("baca pognal owce na hale"))',
        ]
    else:
        load = [
            "from tulip.models import load_model",
            "",
            f'path = snapshot_download("{repo_id}", revision="{revision}")',
            "model, sidecar = load_model(path)",
        ]
    snippet = ["```python", "from huggingface_hub import snapshot_download", *load, "```"]
    return f"\n## Usage\n\n{_TRUST_WARNING}\n\n" + "\n".join(snippet) + "\n"
