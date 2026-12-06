"""Extract audio clips from the release archives hosted on the Hugging Face Hub.

The BIGOS and Common Voice loaders fetch audio the same way. Both corpora are
published as loading-script datasets, which ``datasets>=4`` refuses to run, so
neither can stream its audio column. Both also ship the raw release as plain
archives (BIGOS one ``.tar.gz`` per source corpus, Common Voice ``.tar`` shards
per split), and those can be fetched with ``huggingface_hub`` like any file.
Each loader works out which clips it wants from its transcripts, fetches the
archives, and hands them here. The clips are copied out byte for byte, so audio
fetch needs no decode backend and never re-encodes a clip.

A re-fetch replaces the manifest, so clips an earlier fetch wrote can stop being
named by it. Those are removed once the new manifest is in place. Only clips
tulip itself wrote are ever removed: each clips folder keeps a ledger of them
(:data:`FETCHED_LEDGER`), so a release the user unpacked into the same folder by
hand is never touched.
"""

from __future__ import annotations

import json
import re
import tarfile
from typing import TYPE_CHECKING, Any

from tulip.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator
    from pathlib import Path

__all__ = [
    "CLIPS_DIR",
    "FETCHED_LEDGER",
    "clip_names_in_fields",
    "clip_names_mentioned",
    "extract_tar_clips",
    "prune_unreferenced_clips",
]

_logger = get_logger(__name__)

#: Sub-directory of a corpus root that fetched clips are written under. Both
#: loaders record audio paths relative to the root as ``clips/<name>`` so a
#: materialised corpus is relocatable, matching the manifest reader's contract.
CLIPS_DIR = "clips"

#: File in a clips folder listing, one per line, the clips tulip wrote there.
FETCHED_LEDGER = ".tulip-fetched"

#: Suffix of a clip being written; a leftover one is from a run that was killed.
_PARTIAL_SUFFIX = ".partial"

#: What separates the fields of a CSV or TSV manifest, or the lines of any text.
_FIELD_SEPARATORS = re.compile(r"[\t,;\r\n]")


def _is_plain_file_name(name: str) -> bool:
    """Whether ``name`` stays inside a directory when joined to it.

    Clip names come from downloaded transcripts and archives, so they are not
    trusted. A separator, ``.`` or ``..``, or a colon (a Windows drive such as
    ``C:x.mp3``, or an alternate data stream) would let a write land elsewhere.
    A control character or line break is refused too, so a name always fits on
    one line of the clip ledger.
    """
    return (
        bool(name)
        and name not in {".", ".."}
        and name.isprintable()
        and not any(c in name for c in "/\\:")
    )


def extract_tar_clips(
    archive: Path,
    wanted: Collection[str],
    clips_dir: Path,
    created: list[Path],
) -> set[str]:
    """Copy the archive members named in ``wanted`` into ``clips_dir``.

    Members are matched on their base name, since the releases nest clips
    under a directory but the transcripts name them bare. Each clip is written
    to a ``.partial`` file and then moved into place, so an interrupted run
    never leaves a clip cut short. Every file this writes that did not exist
    before is appended to ``created`` before it is written, so the caller can
    remove it if the run fails. The scan stops once every wanted clip is found.
    A wanted name that is not a plain file name is never extracted.

    A clip new to the folder is added to the folder's ledger before it is moved
    into place, so even a run killed outright leaves no clip of its own that a
    later fetch cannot recognise and remove once unused. A clip that was
    already there, such as one unpacked by hand, is never added.

    Args:
        archive: A tar archive, compressed or not.
        wanted: Base names of the clips to extract.
        clips_dir: Directory the clips are written to. It must exist.
        created: Files new to this run, appended to as clips are written.

    Returns:
        The base names extracted from this archive.

    Raises:
        tarfile.TarError: if the archive is not a readable tar file.
    """
    targets = {name for name in wanted if _is_plain_file_name(name)}
    found: set[str] = set()
    ledger = clips_dir / FETCHED_LEDGER
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            if found == targets:
                break
            if not member.isfile():
                continue
            base = member.name.replace("\\", "/").rsplit("/", 1)[-1]
            if base not in targets or base in found:
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            target = clips_dir / base
            staged = clips_dir / f"{base}{_PARTIAL_SUFFIX}"
            created.append(staged)
            if not target.exists():
                created.append(target)
                if not ledger.exists():
                    created.append(ledger)  # a failed first fetch leaves no ledger
                with ledger.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(f"{base}\n")
            staged.write_bytes(source.read())
            staged.replace(target)
            found.add(base)
    return found


def clip_names_mentioned(paths: Iterable[Path]) -> set[str] | None:
    """Every name the given manifests mention anywhere, case-folded.

    A loader can read its manifest through a configured file name and a column
    mapping, so which column holds the audio path is not fixed. To stay safe,
    every field of every row counts: a clip is in use if any of these files
    names it at all, as a bare name or at the end of a path. Case is ignored,
    because Windows and macOS treat names that differ only in case as one file.
    JSON Lines files are parsed, so an escaped name still matches.

    Args:
        paths: Manifest files. Ones that do not exist are skipped.

    Returns:
        The case-folded names, or ``None`` when a file cannot be read, in which
        case nothing should be removed on its word.
    """
    names: set[str] = set()
    for path in paths:
        try:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8-sig")
            if path.suffix.lower() == ".jsonl":
                fields = [
                    value
                    for line in text.splitlines()
                    if line.strip()
                    for value in _strings_in(json.loads(line))
                ]
            else:
                fields = _FIELD_SEPARATORS.split(text)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _logger.warning(
                "keeping every clip: could not read %s to see which are in use: %s", path, exc
            )
            return None
        names |= clip_names_in_fields(fields)
    return names


def clip_names_in_fields(fields: Iterable[str]) -> set[str]:
    """The case-folded base name each field ends with, as manifests name clips."""
    names: set[str] = set()
    for field in fields:
        base = field.replace("\\", "/").rsplit("/", 1)[-1]
        # Both spellings count, so a name with surrounding spaces or quotes is
        # matched whether or not the manifest writer trimmed it.
        for name in (base, base.strip().strip("\"'")):
            if name:
                names.add(name.casefold())
    return names


def prune_unreferenced_clips(clips_dir: Path, referenced: Collection[str] | None) -> int:
    """Remove the fetched clips that no manifest names any more.

    Call this only after a fetch has succeeded and its manifest is in place.
    A clip is removed when the folder's ledger says tulip fetched it and
    ``referenced`` does not name it, ignoring case. Clips missing from the
    ledger, symlinks, and folders are left alone, so a release unpacked into the
    folder by hand survives a fetch. Any leftover ``.partial`` file, from a run
    that was killed mid-write, goes too.

    Nothing here fails the fetch, which has already succeeded: a clip or ledger
    that cannot be touched is logged, and stays listed for the next fetch.

    Args:
        clips_dir: The corpus's clips folder.
        referenced: Names the corpus's manifests mention, case-folded, as
            :func:`clip_names_mentioned` returns them, or ``None`` when they
            could not be read. Then nothing is removed.

    Returns:
        How many clips were removed.
    """
    if referenced is None:
        return 0
    kept: set[str] = set()
    removed = 0
    for name in sorted(_read_ledger(clips_dir)):
        path = clips_dir / name
        try:
            if path.is_symlink() or not path.is_file():
                continue  # gone already, or no longer a plain file this may remove
        except OSError as exc:
            _logger.warning("could not check the clip %s: %s", path, exc)
            kept.add(name)
            continue
        if name.casefold() in referenced:
            kept.add(name)
        elif _unlink(path):
            removed += 1
        else:
            kept.add(name)
    try:
        for path in clips_dir.glob(f"*{_PARTIAL_SUFFIX}"):
            if not path.is_symlink() and path.is_file():
                _unlink(path)
        _write_ledger(clips_dir, kept)
    except OSError as exc:
        _logger.warning("could not finish tidying %s: %s", clips_dir, exc)
    if removed:
        _logger.info("removed %d clip(s) no manifest in %s names any more", removed, clips_dir)
    return removed


def _strings_in(value: Any) -> Iterator[str]:
    """Every string inside a parsed JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings_in(item)


def _unlink(path: Path) -> bool:
    """Remove ``path``, logging rather than raising when that fails."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _logger.warning("could not remove the unused clip %s: %s", path, exc)
        return False
    return True


def _read_ledger(clips_dir: Path) -> set[str]:
    """The clip names the ledger lists, or none when it is missing or unreadable.

    An unreadable ledger counts as empty, so nothing is removed on its word.
    """
    path = clips_dir / FETCHED_LEDGER
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeDecodeError) as exc:
        _logger.warning("ignoring the unreadable clip ledger %s: %s", path, exc)
        return set()
    # Split on newlines only: names are printable, so no other line break can
    # appear inside one, and a name is never trimmed into another.
    return {line for line in text.split("\n") if _is_plain_file_name(line)}


def _write_ledger(clips_dir: Path, names: Collection[str]) -> None:
    """Replace the ledger with ``names``, sorted, in one step."""
    path = clips_dir / FETCHED_LEDGER
    staged = clips_dir / f"{FETCHED_LEDGER}{_PARTIAL_SUFFIX}"
    staged.write_text(
        "".join(f"{name}\n" for name in sorted(names)), encoding="utf-8", newline="\n"
    )
    staged.replace(path)
