"""Extract audio clips from the release archives hosted on the Hugging Face Hub.

The BIGOS and Common Voice loaders fetch audio the same way. Both corpora are
published as loading-script datasets, which ``datasets>=4`` refuses to run, so
neither can stream its audio column. Both also ship the raw release as plain
archives (BIGOS one ``.tar.gz`` per source corpus, Common Voice ``.tar`` shards
per split), and those can be fetched with ``huggingface_hub`` like any file.
Each loader works out which clips it wants from its transcripts, fetches the
archives, and hands them here. The clips are copied out byte for byte, so audio
fetch needs no decode backend and never re-encodes a clip.
"""

from __future__ import annotations

import tarfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

__all__ = ["CLIPS_DIR", "extract_tar_clips"]

#: Sub-directory of a corpus root that fetched clips are written under. Both
#: loaders record audio paths relative to the root as ``clips/<name>`` so a
#: materialised corpus is relocatable, matching the manifest reader's contract.
CLIPS_DIR = "clips"


def _is_plain_file_name(name: str) -> bool:
    """Whether ``name`` stays inside a directory when joined to it.

    Clip names come from downloaded transcripts and archives, so they are not
    trusted. A separator, ``.`` or ``..``, or a colon (a Windows drive such as
    ``C:x.mp3``, or an alternate data stream) would let a write land elsewhere.
    """
    return bool(name) and name not in {".", ".."} and not any(c in name for c in "/\\:")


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
            staged = clips_dir / f"{base}.partial"
            created.append(staged)
            if not target.exists():
                created.append(target)
            staged.write_bytes(source.read())
            staged.replace(target)
            found.add(base)
    return found
