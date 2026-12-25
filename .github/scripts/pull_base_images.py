"""Pull a Dockerfile's base images before ``docker build``, retrying and falling back to mirrors.

GitHub's hosted runners share IP addresses, so anonymous pulls from a public
registry sometimes get ``429 Too Many Requests`` and fail the build before any
code runs. This script pulls every base image the Dockerfile names first. For
an official library image (such as ``python``) it tries the image's own
registry, then the same image on Google's Docker Hub mirror, then on Docker Hub
itself. If every source fails, it waits and goes round again, with backoff. A
fallback image is tagged with the name the Dockerfile uses, and ``docker build``
(without ``--pull``) then takes it from the local image store without asking
the registry again.

Some base images are left for ``docker build`` to pull: one written with an
ARG (``FROM ${BASE}``), which only the build can resolve. A digest-pinned image
(``image@sha256:...``) is retried but has no fallback, because Docker cannot
tag a digest reference.

Exit codes: 0 every base image is present, 1 an image could not be pulled from
any source, 2 the Dockerfile could not be read or names no base image, or
docker could not be run.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

# Seconds to wait before each further round over the sources.
BACKOFF = (10, 30, 60)

# Registry prefixes that hold Docker Hub's official library images.
_LIBRARY_PREFIXES = ("public.ecr.aws/docker/library/", "docker.io/library/")
_MIRRORS = ("mirror.gcr.io/library/", "docker.io/library/")

# docker pull errors that another try of the same source will not fix.
_PERMANENT = ("invalid reference format", "manifest unknown", "not found", "pull access denied")

# A heredoc opener: ``<<WORD``, ``<<-WORD``, ``<<"WORD"`` or ``<<'WORD'``, as a
# word of its own. As in BuildKit, the delimiter is any run of characters.
_HEREDOC = re.compile(r"(?:^|\s)<<-?\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s<\"']+))")
_HEREDOC_INSTRUCTIONS = frozenset({"RUN", "COPY", "ADD"})

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


class PullError(Exception):
    """A Dockerfile that cannot be read or names no base image, or no docker to run."""


def instructions(dockerfile_text: str) -> Iterator[str]:
    """The Dockerfile's instructions, one string each.

    Comment lines are dropped, lines that end in a backslash are joined to the
    next (skipping comment and blank lines in between, as Docker does), and
    heredoc bodies (``RUN <<EOF`` ... ``EOF``) are skipped, so text inside a RUN
    can never be read as an instruction. Lines are joined on a backslash only:
    an ``# escape=`` directive is not read.
    """
    lines = iter(dockerfile_text.splitlines())
    pending = ""
    for line in lines:
        if line.lstrip().startswith("#") or (pending and not line.strip()):
            continue
        if line.rstrip().endswith("\\"):
            pending += line.rstrip()[:-1] + " "
            continue
        instruction = (pending + line).strip()
        pending = ""
        keyword = instruction.split(maxsplit=1)[0].upper() if instruction else ""
        heredocs = _HEREDOC.findall(instruction) if keyword in _HEREDOC_INSTRUCTIONS else []
        for groups in heredocs:
            word = next(group for group in groups if group)
            for body in lines:
                if body.strip() == word:
                    break
        if instruction:
            yield instruction
    if pending.strip():
        yield pending.strip()


def base_images(dockerfile_text: str) -> list[str]:
    """The distinct images the Dockerfile builds FROM, in order of first use.

    A FROM that names an earlier build stage, and ``scratch``, pull nothing.
    """
    images: list[str] = []
    stages: set[str] = set()
    for instruction in instructions(dockerfile_text):
        match = re.match(r"FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?", instruction, re.IGNORECASE)
        if match is None:
            continue
        image, stage = match.group(1), match.group(2)
        if image.lower() not in stages and image != "scratch" and image not in images:
            images.append(image)
        if stage is not None:
            stages.add(stage.lower())
    return images


def sources(image: str) -> list[str]:
    """Where to pull ``image`` from, in order: itself, then any mirror of it.

    A digest-pinned image has no mirrors, because a fallback could not be
    tagged with its name.
    """
    if "@" in image:
        return [image]
    for prefix in _LIBRARY_PREFIXES:
        if image.startswith(prefix):
            name = image.removeprefix(prefix)
            return [image, *(m + name for m in _MIRRORS if m + name != image)]
    return [image]


def pull(
    image: str,
    run: Runner,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
    annotate: bool = False,
) -> bool:
    """Pull ``image`` from its first reachable source, tagging a fallback with its name.

    Each round tries every source still worth trying, in order, so a rate-limited
    registry falls back to a mirror at once. A source whose error is permanent
    (a bad reference, an unknown image) is not tried again.
    """
    if "$" in image:
        log(f"leaving {image} for docker build to resolve")
        return True
    remaining = sources(image)
    failures: list[str] = []
    for attempt, wait in enumerate((0, *BACKOFF)):
        if not remaining:
            break
        if wait:
            log(f"retrying in {wait}s (round {attempt + 1} of {len(BACKOFF) + 1})")
            sleep(wait)
        for source in list(remaining):
            result = run(["docker", "pull", source])
            if result.returncode != 0:
                reason = _last_line(result)
                failures.append(f"{source}: {reason}")
                if any(marker in reason.lower() for marker in _PERMANENT):
                    remaining.remove(source)
                continue
            if source == image:
                log(f"pulled {image}")
                return True
            tagged = run(["docker", "tag", source, image])
            if tagged.returncode != 0:
                failures.append(f"docker tag {source} {image}: {_last_line(tagged)}")
                remaining.remove(source)
                continue
            log(annotated("warning", f"{image} was unavailable; pulled {source} instead", annotate))
            return True
    counts = {failure: failures.count(failure) for failure in failures}
    tried = "; ".join(f"{f} (x{n})" if n > 1 else f for f, n in counts.items())
    log(annotated("error", f"could not pull {image} from any source ({tried})", annotate))
    return False


def annotated(level: str, message: str, annotate: bool) -> str:
    """``message`` as a GitHub Actions annotation, or plain text outside CI."""
    if not annotate:
        return f"{level}: {message}"
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return f"::{level}::{escaped}"


def _last_line(result: subprocess.CompletedProcess[str]) -> str:
    lines = [line for line in (result.stderr or result.stdout or "").splitlines() if line.strip()]
    return lines[-1].strip() if lines else f"exit {result.returncode}"


def _docker(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603 - a fixed docker command, no shell
            list(command), capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    except OSError as exc:
        raise PullError(f"cannot run docker: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("dockerfile", type=Path)
    args = parser.parse_args(argv)
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"
    try:
        try:
            text = args.dockerfile.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise PullError(f"cannot read {args.dockerfile}: {exc}") from exc
        images = base_images(text)
        if not images:
            raise PullError(f"{args.dockerfile} names no base image to pull")
        pulled = [pull(image, _docker, annotate=annotate) for image in images]
    except PullError as exc:
        print(annotated("error", str(exc), annotate))
        return 2
    return 0 if all(pulled) else 1


if __name__ == "__main__":
    sys.exit(main())
