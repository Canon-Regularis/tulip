"""Pull a Dockerfile's base images before ``docker build``, from mirrors, with retries.

GitHub's hosted runners share IP addresses, so anonymous pulls from a public
registry sometimes get ``429 Too Many Requests`` and fail the build before any
code runs. This script pulls every base image the Dockerfile names first. An
official library image (such as ``python``) comes from AWS's mirror of Docker
Hub, then Google's, then Docker Hub itself. If every source fails, it waits and
goes round again, with backoff. An image pinned by digest is the same one
wherever it comes from, because Docker checks the digest.

The build has to be told where each image came from, or it asks the registry the
Dockerfile names. The script prints the ``--build-context`` flags that do this,
and in GitHub Actions also sets them as the step output ``build-flags``.

A base image written with an ARG (``FROM ${BASE}``) is left for ``docker build``
to pull, because only the build can resolve it.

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

# Where Docker Hub's official library images can be pulled from, in order.
_LIBRARY_REGISTRIES = (
    "public.ecr.aws/docker/library/",
    "mirror.gcr.io/library/",
    "docker.io/library/",
)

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


def _library_name(image: str) -> str | None:
    """``image`` without its registry if it is an official library image, else None."""
    for prefix in (*_LIBRARY_REGISTRIES, "library/"):
        if image.startswith(prefix):
            return image.removeprefix(prefix)
    return None if "/" in image else image


def sources(image: str) -> list[str]:
    """Where to pull ``image`` from, in order. Any tag and digest stay on every one."""
    name = _library_name(image)
    return [image] if name is None else [prefix + name for prefix in _LIBRARY_REGISTRIES]


def pull(
    image: str,
    run: Runner,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
    annotate: bool = False,
) -> str | None:
    """Pull ``image`` from its first reachable source and return that source, or None.

    Each round tries every source still worth trying, in order, so a rate-limited
    registry falls back to the next at once. A source whose error is permanent
    (a bad reference, an unknown image) is not tried again.
    """
    candidates = sources(image)
    remaining = list(candidates)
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
            if source == candidates[0]:
                log(f"pulled {source}")
            else:
                message = f"{candidates[0]} was unavailable; pulled {source} instead"
                log(annotated("warning", message, annotate))
            return source
    counts = {failure: failures.count(failure) for failure in failures}
    tried = "; ".join(f"{f} (x{n})" if n > 1 else f for f, n in counts.items())
    log(annotated("error", f"could not pull {image} from any source ({tried})", annotate))
    return None


def build_flags(pulled: dict[str, str]) -> str:
    """The ``docker build`` flags that make each FROM image use the source it came from."""
    return " ".join(
        f"--build-context={image}=docker-image://{source}"
        for image, source in pulled.items()
        if source != image
    )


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
        pulled: dict[str, str] = {}
        failed = False
        for image in images:
            if "$" in image:
                print(f"leaving {image} for docker build to resolve")
                continue
            source = pull(image, _docker, annotate=annotate)
            if source is None:
                failed = True
            else:
                pulled[image] = source
    except PullError as exc:
        print(annotated("error", str(exc), annotate))
        return 2
    if failed:
        return 1
    flags = build_flags(pulled)
    print(f"docker build flags: {flags}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as handle:
            handle.write(f"build-flags={flags}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
