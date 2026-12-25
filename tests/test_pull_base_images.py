"""The docker jobs' base-image pull: .github/scripts/pull_base_images.py.

The script runs before each ``docker build`` in CI, so a registry that answers
429 falls back to a mirror, and a short outage is retried. These tests drive it
with a fake ``docker`` and a fake ``sleep``, so nothing is pulled.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github" / "scripts" / "pull_base_images.py"
_ECR = "public.ecr.aws/docker/library/python:3.12-slim"
_GCR = "mirror.gcr.io/library/python:3.12-slim"
_HUB = "docker.io/library/python:3.12-slim"
_OTHER = "ghcr.io/owner/image:1"
_LIMITED = "toomanyrequests: Data limit exceeded"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pull_base_images", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["pull_base_images"] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


@pytest.fixture(autouse=True)
def _outside_github_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test as a local run, since CI sets the variable the script reads."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)


class FakeDocker:
    """Answers ``docker pull`` from a set of reachable images and records every call."""

    def __init__(
        self,
        reachable: set[str],
        fail_first: int = 0,
        tag_ok: bool = True,
        error: str = f"Error response from daemon: {_LIMITED}",
    ) -> None:
        self.reachable = reachable
        self.fail_first = fail_first
        self.tag_ok = tag_ok
        self.error = error
        self.calls: list[list[str]] = []

    def __call__(self, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(command))
        if command[1] == "tag":
            if self.tag_ok:
                return subprocess.CompletedProcess(command, 0, "", "")
            return subprocess.CompletedProcess(command, 1, "", "no such image\n")
        if self.fail_first > 0:
            self.fail_first -= 1
        elif command[2] in self.reachable:
            return subprocess.CompletedProcess(command, 0, "pulled\n", "")
        return subprocess.CompletedProcess(command, 1, "", f"{self.error}\n")

    @property
    def pulls(self) -> list[str]:
        return [call[2] for call in self.calls if call[1] == "pull"]

    @property
    def tags(self) -> list[list[str]]:
        return [call[2:] for call in self.calls if call[1] == "tag"]


def _pull(docker: FakeDocker, image: str = _ECR) -> tuple[bool, list[float], list[str]]:
    waits: list[float] = []
    lines: list[str] = []
    ok = script.pull(image, docker, sleep=waits.append, log=lines.append)
    return ok, waits, lines


# --- reading the Dockerfile ------------------------------------------------------


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.serve"])
def test_each_committed_dockerfile_needs_only_the_ecr_python_image(dockerfile: str) -> None:
    text = (_ROOT / dockerfile).read_text(encoding="utf-8")
    assert script.base_images(text) == [_ECR]


def test_stage_names_scratch_and_platform_flags_pull_nothing_extra() -> None:
    text = (
        "# FROM ignored:comment\n"
        "FROM --platform=linux/amd64 python:3.12-slim AS Builder\n"
        "FROM builder AS second\n"
        "from SECOND\n"
        "FROM scratch\n"
        "FROM python:3.12-slim\n"
        "FROM alpine:3\n"
    )
    assert script.base_images(text) == ["python:3.12-slim", "alpine:3"]


def test_text_inside_a_run_is_never_read_as_a_base_image() -> None:
    text = (
        "FROM alpine:3\n"
        "RUN <<EOF\n"
        "set -e\n"
        "from foo import bar\n"
        "EOF\n"
        "RUN python - <<'PY'\n"
        "import sys\n"
        "  from tulip import x\n"
        "PY\n"
        'RUN python -c "\\\n'
        'from tulip import y"\n'
        "LABEL note=a<<b\n"
        "FROM \\\n"
        "  debian:12 AS second\n"
    )
    assert script.base_images(text) == ["alpine:3", "debian:12"]


def test_any_heredoc_delimiter_hides_its_body() -> None:
    text = (
        "FROM alpine:3\n"
        "RUN python3 <<'PY-END'\n"
        "from tulip import x\n"
        "PY-END\n"
        "RUN <<END-OF-SCRIPT\n"
        "from os import path\n"
        "END-OF-SCRIPT\n"
        "FROM debian:12\n"
    )
    assert script.base_images(text) == ["alpine:3", "debian:12"]


def test_comment_and_blank_lines_inside_a_continuation_are_skipped() -> None:
    text = (
        "FROM \\\n"
        "# pick the slim one\n"
        "  python:3 AS base\n"
        'RUN python -c "\\\n'
        "# note\n"
        "\n"
        'from os import path"\n'
    )
    assert script.base_images(text) == ["python:3"]


def test_the_sources_try_the_image_then_its_mirrors() -> None:
    assert script.sources(_ECR) == [_ECR, _GCR, _HUB]
    assert script.sources(_HUB) == [_HUB, _GCR]
    assert script.sources(_OTHER) == [_OTHER]
    assert script.sources("python:3.12-slim") == ["python:3.12-slim"]


def test_a_digest_pinned_image_has_no_mirrors() -> None:
    # Docker refuses to tag a digest reference, so a fallback could never keep the name.
    pinned = f"{_ECR}@sha256:{'0' * 64}"
    assert script.sources(pinned) == [pinned]


# --- pulling --------------------------------------------------------------------


def test_a_first_try_success_pulls_once_and_tags_nothing() -> None:
    docker = FakeDocker({_ECR})
    ok, waits, lines = _pull(docker)
    assert ok
    assert docker.pulls == [_ECR]
    assert docker.tags == []
    assert waits == []
    assert lines == [f"pulled {_ECR}"]


def test_a_rate_limited_image_falls_back_to_the_mirror_at_once() -> None:
    docker = FakeDocker({_GCR})
    ok, waits, lines = _pull(docker)
    assert ok
    assert docker.pulls == [_ECR, _GCR]
    assert waits == []
    assert docker.tags == [[_GCR, _ECR]]
    assert lines[-1] == f"warning: {_ECR} was unavailable; pulled {_GCR} instead"


def test_docker_hub_is_the_last_resort() -> None:
    docker = FakeDocker({_HUB})
    ok, _, _ = _pull(docker)
    assert ok
    assert docker.pulls == [_ECR, _GCR, _HUB]
    assert docker.tags == [[_HUB, _ECR]]


def test_a_short_outage_is_retried_with_backoff() -> None:
    docker = FakeDocker({_OTHER}, fail_first=2)
    ok, waits, _ = _pull(docker, _OTHER)
    assert ok
    assert docker.pulls == [_OTHER] * 3
    assert waits == list(script.BACKOFF[:2])


def test_a_later_round_still_prefers_the_original() -> None:
    # Every source fails in round one; in round two the original answers first.
    docker = FakeDocker({_ECR, _GCR}, fail_first=3)
    ok, waits, _ = _pull(docker)
    assert ok
    assert docker.pulls == [_ECR, _GCR, _HUB, _ECR]
    assert waits == [script.BACKOFF[0]]
    assert docker.tags == []


def test_every_source_failing_names_them_all() -> None:
    docker = FakeDocker(set())
    ok, waits, lines = _pull(docker)
    assert not ok
    rounds = len(script.BACKOFF) + 1
    assert docker.pulls == [_ECR, _GCR, _HUB] * rounds
    assert waits == list(script.BACKOFF)
    assert lines[-1].startswith(f"error: could not pull {_ECR} from any source")
    for source in (_ECR, _GCR, _HUB):
        assert f"{source}: Error response from daemon: {_LIMITED} (x{rounds})" in lines[-1]


@pytest.mark.parametrize(
    "error",
    [
        "invalid reference format",
        "Error response from daemon: manifest unknown",
        "Error response from daemon: manifest for ghcr.io/owner/image:1 not found",
        "Error response from daemon: pull access denied for owner/image, repository does not exist",
    ],
)
def test_a_permanent_error_is_not_retried(error: str) -> None:
    docker = FakeDocker(set(), error=error)
    ok, waits, _ = _pull(docker, _OTHER)
    assert not ok
    assert docker.pulls == [_OTHER]
    assert waits == []


def test_an_arg_reference_is_left_for_docker_build() -> None:
    docker = FakeDocker(set())
    ok, _, lines = _pull(docker, "${BASE}")
    assert ok
    assert docker.calls == []
    assert lines == ["leaving ${BASE} for docker build to resolve"]


def test_a_failed_tag_moves_on_to_the_next_mirror() -> None:
    docker = FakeDocker({_GCR, _HUB}, tag_ok=False)
    ok, _, lines = _pull(docker)
    assert not ok
    assert docker.tags == [[_GCR, _ECR], [_HUB, _ECR]]
    assert f"docker tag {_GCR} {_ECR}: no such image" in lines[-1]


def test_annotations_are_escaped_for_github_actions() -> None:
    assert (
        script.annotated("error", "50% done\nnext", annotate=True) == "::error::50%25 done%0Anext"
    )
    assert script.annotated("warning", "plain", annotate=False) == "warning: plain"


# --- the command line -----------------------------------------------------------


def _dockerfile(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "Dockerfile"
    path.write_text(text, encoding="utf-8")
    return path


def test_main_refuses_a_dockerfile_with_no_base_image(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main([str(_dockerfile(tmp_path, "# nothing\n"))]) == 2
    assert "names no base image" in capsys.readouterr().out


def test_main_refuses_an_unreadable_dockerfile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main([str(tmp_path / "missing")]) == 2
    assert "cannot read" in capsys.readouterr().out


def test_main_reports_a_missing_docker_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_docker(*_: object, **__: object) -> NoReturn:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(script.subprocess, "run", no_docker)
    assert script.main([str(_dockerfile(tmp_path, f"FROM {_ECR}\n"))]) == 2
    assert "error: cannot run docker" in capsys.readouterr().out


def test_main_pulls_every_base_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dockerfile = _dockerfile(tmp_path, f"FROM {_ECR} AS lock\nFROM alpine:3\n")
    docker = FakeDocker({_ECR})
    monkeypatch.setattr(script, "_docker", docker)
    # Zero waits skip the real sleep.
    monkeypatch.setattr(script, "BACKOFF", (0, 0, 0))
    assert script.main([str(dockerfile)]) == 1
    docker.reachable.add("alpine:3")
    docker.calls.clear()
    assert script.main([str(dockerfile)]) == 0
    assert docker.pulls == [_ECR, "alpine:3"]


def test_main_annotates_in_github_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dockerfile = _dockerfile(tmp_path, f"FROM {_ECR}\n")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(script, "BACKOFF", (0, 0, 0))
    monkeypatch.setattr(script, "_docker", FakeDocker({_GCR}))
    assert script.main([str(dockerfile)]) == 0
    assert f"::warning::{_ECR} was unavailable; pulled {_GCR} instead" in capsys.readouterr().out
    monkeypatch.setattr(script, "_docker", FakeDocker(set()))
    assert script.main([str(dockerfile)]) == 1
    assert f"::error::could not pull {_ECR} from any source" in capsys.readouterr().out
