"""Pin how both Docker images install tulip, and how CI checks the repro image.

The images install the exact versions in uv.lock, and the reproduce image keeps
uv.lock beside the code because provenance reads the locked versions from it.
Without the lock, provenance records no versions and the image can never match
the committed board; without the pins, the image runs whatever is newest on
build day. These tests read the committed Dockerfiles and the CI workflow, and
run CI's own check scripts, so a change that quietly brings either problem back
fails here first.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
import yaml

from tulip.evaluation._provenance_env import KEY_DEPENDENCIES

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_IMAGES = {"Dockerfile": "tulip-repro", "Dockerfile.serve": "tulip-serve"}
_JOBS = {"tulip-repro": "docker", "tulip-serve": "docker-serve"}
_LOCKED_STEP = "Check the image runs the locked dependencies"
_REPRO_STEP = "Reproduce the committed board with the default command"


def _stages(dockerfile: str) -> list[str]:
    """The Dockerfile split into its build stages, each starting at a FROM line."""
    text = (_ROOT / dockerfile).read_text(encoding="utf-8")
    parts = re.split(r"^(?=FROM )", text, flags=re.MULTILINE)
    return [part for part in parts if part.startswith("FROM ")]


def _instructions(stage: str) -> list[str]:
    """The stage's instructions, comments dropped and continuations joined."""
    joined = re.sub(r"\\\n\s*", " ", stage)
    lines = (line.strip() for line in joined.splitlines() if not line.startswith("#"))
    return [line for line in lines if line]


def _release_uv_pin() -> str:
    text = (_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    match = re.search(r'"uv==(\d+\.\d+\.\d+)"', text)
    assert match, "release.yml should pin uv for its SBOM step"
    return match.group(1)


@pytest.fixture(scope="module")
def ci_jobs() -> dict[str, Any]:
    workflow: dict[str, Any] = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    jobs: dict[str, Any] = workflow["jobs"]
    return jobs


def _steps(ci_jobs: dict[str, Any], job: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = ci_jobs[job]["steps"]
    return steps


def _step_run(ci_jobs: dict[str, Any], job: str, name: str) -> str:
    for step in _steps(ci_jobs, job):
        if step.get("name") == name:
            return str(step["run"])
    raise AssertionError(f"job {job!r} has no step named {name!r}")


def _step_position(ci_jobs: dict[str, Any], job: str, name: str) -> int:
    names = [step.get("name") for step in _steps(ci_jobs, job)]
    return names.index(name)


def _heredoc(run: str, opener: str) -> str:
    match = re.search(re.escape(opener) + r"\n(.*?)\nPY\n", run, re.DOTALL)
    assert match, f"expected one Python heredoc after {opener!r}"
    return match.group(1)


# --- the Dockerfiles -------------------------------------------------------------


@pytest.mark.parametrize("dockerfile", sorted(_IMAGES))
def test_a_lock_stage_exports_uv_lock_with_the_release_uv_pin(dockerfile: str) -> None:
    lock, _ = _stages(dockerfile)
    assert lock.split("\n", 1)[0].endswith(" AS lock")
    steps = _instructions(lock)
    pin = f'"uv=={_release_uv_pin()}"'
    assert f"RUN pip install --no-cache-dir --disable-pip-version-check {pin}" in steps
    assert "COPY pyproject.toml uv.lock ./" in steps
    export = next(step for step in steps if "uv export" in step)
    flags = ("--frozen", "--no-dev", "--no-hashes", "--no-emit-project", "-o /requirements.txt")
    for flag in flags:
        assert flag in export


def test_only_the_serving_image_exports_the_serve_extra() -> None:
    def export(dockerfile: str) -> str:
        return next(step for step in _instructions(_stages(dockerfile)[0]) if "uv export" in step)

    assert "--extra serve" in export("Dockerfile.serve")
    assert "--extra" not in export("Dockerfile")


@pytest.mark.parametrize("dockerfile", sorted(_IMAGES))
def test_the_image_installs_exactly_the_locked_closure(dockerfile: str) -> None:
    _, final = _stages(dockerfile)
    steps = _instructions(final)
    copy_lock = steps.index("COPY --from=lock /requirements.txt /tmp/requirements.txt")
    deps = steps.index("RUN pip install --no-deps -r /tmp/requirements.txt")
    source = steps.index("COPY src ./src")
    project = steps.index("RUN pip install --no-deps . && pip check")
    # Dependencies come before the source, so a code edit keeps their layer cached.
    assert copy_lock < deps < source < project
    # Nothing else installs a package, so nothing can float past the lock.
    installs = [step for step in steps if "pip install" in step]
    assert installs == [steps[deps], steps[project]]


@pytest.mark.parametrize("dockerfile", sorted(_IMAGES))
def test_the_lock_ships_in_the_image_and_uv_does_not(dockerfile: str) -> None:
    _, final = _stages(dockerfile)
    steps = _instructions(final)
    assert "COPY pyproject.toml uv.lock README.md LICENSE ./" in steps
    assert "WORKDIR /app" in steps
    assert not any("uv==" in step or "uv export" in step for step in steps)


def test_every_stage_uses_one_base_image_pinned_by_digest() -> None:
    # The Docker Hub name, because Dependabot cannot list the tags on AWS's mirror
    # reliably: https://github.com/dependabot/dependabot-core/issues/11921
    bases = {
        stage.split("\n", 1)[0].split()[1]
        for dockerfile in _IMAGES
        for stage in _stages(dockerfile)
    }
    (base,) = bases
    assert re.fullmatch(r"python:3\.\d+-slim@sha256:[0-9a-f]{64}", base), base


def test_the_reproduce_image_still_reproduces_by_default() -> None:
    _, final = _stages("Dockerfile")
    assert 'CMD ["tulip", "repro", "from-scratch", "benchmarks/suite.yaml"]' in _instructions(final)


def _ignored(path: str, pattern: str) -> bool:
    """Whether a .dockerignore ``pattern`` drops ``path`` from the build context.

    Close enough to Docker's rules for root-level files: a leading ``/`` is
    dropped, ``**/`` matches any number of directories (none included), and a
    pattern that names a directory drops everything under it.
    """
    candidates = [pattern.lstrip("/").rstrip("/")]
    while candidates[-1].startswith("**/"):
        candidates.append(candidates[-1].removeprefix("**/"))
    return any(fnmatch.fnmatchcase(path, c) or path.startswith(f"{c}/") for c in candidates)


@pytest.mark.parametrize(
    ("pattern", "ignored"),
    [
        ("uv.lock", True),
        ("/uv.lock", True),
        ("**/uv.lock", True),
        ("**/*.lock", True),
        ("*.toml", True),
        ("docs", False),
        ("**/__pycache__", False),
    ],
)
def test_the_ignore_matcher_follows_docker_rules(pattern: str, ignored: bool) -> None:
    path = "pyproject.toml" if "toml" in pattern else "uv.lock"
    assert _ignored(path, pattern) is ignored


def test_dockerignore_keeps_the_lock_and_the_project_file() -> None:
    lines = (_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    patterns = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    for kept in ("uv.lock", "pyproject.toml"):
        assert not any(_ignored(kept, p) for p in patterns if not p.startswith("!")), kept


# --- the CI jobs -----------------------------------------------------------------


def test_ci_runs_the_reproduce_image_with_its_default_command(ci_jobs: dict[str, Any]) -> None:
    run = _step_run(ci_jobs, "docker", _REPRO_STEP)
    commands = re.findall(r"docker run[^\n]*", run)
    assert commands == ['docker run --rm tulip-repro 2>&1 | tee "$RUNNER_TEMP/repro.log"']


@pytest.mark.parametrize("image", sorted(_JOBS))
def test_each_image_is_checked_for_the_locked_versions_before_its_probe(
    ci_jobs: dict[str, Any], image: str
) -> None:
    job = _JOBS[image]
    run = _step_run(ci_jobs, job, _LOCKED_STEP)
    assert f"docker run --rm -i {image} python - <<'PY'" in run
    later = _REPRO_STEP if job == "docker" else "Start the container and probe the API"
    assert _step_position(ci_jobs, job, _LOCKED_STEP) < _step_position(ci_jobs, job, later)


def test_both_jobs_run_the_same_locked_check(ci_jobs: dict[str, Any]) -> None:
    repro = _step_run(ci_jobs, "docker", _LOCKED_STEP).replace("tulip-repro", "IMAGE")
    serve = _step_run(ci_jobs, "docker-serve", _LOCKED_STEP).replace("tulip-serve", "IMAGE")
    assert repro == serve


# --- the locked-versions check, run for real -------------------------------------


def _locked_check(ci_jobs: dict[str, Any]) -> str:
    return _heredoc(
        _step_run(ci_jobs, "docker", _LOCKED_STEP), "docker run --rm -i tulip-repro python - <<'PY'"
    )


def _run_locked_check(
    ci_jobs: dict[str, Any], root: Path, versions: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    (root / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    packages = "".join(
        f'[[package]]\nname = "{name}"\nversion = "{pinned}"\n\n'
        for name, pinned in versions.items()
    )
    (root / "uv.lock").write_text(f"version = 1\n\n{packages}", encoding="utf-8")
    # The script is this repository's own workflow text.
    return subprocess.run(  # noqa: S603  (trusted, committed input)
        [sys.executable, "-c", _locked_check(ci_jobs)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_locked_check_passes_when_the_installed_versions_match(
    ci_jobs: dict[str, Any], tmp_path: Path
) -> None:
    installed = {name: version(name) for name in KEY_DEPENDENCIES}
    result = _run_locked_check(ci_jobs, tmp_path, installed)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "locked versions installed:" in result.stdout


def test_the_locked_check_fails_on_a_version_the_lock_does_not_pin(
    ci_jobs: dict[str, Any], tmp_path: Path
) -> None:
    versions = {name: version(name) for name in KEY_DEPENDENCIES}
    versions["numpy"] = "0.0.1"
    result = _run_locked_check(ci_jobs, tmp_path, versions)
    assert result.returncode == 1
    assert f"::error::numpy {version('numpy')} is installed but uv.lock pins 0.0.1" in result.stdout


def test_the_locked_check_fails_when_the_image_has_no_locked_versions(
    ci_jobs: dict[str, Any], tmp_path: Path
) -> None:
    result = _run_locked_check(ci_jobs, tmp_path, {})
    assert result.returncode == 1
    assert "::error::uv.lock gave versions for []" in result.stdout


# --- the drift classifier, run for real ------------------------------------------

_HEADER = "reproduction FAILED: {n} artifact(s) drifted:\n"
_DIFFERS = "regenerated output differs from the committed artifact"


def _classify(
    ci_jobs: dict[str, Any], tmp_path: Path, status: int, log: str
) -> subprocess.CompletedProcess[str]:
    script = _heredoc(
        _step_run(ci_jobs, "docker", _REPRO_STEP),
        'python3 - "$status" "$RUNNER_TEMP/repro.log" <<\'PY\'',
    )
    log_path = tmp_path / "repro.log"
    log_path.write_text(log, encoding="utf-8")
    # The script is this repository's own workflow text.
    return subprocess.run(  # noqa: S603  (trusted, committed input)
        [sys.executable, "-c", script, str(status), str(log_path)],
        capture_output=True,
        text=True,
        check=False,
    )


def _drift_log(*lines: str) -> str:
    # Library warnings come first in a real log, and one of them is indented
    # like a drift line, so the classifier must read only the report.
    noise = "ConvergenceWarning: increase the number of iterations.\n  - not a drift line\n"
    return noise + _HEADER.format(n=len(lines)) + "".join(f"  - {line}\n" for line in lines)


def test_a_clean_reproduction_passes(ci_jobs: dict[str, Any], tmp_path: Path) -> None:
    result = _classify(ci_jobs, tmp_path, 0, "reproduced the committed leaderboard byte-for-byte\n")
    assert result.returncode == 0
    assert "::" not in result.stdout


def test_metric_drift_only_warns(ci_jobs: dict[str, Any], tmp_path: Path) -> None:
    log = _drift_log(
        f"leaderboard.md: {_DIFFERS}",
        f"significance-a.json: {_DIFFERS} (in best_model, models, pairwise)",
        f"provenance.json: {_DIFFERS} (in results)",
    )
    result = _classify(ci_jobs, tmp_path, 1, log)
    assert result.returncode == 0, result.stdout
    assert result.stdout.count("::warning::") == 3
    assert "::error::" not in result.stdout


@pytest.mark.parametrize(
    "line",
    [
        f"provenance.json: {_DIFFERS} (in environment)",
        f"provenance.json: {_DIFFERS} (in environment, results)",
        f"provenance.json: {_DIFFERS}",
        f"audio/provenance.json: {_DIFFERS} (in configs)",
        "provenance.json: committed artifact was not regenerated",
        "leaderboard.md: committed artifact was not regenerated",
        f"significance-a.json: {_DIFFERS} (in pairwise, seed)",
        f"text/significance-a.json: {_DIFFERS} (in n_resamples)",
        f"significance-a.json: {_DIFFERS}",
        f"analyses/transfer.json: {_DIFFERS} (in results)",
    ],
)
def test_anything_beyond_metric_drift_fails(
    ci_jobs: dict[str, Any], tmp_path: Path, line: str
) -> None:
    log = _drift_log(f"leaderboard.md: {_DIFFERS}", line)
    result = _classify(ci_jobs, tmp_path, 1, log)
    assert result.returncode == 1
    assert f"::error::{line}" in result.stdout


def test_nested_metric_drift_in_a_track_only_warns(ci_jobs: dict[str, Any], tmp_path: Path) -> None:
    log = _drift_log(f"audio/provenance.json: {_DIFFERS} (in results)")
    result = _classify(ci_jobs, tmp_path, 1, log)
    assert result.returncode == 0, result.stdout


def test_a_crash_before_the_comparison_fails(ci_jobs: dict[str, Any], tmp_path: Path) -> None:
    result = _classify(ci_jobs, tmp_path, 1, "Traceback (most recent call last):\n")
    assert result.returncode == 1
    assert "::error::the reproduce command failed (exit 1) before the comparison" in result.stdout


def test_a_failure_report_that_names_nothing_fails(ci_jobs: dict[str, Any], tmp_path: Path) -> None:
    result = _classify(ci_jobs, tmp_path, 1, _HEADER.format(n=0))
    assert result.returncode == 1


@pytest.mark.parametrize("image", sorted(_JOBS))
def test_each_job_pulls_its_base_images_right_before_building(
    ci_jobs: dict[str, Any], image: str
) -> None:
    job = _JOBS[image]
    dockerfile = next(name for name, tag in _IMAGES.items() if tag == image)
    pull = "Pull the base images"
    assert _step_run(ci_jobs, job, pull) == (
        f"python3 .github/scripts/pull_base_images.py {dockerfile}"
    )
    builds = [step for step in _steps(ci_jobs, job) if "docker build" in str(step.get("run", ""))]
    assert len(builds) == 1
    build = _step_position(ci_jobs, job, builds[0]["name"])
    assert _step_position(ci_jobs, job, pull) == build - 1
    # The build asks the registry in the Dockerfile unless these flags name the copy
    # the pull step got.
    (puller,) = (step for step in _steps(ci_jobs, job) if step.get("name") == pull)
    output = f"${{{{ steps.{puller['id']}.outputs.build-flags }}}}"
    assert builds[0]["env"] == {"BUILD_FLAGS": output}
    assert str(builds[0]["run"]).startswith("docker build $BUILD_FLAGS ")
    # That copy is in the local store: --pull would ask the registry again, and a
    # buildx builder has its own store that lacks it.
    assert "--pull" not in str(builds[0]["run"])
    for step in _steps(ci_jobs, job):
        assert "buildx" not in str(step.get("run", "")) + str(step.get("uses", ""))
