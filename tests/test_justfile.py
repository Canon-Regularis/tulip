"""Keep the justfile in step with ci.yml.

``just check`` and ``just build`` promise what CI will say, so a gate that only CI
runs makes that promise false. These tests compare the commands in both files. A new
CI job or `run:` step fails here until a recipe runs it, or until the job is listed as
one that has no recipe. A check added as an action (`uses:`) is not seen.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_JUSTFILE = (_ROOT / "justfile").read_text(encoding="utf-8")

#: The CI jobs with no recipe. The justfile's header lists them and says why.
_NO_RECIPE = {"repro", "minimum", "docker", "docker-serve"}

#: How a recipe spells a command that CI calls by name, because CI activates the
#: environment and a recipe does not. The first match applies.
_SPELLINGS = (
    ("{{ lint-imports }}", "lint-imports"),
    ("{{ py }} -m uv tool run ", "uvx "),
    ("{{ py }} -m tulip.cli.app ", "tulip "),
    ("{{ py }} -m ", ""),
    ("{{ py }} ", "python "),
)

#: Options that change what a command prints or writes, never whether it passes.
_OUTPUT_OPTIONS = (" --quiet", " --format=github", " --cov-report=xml")


def _without_output_options(command: str) -> str:
    for option in _OUTPUT_OPTIONS:
        command = command.replace(option, "")
    return command


def _recipe(name: str) -> list[str]:
    """The commands of a recipe, written the way CI writes them."""
    match = re.search(rf"^{name}:[^\n]*\n((?: {{4}}[^\n]+\n)+)", _JUSTFILE, flags=re.MULTILINE)
    assert match, f"the justfile has no `{name}` recipe with commands"
    commands = []
    for line in match.group(1).splitlines():
        command = line.removeprefix("    ")
        for spelling, called in _SPELLINGS:
            if command.startswith(spelling):
                command = called + command.removeprefix(spelling)
                break
        else:
            pytest.fail(f"`{name}` must run this from .venv, not from PATH: {command}")
        commands.append(_without_output_options(command))
    return commands


def _check_commands() -> list[str]:
    """Every command ``just check`` runs."""
    match = re.search(r"^check: (.+)$", _JUSTFILE, flags=re.MULTILINE)
    assert match, "the justfile has no `check` recipe"
    return [command for name in match.group(1).split() for command in _recipe(name)]


def _ci_jobs() -> dict[str, dict[str, Any]]:
    workflow = yaml.safe_load((_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs: dict[str, dict[str, Any]] = workflow["jobs"]
    return jobs


def _ci_commands(job: str) -> list[str]:
    """The commands a CI job runs, without the one that installs its environment."""
    return [
        _without_output_options(line).removeprefix("python -m ")
        for step in _ci_jobs()[job]["steps"]
        for line in str(step.get("run", "")).splitlines()
        # `just install` does this, and test_ci_locked_installs.py compares the two.
        if not re.fullmatch(r"uv sync --locked( --extra \S+)*", line)
    ]


@pytest.mark.parametrize("job", sorted(set(_ci_jobs()) - _NO_RECIPE - {"build"}))
def test_just_check_runs_every_command_of_the_ci_job(job: str) -> None:
    commands = _ci_commands(job)
    assert commands, f"{job} runs nothing"
    missing = [command for command in commands if command not in _check_commands()]
    assert not missing, f"add these to `just check`, or list the {job} job as having no recipe"


def test_just_check_runs_nothing_ci_does_not() -> None:
    ci = {command for job in set(_ci_jobs()) - _NO_RECIPE for command in _ci_commands(job)}
    assert [command for command in _check_commands() if command not in ci] == []


def test_just_build_runs_the_ci_build_job() -> None:
    assert _recipe("build") == _ci_commands("build")


def test_the_justfile_names_the_ci_jobs_it_leaves_out() -> None:
    header = " ".join(
        line.removeprefix("# ") for line in _JUSTFILE.split("\n\n", 1)[0].splitlines()
    )
    match = re.search(r"These CI jobs have no recipe, [^:]+: ([^.]+)\.", header)
    assert match, "the header does not say which CI jobs have no recipe"
    assert set(match.group(1).split(", ")) == _NO_RECIPE
    assert set(_ci_jobs()) >= _NO_RECIPE, "a job listed as having no recipe is gone from CI"
