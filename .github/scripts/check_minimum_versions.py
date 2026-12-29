"""Check that an environment holds the oldest versions pyproject.toml allows.

CI's ``minimum`` job installs tulip with ``uv pip install --resolution
lowest-direct``. That option prefers each dependency's declared minimum but
quietly takes a newer version when another package needs one, so a minimum could
be declared and never tested. This script fails when an installed version is not
the declared one. For the extras it also imports the packages, because some have
no test that does, and an old release can install cleanly and still fail to
import.

``core`` checks tulip's own dependencies and ``extras`` checks every extra. No
single environment reaches all of them: FastAPI needs a newer pydantic than the
core minimum, and import-linter a newer rich.

Exit codes: 0 all at their minimum, 1 problems found.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import sys
from pathlib import Path

import tomllib
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]


def declared(pyproject: Path, scope: str) -> list[Requirement]:
    """The requirements ``scope`` covers: ``core``, or every extra's."""
    with pyproject.open("rb") as handle:
        project = tomllib.load(handle)["project"]
    if scope == "core":
        specs = project["dependencies"]
    else:
        specs = [spec for extra in project["optional-dependencies"].values() for spec in extra]
    return [Requirement(spec) for spec in dict.fromkeys(specs)]


def minimum(requirement: Requirement) -> Version | None:
    """The ``>=`` version a requirement declares, or ``None`` without one."""
    floors = [Version(spec.version) for spec in requirement.specifier if spec.operator == ">="]
    return max(floors, default=None)


def version_problems(requirements: list[Requirement]) -> list[str]:
    """One line for each requirement that is not installed at its minimum."""
    problems = []
    for requirement in requirements:
        floor = minimum(requirement)
        if floor is None:
            problems.append(f"{requirement} declares no minimum version")
            continue
        try:
            installed = Version(importlib.metadata.version(requirement.name))
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{requirement.name} is not installed")
            continue
        # CPU builds of torch carry a local version, as in 2.1.0+cpu.
        if Version(installed.public) != floor:
            problems.append(f"{requirement.name} {installed} is installed, not the minimum {floor}")
    return problems


def import_problems(modules: list[str]) -> list[str]:
    """One line for each module that fails to import, for whatever reason."""
    problems = []
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - an import can fail in any way
            problems.append(f"{module} fails to import: {type(exc).__name__}: {exc}")
    return problems


def extra_modules() -> list[str]:
    """The modules `tulip doctor` looks for, over every runtime extra."""
    from tulip.cli._doctor import probe_extras

    return sorted({module for extra in probe_extras() for module in extra.modules})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the installed minimum versions.")
    parser.add_argument("scope", choices=("core", "extras"))
    parser.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml")
    args = parser.parse_args(argv)

    requirements = declared(args.pyproject, args.scope)
    problems = version_problems(requirements)
    if args.scope == "extras":
        problems += import_problems(extra_modules())
    for problem in problems:
        print(f"::error::{problem}")
    if problems:
        return 1
    print(f"all {len(requirements)} {args.scope} dependencies are at their minimum version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
