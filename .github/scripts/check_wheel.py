"""Install the built wheel into a clean environment and check what it holds.

An editable install reads the source tree, so it hides a data file that the wheel
leaves out. This installs the wheel from ``dist/`` the way a user would, then checks
its data files, version, licence and ``tulip`` command. The dependencies come at the
versions ``uv.lock`` pins, so a new release of one cannot fail the check.

CI's ``build`` job and ``just build`` both run it after ``python -m build``. It
needs uv, and network access to install the dependencies.

Exit codes: 0 the wheel is good, 1 it is not, or could not be checked.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[2]

#: Files that are not Python modules, so only the wheel's own packaging rules put
#: them there. Paths are relative to the installed ``tulip`` package.
PACKAGE_DATA = (
    "py.typed",
    "features/text/lexicons/dialect_markers.yaml",
    "features/text/lexicons/isoglosses.yaml",
    "features/text/lexicons/phonological_rules.yaml",
    "viz/outline.geojson",
)

#: Runs inside the clean environment and prints what is installed there.
PROBE = """
import json, sys
from importlib.metadata import metadata
from importlib.resources import files

import tulip

name, *data = sys.argv[1:]
print(json.dumps({
    "version": tulip.__version__,
    "licence": metadata(name)["License-Expression"],
    "missing": [path for path in data if not files("tulip").joinpath(path).is_file()],
}))
"""


class WheelError(Exception):
    """The wheel is missing, or a step needed to check it failed."""


def run(command: list[str], cwd: Path) -> str:
    """Run ``command`` and return what it printed. Raises :class:`WheelError`."""
    # PYTHONPATH could put the checkout's own tulip in front of the wheel's.
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    # Every command is built in this file from the interpreter, uv and the wheel.
    completed = subprocess.run(  # noqa: S603
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        raise WheelError(f"exit code {completed.returncode} from: {' '.join(command[:4])} ...")
    return completed.stdout


def uv_command() -> list[str]:
    """How to run uv: the module next to this interpreter, else uv on PATH."""
    if importlib.util.find_spec("uv") is not None:
        return [sys.executable, "-m", "uv"]
    found = shutil.which("uv")
    if found:
        return [found]
    raise WheelError("uv is not installed; `just install` installs it")


def find_wheel(dist: Path, project: dict[str, Any]) -> Path:
    """The wheel of the project's current version, whatever else ``dist`` holds."""
    stem = f"{project['name'].replace('-', '_')}-{project['version']}"
    wheels = sorted(dist.glob(f"{stem}-*.whl"))
    if len(wheels) != 1:
        found = ", ".join(wheel.name for wheel in wheels) or "none"
        raise WheelError(f"expected one {stem} wheel in {dist}, found {found}; run the build first")
    return wheels[0]


def install(wheel: Path, folder: Path) -> Path:
    """Install ``wheel`` into a new environment in ``folder``; return its scripts folder."""
    constraints = folder / "locked.txt"
    # The header would hold this file's path, and the pip that comes with Python 3.11
    # cannot read every letter of it on Windows.
    export = ["export", "--locked", "--quiet", "--no-header", "--no-hashes", "--no-emit-project"]
    run([*uv_command(), *export, "--output-file", str(constraints)], cwd=ROOT)
    run([sys.executable, "-m", "venv", str(folder / "venv")], cwd=folder)
    scripts = folder / "venv" / ("Scripts" if os.name == "nt" else "bin")
    pip = [str(scripts / "python"), "-m", "pip", "install", "--quiet"]
    run([*pip, "--constraint", str(constraints), str(wheel)], cwd=folder)
    return scripts


def problems(facts: dict[str, Any], command_output: str, project: dict[str, Any]) -> list[str]:
    """One line for each way the installed wheel differs from ``project``."""
    found = [f"{path} is not in the wheel" for path in facts["missing"]]
    version, licence = project["version"], project["license"]
    if facts["version"] != version:
        # A wrong distribution name in the version lookup reports the fallback.
        found.append(f"installed tulip reports {facts['version']}, pyproject.toml says {version}")
    # Rich adds colour codes when FORCE_COLOR is set, even to a pipe.
    printed = re.sub(r"\x1b\[[0-9;]*m", "", command_output).strip()
    if printed != f"tulip {version}":
        found.append(f"`tulip --version` printed {printed!r}, not 'tulip {version}'")
    if facts["licence"] != licence:
        # PyPI shows the wheel's License-Expression.
        found.append(f"the wheel's licence is {facts['licence']}, pyproject.toml says {licence}")
    return found


def main() -> int:
    """Check the wheel in ``dist/`` and print what is wrong with it."""
    with (ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    try:
        wheel = find_wheel(ROOT / "dist", project)
        # On Windows a virus scanner can still hold a new file when this ends.
        with tempfile.TemporaryDirectory(prefix="tulip-", ignore_cleanup_errors=True) as name:
            folder = Path(name).resolve()
            scripts = install(wheel, folder)
            probe = [str(scripts / "python"), "-c", PROBE, project["name"], *PACKAGE_DATA]
            facts = json.loads(run(probe, cwd=folder))
            command_output = run([str(scripts / "tulip"), "--version"], cwd=folder)
    except WheelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    found = problems(facts, command_output, project)
    for problem in found:
        print(f"error: {problem}", file=sys.stderr)
    if not found:
        print(f"wheel ok: {wheel.name}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
