"""The packaging check: .github/scripts/check_wheel.py.

CI's ``build`` job and ``just build`` run the script on a real wheel. These tests
cover what it reports for a bad one, without building or installing anything.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import tomllib

if TYPE_CHECKING:
    from types import ModuleType

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github" / "scripts" / "check_wheel.py"

_PROJECT = {"name": "tulip-dialect", "version": "1.2.3", "license": "Apache-2.0"}
_GOOD = {"version": "1.2.3", "licence": "Apache-2.0", "missing": []}


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_wheel", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load_script()


def _dist(folder: Path, *names: str) -> Path:
    for name in names:
        (folder / name).touch()
    return folder


# --- which wheel ------------------------------------------------------------------


def test_finds_the_current_version_among_older_builds(tmp_path: Path) -> None:
    wheel = "tulip_dialect-1.2.3-py3-none-any.whl"
    dist = _dist(
        tmp_path, "tulip_dialect-1.2.2-py3-none-any.whl", wheel, "tulip_dialect-1.2.3.tar.gz"
    )
    assert check.find_wheel(dist, _PROJECT) == dist / wheel


@pytest.mark.parametrize(
    "names",
    [
        (),
        ("tulip_dialect-1.2.2-py3-none-any.whl",),
        ("tulip_dialect-1.2.3.dev1-py3-none-any.whl",),
        ("tulip_dialect-1.2.3-py3-none-any.whl", "tulip_dialect-1.2.3-cp312-cp312-win_amd64.whl"),
    ],
    ids=["none", "old", "dev", "two"],
)
def test_refuses_to_guess_the_wheel(tmp_path: Path, names: tuple[str, ...]) -> None:
    with pytest.raises(check.WheelError, match=r"expected one tulip_dialect-1\.2\.3 wheel"):
        check.find_wheel(_dist(tmp_path, *names), _PROJECT)


# --- what it holds ----------------------------------------------------------------


def test_a_good_wheel_has_no_problems() -> None:
    assert check.problems(_GOOD, "tulip 1.2.3\n", _PROJECT) == []
    coloured = "tulip \x1b[1;36m1.2\x1b[0m.\x1b[1;36m3\x1b[0m\n"
    assert check.problems(_GOOD, coloured, _PROJECT) == []


@pytest.mark.parametrize(
    ("facts", "command_output", "expected"),
    [
        ({"missing": ["py.typed"]}, "tulip 1.2.3", "py.typed is not in the wheel"),
        ({"version": "0.0.0"}, "tulip 1.2.3", "installed tulip reports 0.0.0"),
        ({"licence": "MIT"}, "tulip 1.2.3", "licence is MIT"),
        ({"licence": None}, "tulip 1.2.3", "licence is None"),
        ({}, "tulip 0.0.0", "`tulip --version` printed 'tulip 0.0.0'"),
    ],
    ids=["file", "version", "licence", "no-licence", "command"],
)
def test_reports_each_problem(facts: dict[str, Any], command_output: str, expected: str) -> None:
    (problem,) = check.problems(_GOOD | facts, command_output, _PROJECT)
    assert expected in problem


def test_checks_every_data_file_the_package_has() -> None:
    package = _ROOT / "src" / "tulip"
    data = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file() and path.suffix not in {".py", ".pyc"}
    }
    assert set(check.PACKAGE_DATA) == data


def test_the_probe_reads_the_installed_package(tmp_path: Path) -> None:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    command = [sys.executable, "-c", check.PROBE, project["name"], *check.PACKAGE_DATA, "absent"]
    facts = json.loads(check.run(command, cwd=tmp_path))
    assert facts == {
        "version": project["version"],
        "licence": project["license"],
        "missing": ["absent"],
    }


# --- running it -------------------------------------------------------------------


def test_run_ignores_pythonpath(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    command = [sys.executable, "-c", "import os; print(os.environ.get('PYTHONPATH'))"]
    assert check.run(command, cwd=tmp_path).strip() == "None"


def test_run_stops_on_a_failing_command(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    command = [sys.executable, "-c", "print('why it failed'); raise SystemExit(3)"]
    with pytest.raises(check.WheelError, match="exit code 3"):
        check.run(command, cwd=tmp_path)
    assert "why it failed" in capfd.readouterr().err


def test_finds_uv_next_to_the_interpreter_or_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check.importlib.util, "find_spec", lambda name: object())
    assert check.uv_command() == [sys.executable, "-m", "uv"]
    monkeypatch.setattr(check.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(check.shutil, "which", lambda name: "/usr/bin/uv")
    assert check.uv_command() == ["/usr/bin/uv"]
    monkeypatch.setattr(check.shutil, "which", lambda name: None)
    with pytest.raises(check.WheelError, match="just install"):
        check.uv_command()


def test_installs_the_wheel_at_the_locked_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(check, "uv_command", lambda: ["uv"])
    monkeypatch.setattr(check, "run", lambda command, cwd: commands.append((command, cwd)))
    wheel = tmp_path / "tulip.whl"
    scripts = check.install(wheel, tmp_path)
    (export, export_cwd), (venv, _), (install, _) = commands
    assert export[:3] == ["uv", "export", "--locked"]
    assert "--no-header" in export, "pip on Windows may fail to read the path in it"
    # --locked compares pyproject.toml with uv.lock, so it must run in the checkout.
    assert export_cwd == _ROOT
    locked = export[export.index("--output-file") + 1]
    assert venv == [sys.executable, "-m", "venv", str(tmp_path / "venv")]
    assert install[0] == str(scripts / "python") and scripts.parent == tmp_path / "venv"
    assert install[-3:] == ["--constraint", locked, str(wheel)]


@pytest.mark.parametrize(
    ("missing", "code"), [([], 0), (["py.typed"], 1)], ids=["good wheel", "bad wheel"]
)
def test_main_exit_code(
    missing: list[str],
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    facts = {"version": project["version"], "licence": project["license"], "missing": missing}

    def run(command: list[str], cwd: Path) -> str:
        assert cwd != _ROOT, "the checkout must not be importable"
        if command[-1] == "--version":
            return f"tulip {project['version']}\n"
        return json.dumps(facts)

    monkeypatch.setattr(check, "find_wheel", lambda dist, project: dist / "tulip.whl")
    monkeypatch.setattr(check, "install", lambda wheel, folder: folder)
    monkeypatch.setattr(check, "run", run)
    assert check.main() == code
    output = capsys.readouterr()
    assert ("wheel ok" in output.out) == (code == 0)
    assert ("py.typed is not in the wheel" in output.err) == (code == 1)


def test_main_fails_without_a_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_wheel(dist: Path, project: dict[str, Any]) -> Path:
        raise check.WheelError(f"no wheel in {dist}")

    monkeypatch.setattr(check, "find_wheel", no_wheel)
    assert check.main() == 1
    assert "error: no wheel in" in capsys.readouterr().err
