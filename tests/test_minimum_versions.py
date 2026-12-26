"""Pin CI's ``minimum`` job, which tests the oldest versions pyproject.toml allows.

Every other job installs ``uv.lock``, so a declared minimum that no longer works
would go unnoticed. These tests keep the job installing the minimums of the core
dependencies and of every extra, and check the script that confirms it did.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import importlib.util
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import tomllib
import yaml
from packaging.requirements import Requirement

from conftest import FORBID_IMPORT_SKIPS_ENV

if TYPE_CHECKING:
    from types import ModuleType

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github" / "scripts" / "check_minimum_versions.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_minimum_versions", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load_script()


@pytest.fixture(scope="module")
def pyproject_data() -> dict[str, Any]:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


@pytest.fixture(scope="module")
def project(pyproject_data: dict[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = pyproject_data["project"]
    return data


@pytest.fixture(scope="module")
def job() -> dict[str, Any]:
    workflow = yaml.safe_load((_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    loaded: dict[str, Any] = workflow["jobs"]["minimum"]
    return loaded


def _step(job: dict[str, Any], command: str, entry: str) -> dict[str, Any]:
    """The one step of a matrix entry with a line that starts with ``command``."""
    (step,) = (
        step
        for step in job["steps"]
        if any(line.startswith(command) for line in str(step.get("run", "")).splitlines())
        and step.get("if") in (None, f"matrix.dependencies == '{entry}'")
    )
    found: dict[str, Any] = step
    return found


def _install(job: dict[str, Any], entry: str) -> str:
    """The install command of a matrix entry."""
    run = str(_step(job, "uv pip install", entry)["run"])
    (line,) = (line for line in run.splitlines() if line.startswith("uv pip install"))
    return line


class TestTheJob:
    def test_it_installs_the_minimums_on_the_oldest_python(
        self, job: dict[str, Any], project: dict[str, Any]
    ) -> None:
        assert "if" not in job, "the job must run on every pull request"
        assert job["env"]["UV_RESOLUTION"] == "lowest-direct"
        (python,) = (
            step["with"]["python-version"]
            for step in job["steps"]
            if str(step.get("uses", "")).startswith("actions/setup-python@")
        )
        assert project["requires-python"] == f">={python}"

    def test_indirect_dependencies_stop_at_a_fixed_date(self, job: dict[str, Any]) -> None:
        # uv also takes "7 days", which would move on its own.
        cutoff = datetime.date.fromisoformat(job["env"]["UV_EXCLUDE_NEWER"])
        assert cutoff < datetime.datetime.now(datetime.UTC).date()

    def test_the_two_entries_reach_every_dependency(self, job: dict[str, Any]) -> None:
        assert job["strategy"]["matrix"] == {"dependencies": ["core", "extras"]}
        core = _install(job, "core")
        assert " -e . " in core
        assert "extra" not in core, "an extra can raise a core dependency above its minimum"
        extras = _install(job, "extras")
        assert "--all-extras -r pyproject.toml -e ." in extras
        assert "--torch-backend cpu" in extras

    def test_the_core_entry_uses_the_dev_extras_test_tools(
        self, job: dict[str, Any], project: dict[str, Any]
    ) -> None:
        tools = re.findall(r'"([^"]+)"', _install(job, "core").split(" -e . ", 1)[1])
        assert {Requirement(tool).name for tool in tools} == {"pytest", "hypothesis"}
        assert set(tools) <= set(project["optional-dependencies"]["dev"])

    def test_the_core_entry_builds_with_the_oldest_build_tools(
        self, job: dict[str, Any], pyproject_data: dict[str, Any]
    ) -> None:
        run = str(_step(job, "uv pip install", "core")["run"])
        constraint = re.search(r'^echo "([^"]+)" > (\S+)$', run, flags=re.MULTILINE)
        assert constraint
        assert [constraint.group(1).replace("==", ">=")] == pyproject_data["build-system"][
            "requires"
        ]
        assert f"--build-constraints {constraint.group(2)} " in _install(job, "core")

    def test_the_guide_gives_the_same_versions(self, job: dict[str, Any]) -> None:
        guide = (_ROOT / "docs" / "development.md").read_text(encoding="utf-8")
        cutoff = job["env"]["UV_EXCLUDE_NEWER"]
        packages = _install(job, "core").split(" -e . ", 1)[1]
        # Flags, not exported variables: `uv lock` in the same shell would read
        # those and downgrade the whole lock.
        assert f"--resolution lowest-direct --exclude-newer {cutoff} -e . {packages}\n" in guide
        assert "export UV_" not in guide

    @pytest.mark.parametrize("entry", ["core", "extras"])
    def test_each_entry_checks_its_versions_before_the_tests(
        self, job: dict[str, Any], entry: str
    ) -> None:
        steps = job["steps"]
        script = _step(job, "python .github/scripts/check_minimum_versions.py", entry)
        tests = _step(job, "pytest", entry)
        assert script["run"].endswith(" ${{ matrix.dependencies }}")
        assert tests["run"] == 'pytest -q -m "not slow"'
        assert steps.index(_step(job, "uv pip install", entry)) < steps.index(script)
        assert steps.index(script) < steps.index(tests)

    def test_a_skipped_import_fails_when_every_extra_is_installed(
        self, job: dict[str, Any]
    ) -> None:
        strict = _step(job, "pytest", "extras")["env"][FORBID_IMPORT_SKIPS_ENV]
        assert strict == "${{ matrix.dependencies == 'extras' && '1' || '0' }}"


class TestDeclared:
    def test_core_and_extras_cover_pyproject(self, project: dict[str, Any]) -> None:
        core = check.declared(_ROOT / "pyproject.toml", "core")
        extras = check.declared(_ROOT / "pyproject.toml", "extras")
        assert [str(r) for r in core] == [str(Requirement(s)) for s in project["dependencies"]]
        listed = {str(Requirement(s)) for e in project["optional-dependencies"].values() for s in e}
        assert {str(r) for r in extras} == listed

    @pytest.mark.parametrize("scope", ["core", "extras"])
    def test_every_dependency_declares_a_minimum(self, scope: str) -> None:
        for requirement in check.declared(_ROOT / "pyproject.toml", scope):
            assert check.minimum(requirement) is not None, requirement


class TestVersionProblems:
    @pytest.fixture(autouse=True)
    def _installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        versions = {"torch": "2.1.0+cpu", "rich": "14.2.0", "joblib": "1.3.0"}

        def version(name: str) -> str:
            if name not in versions:
                raise importlib.metadata.PackageNotFoundError(name)
            return versions[name]

        monkeypatch.setattr(importlib.metadata, "version", version)

    @pytest.mark.parametrize("spec", ["joblib>=1.3", "torch>=2.1", "joblib>=1.3,!=1.4.0"])
    def test_accepts_the_minimum(self, spec: str) -> None:
        assert check.version_problems([Requirement(spec)]) == []

    @pytest.mark.parametrize(
        ("spec", "problem"),
        [
            ("rich>=13.0", "rich 14.2.0 is installed, not the minimum 13.0"),
            ("torch>=2.2", "torch 2.1.0+cpu is installed, not the minimum 2.2"),
            ("umap-learn>=0.5.5", "umap-learn is not installed"),
            ("joblib", "joblib declares no minimum version"),
        ],
    )
    def test_reports_anything_else(self, spec: str, problem: str) -> None:
        assert check.version_problems([Requirement(spec)]) == [problem]


class TestImports:
    def test_reports_a_module_that_fails_for_any_reason(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # umap-learn 0.5.0 installs cleanly and raises a TypeError on import.
        (tmp_path / "tulip_broken_module.py").write_text("raise TypeError('old')\n", "utf-8")
        monkeypatch.syspath_prepend(tmp_path)
        assert check.import_problems(["json", "tulip_broken_module"]) == [
            "tulip_broken_module fails to import: TypeError: old"
        ]

    def test_covers_the_packages_no_test_imports(self) -> None:
        assert {"anthropic", "datasets", "speechbrain"} <= set(check.extra_modules())


class TestMain:
    @pytest.fixture
    def pyproject(self, tmp_path: Path) -> Path:
        installed = importlib.metadata.version("packaging")
        path = tmp_path / "pyproject.toml"
        path.write_text(
            f'[project]\ndependencies = ["packaging>={installed}"]\n'
            f'[project.optional-dependencies]\nx = ["packaging>={installed}"]\n'
            'y = ["packaging>=1.0"]\n',
            encoding="utf-8",
        )
        return path

    def test_passes_at_the_minimum(
        self, pyproject: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert check.main(["core", "--pyproject", str(pyproject)]) == 0
        assert "all 1 core dependencies" in capsys.readouterr().out

    def test_fails_when_any_extra_is_above_it(
        self,
        pyproject: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(check, "extra_modules", list)
        assert check.main(["extras", "--pyproject", str(pyproject)]) == 1
        assert "::error::packaging" in capsys.readouterr().out

    def test_fails_when_an_extra_does_not_import(
        self,
        pyproject: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(check, "version_problems", lambda requirements: [])
        monkeypatch.setattr(check, "extra_modules", lambda: ["tulip_no_such_module"])
        assert check.main(["extras", "--pyproject", str(pyproject)]) == 1
        assert "tulip_no_such_module fails to import" in capsys.readouterr().out
