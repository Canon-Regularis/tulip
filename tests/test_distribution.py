"""Tests for the distribution name, the installed version, and the install hints."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, metadata
from importlib.metadata import version as metadata_version
from pathlib import Path
from typing import TYPE_CHECKING

import tomllib

import tulip
from tulip import _distribution
from tulip._distribution import (
    DISTRIBUTION,
    UNINSTALLED_VERSION,
    install_command,
    installed_version,
)
from tulip.cli._doctor import ExtraStatus
from tulip.core.exceptions import MissingDependencyError

if TYPE_CHECKING:
    import pytest

# tests/ sits directly under the repository root.
_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _project() -> dict[str, object]:
    with _PYPROJECT.open("rb") as handle:
        project: dict[str, object] = tomllib.load(handle)["project"]
    return project


class TestInstalledVersion:
    def test_reads_the_distribution_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: list[str] = []

        def fake_version(name: str) -> str:
            asked.append(name)
            return "9.9.9"

        monkeypatch.setattr(_distribution, "version", fake_version)
        assert installed_version() == "9.9.9"
        assert asked == [DISTRIBUTION]

    def test_falls_back_when_tulip_is_not_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def missing(name: str) -> str:
            raise PackageNotFoundError(name)

        monkeypatch.setattr(_distribution, "version", missing)
        assert installed_version() == UNINSTALLED_VERSION


class TestMatchesPyproject:
    def test_distribution_name_is_the_published_name(self) -> None:
        assert _project()["name"] == DISTRIBUTION

    def test_installed_metadata_carries_the_project_version(self) -> None:
        # Fails with PackageNotFoundError when the lookup name is wrong, which is
        # how every clean install used to report the fallback version.
        assert metadata_version(DISTRIBUTION) == _project()["version"]

    def test_package_version_is_the_project_version(self) -> None:
        assert tulip.__version__ == _project()["version"]

    def test_installed_metadata_carries_the_project_licence(self) -> None:
        assert metadata(DISTRIBUTION)["License-Expression"] == _project()["license"]


class TestInstallCommand:
    def test_without_an_extra(self) -> None:
        assert install_command() == 'pip install "tulip-dialect"'

    def test_with_an_extra(self) -> None:
        assert install_command("hf") == 'pip install "tulip-dialect[hf]"'

    def test_missing_dependency_error_gives_the_same_command(self) -> None:
        # core/exceptions.py is frozen and keeps its own literal, so this pins it
        # to the shared name instead.
        error = MissingDependencyError("huggingface_hub", extra="hf")
        assert install_command("hf") in str(error)

    def test_doctor_gives_the_same_command(self) -> None:
        status = ExtraStatus(
            name="hf",
            installed=False,
            purpose="Hub access",
            modules=("huggingface_hub",),
            missing_modules=("huggingface_hub",),
        )
        assert status.install_hint == install_command("hf")
