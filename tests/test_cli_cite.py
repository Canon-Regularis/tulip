"""Tests for `tulip cite` and the version-parity guard."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from tulip.cli._cite import (
    check_changelog_parity,
    check_license_parity,
    check_version_parity,
    find_repo_root,
    project_license,
    project_version,
    render_citation,
)
from tulip.cli.app import app
from tulip.core.exceptions import ConfigurationError

runner = CliRunner()

# tests/ sits directly under the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_committed_metadata_versions_agree() -> None:
    assert check_version_parity(_REPO_ROOT) == []


def test_bibtex_carries_the_expected_fields() -> None:
    bibtex = render_citation("bibtex", _REPO_ROOT)
    assert bibtex.startswith("@software{tulip,")
    assert "Miezaniec, Matthew" in bibtex
    assert f"version = {{{project_version(_REPO_ROOT)}}}" in bibtex
    assert "year = {2026}" in bibtex


def test_apa_carries_the_expected_fields() -> None:
    apa = render_citation("apa", _REPO_ROOT)
    assert apa.startswith("Miezaniec, M. (2026).")
    assert "[Computer software]" in apa
    assert "github.com/Canon-Regularis/tulip" in apa


def test_unknown_style_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="unknown citation style"):
        render_citation("chicago", _REPO_ROOT)


def test_parity_detects_drift(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "tulip"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (tmp_path / "CITATION.cff").write_text(
        "cff-version: 1.2.0\ntitle: tulip\nversion: 9.9.9\n"
        "date-released: 2020-01-01\nauthors:\n  - family-names: X\n    given-names: Y\n",
        encoding="utf-8",
    )
    drift = check_version_parity(tmp_path)
    assert len(drift) == 1
    assert "CITATION.cff" in drift[0]
    assert "9.9.9" in drift[0]


def test_find_repo_root_walks_up(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_repo_root(nested) == tmp_path.resolve()


def test_cite_command_prints_bibtex() -> None:
    result = runner.invoke(app, ["cite"])
    assert result.exit_code == 0, result.output
    assert "@software{tulip" in result.output


def test_cite_check_passes_on_committed_metadata() -> None:
    result = runner.invoke(app, ["cite", "--check"])
    assert result.exit_code == 0, result.output
    assert "agree" in result.output


# -------------------------------------------------------- root/version/parity


def test_find_repo_root_without_pyproject_raises(tmp_path) -> None:
    import pytest

    from tulip.cli._cite import find_repo_root

    with pytest.raises(ConfigurationError, match="pyproject"):
        find_repo_root(tmp_path)  # tmp_path and its parents hold no pyproject


def test_project_version_missing_version_raises(tmp_path) -> None:
    import pytest

    from tulip.cli._cite import project_version

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="version string"):
        project_version(tmp_path)


def test_load_citation_missing_or_non_mapping_raises(tmp_path) -> None:
    import pytest

    from tulip.cli._cite import load_citation

    with pytest.raises(ConfigurationError, match="no CITATION"):
        load_citation(tmp_path)
    (tmp_path / "CITATION.cff").write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not a mapping"):
        load_citation(tmp_path)


def test_check_version_parity_flags_zenodo_drift(tmp_path) -> None:
    from tulip.cli._cite import check_version_parity

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    (tmp_path / "CITATION.cff").write_text(
        'cff-version: 1.2.0\nversion: "1.0.0"\n', encoding="utf-8"
    )
    (tmp_path / ".zenodo.json").write_text('{"version": "9.9.9"}', encoding="utf-8")
    drift = check_version_parity(tmp_path)
    assert any(".zenodo.json" in message for message in drift)
    assert not any("CITATION.cff" in message for message in drift)  # citation agrees


# ------------------------------------------------------------- licence parity


def _write_repo(
    root: Path,
    *,
    project_license: str | None = '"Apache-2.0"',
    citation_license: str | None = "Apache-2.0",
    zenodo_license: str | None = "apache-2.0",
) -> None:
    """Write a minimal repository whose three metadata files state a licence each.

    ``None`` leaves that licence out; a ``None`` Zenodo licence also leaves out
    the whole ``.zenodo.json``.
    """
    pyproject = '[project]\nname = "x"\nversion = "1.0.0"\n'
    if project_license is not None:
        pyproject += f"license = {project_license}\n"
    (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    citation = 'cff-version: 1.2.0\nversion: "1.0.0"\n'
    if citation_license is not None:
        citation += f"license: {citation_license}\n"
    (root / "CITATION.cff").write_text(citation, encoding="utf-8")
    if zenodo_license is not None:
        (root / ".zenodo.json").write_text(
            f'{{"version": "1.0.0", "license": "{zenodo_license}"}}', encoding="utf-8"
        )


def test_committed_metadata_licences_agree() -> None:
    assert check_license_parity(_REPO_ROOT) == []


def test_bibtex_carries_the_apache_licence() -> None:
    assert "license = {Apache-2.0}" in render_citation("bibtex", _REPO_ROOT)


def test_licence_parity_ignores_case(tmp_path: Path) -> None:
    # Zenodo spells its own id in lower case; SPDX ids are case-insensitive.
    _write_repo(tmp_path, citation_license="APACHE-2.0", zenodo_license="apache-2.0")
    assert check_license_parity(tmp_path) == []


def test_licence_parity_flags_the_citation_file(tmp_path: Path) -> None:
    _write_repo(tmp_path, citation_license="MIT")
    drift = check_license_parity(tmp_path)
    assert len(drift) == 1
    assert "CITATION.cff" in drift[0]
    assert "MIT" in drift[0]


def test_licence_parity_flags_the_zenodo_file(tmp_path: Path) -> None:
    _write_repo(tmp_path, zenodo_license="mit")
    drift = check_license_parity(tmp_path)
    assert len(drift) == 1
    assert ".zenodo.json" in drift[0]


def test_licence_parity_flags_a_missing_licence(tmp_path: Path) -> None:
    _write_repo(tmp_path, citation_license=None)
    drift = check_license_parity(tmp_path)
    assert len(drift) == 1
    assert "CITATION.cff" in drift[0]
    assert "None" in drift[0]


def test_licence_parity_without_a_zenodo_file(tmp_path: Path) -> None:
    _write_repo(tmp_path, zenodo_license=None)
    assert check_license_parity(tmp_path) == []


@pytest.mark.parametrize("value", [None, '{ file = "LICENSE" }', '"  "'])
def test_project_license_needs_an_spdx_string(tmp_path: Path, value: str | None) -> None:
    _write_repo(tmp_path, project_license=value)
    with pytest.raises(ConfigurationError, match="SPDX"):
        project_license(tmp_path)


def test_cite_check_reports_licence_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_repo(tmp_path, citation_license="MIT")
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check"])
    assert result.exit_code == 1
    assert "CITATION.cff license 'MIT'" in result.output


# ------------------------------------------------------------ changelog parity


def _write_release(root: Path, *, changelog: str | None, released: str = "2026-12-04") -> None:
    """Write a minimal repository at version 1.0.0 with the given CHANGELOG text."""
    (root / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1.0.0"\nlicense = "Apache-2.0"\n', encoding="utf-8"
    )
    (root / "CITATION.cff").write_text(
        f'cff-version: 1.2.0\nversion: "1.0.0"\nlicense: Apache-2.0\ndate-released: {released}\n',
        encoding="utf-8",
    )
    if changelog is not None:
        (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")


_DATED = "# Changelog\n\n## [Unreleased]\n\n## [1.0.0] - 2026-12-04\n\n- First.\n"


def test_committed_changelog_dates_the_release_like_the_citation() -> None:
    assert check_changelog_parity(_REPO_ROOT) == []


def test_changelog_parity_passes_when_the_dates_agree(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=_DATED)
    assert check_changelog_parity(tmp_path) == []


def test_changelog_parity_flags_a_missing_section(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog="# Changelog\n\n## [0.9.0] - 2026-01-01\n")
    assert check_changelog_parity(tmp_path) == ["CHANGELOG.md has no dated section for 1.0.0"]


def test_changelog_parity_flags_an_undated_section(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog="# Changelog\n\n## [1.0.0]\n\n- First.\n")
    assert check_changelog_parity(tmp_path) == ["CHANGELOG.md has no dated section for 1.0.0"]


def test_changelog_parity_flags_a_date_mismatch(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=_DATED, released="2026-07-16")
    assert check_changelog_parity(tmp_path) == [
        "CHANGELOG.md dates 1.0.0 2026-12-04 but CITATION.cff date-released is 2026-07-16"
    ]


def test_changelog_parity_skips_a_repo_without_a_changelog(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=None)
    assert check_changelog_parity(tmp_path) == []


def test_cite_check_reports_a_release_date_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_release(tmp_path, changelog=_DATED, released="2026-07-16")
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check"])
    assert result.exit_code == 1
    assert "CHANGELOG.md dates 1.0.0 2026-12-04" in result.output
