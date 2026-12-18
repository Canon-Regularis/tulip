"""Tests for `tulip cite` and the version-parity guard."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tulip.cli._cite import (
    check_changelog_parity,
    check_license_parity,
    check_release_date,
    check_unreleased_empty,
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

# Typer colours its usage errors when it detects CI (GITHUB_ACTIONS is set on a
# runner), styling "--check" as "-" and "-check" separately, so compare text only.
_ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(output: str) -> str:
    """The CLI output without terminal colour codes."""
    return _ANSI_STYLE.sub("", output)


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


# ------------------------------------------------------------ release-time checks


def _changelog(unreleased: str) -> str:
    """A CHANGELOG at 1.0.0 dated 2026-12-04, with the given [Unreleased] body."""
    return (
        "# Changelog\n\n## [Unreleased]\n"
        f"{unreleased}\n"
        "## [1.0.0] - 2026-12-04\n\n### Added\n\n- First.\n\n"
        "[Unreleased]: https://example.org/compare/v1.0.0...HEAD\n"
        "[1.0.0]: https://example.org/releases/tag/v1.0.0\n"
    )


@pytest.mark.parametrize(
    "unreleased",
    [
        "",
        "\n### Added\n\n### Changed\n\n",
        "\n<!-- Add entries here. -->\n",
        "\n### Fixed\n\n<!--\n- A draft that is\n  commented out.\n-->\n",
        "\n<!--\n## [x.y.z] - YYYY-MM-DD\n### Added\n- Template.\n-->\n",
        "\n[Unreleased]: https://example.org/compare/v1.0.0...HEAD\n",
    ],
    ids=[
        "empty",
        "bare-subheadings",
        "comment",
        "multiline-comment",
        "commented-template-heading",
        "link-definition",
    ],
)
def test_an_empty_unreleased_section_passes(tmp_path: Path, unreleased: str) -> None:
    _write_release(tmp_path, changelog=_changelog(unreleased))
    assert check_unreleased_empty(tmp_path) == []


def test_unreleased_entries_are_named_by_subsection(tmp_path: Path) -> None:
    body = "\n### Added\n\n- A feature.\n\n### Changed\n\n### Fixed\n\n- A fix.\n  More.\n\n"
    _write_release(tmp_path, changelog=_changelog(body))
    assert check_unreleased_empty(tmp_path) == [
        "CHANGELOG.md has unreleased entries (Added, Fixed); "
        "move them into the 1.0.0 section before releasing"
    ]


def test_an_entry_before_any_subheading_is_named_by_its_section(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=_changelog("\n- A loose entry.\n"))
    assert check_unreleased_empty(tmp_path) == [
        "CHANGELOG.md has unreleased entries (Unreleased); "
        "move them into the 1.0.0 section before releasing"
    ]


@pytest.mark.parametrize(
    "heading", ["## [unreleased]", "## Unreleased", "## Upcoming", "## [Unreleased] - TBD"]
)
def test_any_section_above_the_version_is_read(tmp_path: Path, heading: str) -> None:
    changelog = _changelog("\n### Added\n\n- An entry.\n").replace("## [Unreleased]", heading)
    _write_release(tmp_path, changelog=changelog)
    assert check_unreleased_empty(tmp_path) == [
        "CHANGELOG.md has unreleased entries (Added); "
        "move them into the 1.0.0 section before releasing"
    ]


def test_a_link_definition_does_not_hide_the_entries_after_it(tmp_path: Path) -> None:
    body = "\n[Unreleased]: https://example.org/compare/v1.0.0...HEAD\n\n### Added\n\n- New.\n"
    _write_release(tmp_path, changelog=_changelog(body))
    assert len(check_unreleased_empty(tmp_path)) == 1


def test_the_introduction_and_later_releases_are_not_entries(tmp_path: Path) -> None:
    # The intro sits above the first section, and "- First." belongs to 1.0.0.
    changelog = _changelog("\n### Added\n\n").replace(
        "# Changelog\n", "# Changelog\n\nAll notable changes are recorded here.\n"
    )
    _write_release(tmp_path, changelog=changelog)
    assert check_unreleased_empty(tmp_path) == []


def test_a_byte_order_mark_does_not_hide_entries(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=None)
    text = "\ufeff## [Unreleased]\n\n- New.\n\n## [1.0.0] - 2026-12-04\n\n- First.\n"
    (tmp_path / "CHANGELOG.md").write_text(text, encoding="utf-8")
    assert len(check_unreleased_empty(tmp_path)) == 1


@pytest.mark.parametrize(
    "changelog",
    [None, "# Changelog\n\n## [Unreleased]\n\n- New.\n\n## [0.9.0] - 2026-01-01\n"],
    ids=["no-changelog", "no-section-for-this-version"],
)
def test_nothing_to_check_without_this_versions_section(
    tmp_path: Path, changelog: str | None
) -> None:
    # check_changelog_parity reports the missing section; this check stays quiet.
    _write_release(tmp_path, changelog=changelog)
    assert check_unreleased_empty(tmp_path) == []


def test_the_release_date_passes_on_the_citation_day(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=_DATED)
    assert check_release_date("2026-12-04", tmp_path) == []


def test_the_release_date_flags_another_day(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=_DATED)
    assert check_release_date("2026-12-20", tmp_path) == [
        "CITATION.cff date-released is 2026-12-04 but the release is tagged 2026-12-20; "
        "re-date CHANGELOG.md and CITATION.cff"
    ]


def test_a_quoted_citation_date_is_compared_as_text(tmp_path: Path) -> None:
    _write_release(tmp_path, changelog=_DATED, released='"2026-12-04"')
    assert check_release_date("2026-12-04", tmp_path) == []


@pytest.mark.parametrize("value", ["20261204", "2026-12-4", "2026-13-01", "2026-02-30", ""])
def test_a_malformed_release_date_is_refused(tmp_path: Path, value: str) -> None:
    _write_release(tmp_path, changelog=_DATED)
    with pytest.raises(ConfigurationError, match="release date"):
        check_release_date(value, tmp_path)


def test_cite_release_check_passes_on_a_ready_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_release(tmp_path, changelog=_changelog("\n### Added\n\n"))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check", "--release-date", "2026-12-04"])
    assert result.exit_code == 0, result.output


def test_cite_release_check_refuses_unreleased_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_release(tmp_path, changelog=_changelog("\n### Added\n\n- A feature.\n"))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check", "--release-date", "2026-12-04"])
    assert result.exit_code == 1
    assert "CHANGELOG.md has unreleased entries (Added)" in result.output


def test_cite_release_check_refuses_another_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_release(tmp_path, changelog=_changelog(""))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check", "--release-date", "2026-12-20"])
    assert result.exit_code == 1
    assert "the release is tagged 2026-12-20" in result.output


def test_cite_release_check_reports_a_malformed_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_release(tmp_path, changelog=_changelog(""))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check", "--release-date", "tomorrow"])
    assert result.exit_code == 1
    assert "is not a YYYY-MM-DD date" in result.output


def test_release_date_needs_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_release(tmp_path, changelog=_changelog(""))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--release-date", "2026-12-04"])
    assert result.exit_code == 2
    assert "use it together with --check" in _plain(result.output)


def test_plain_check_still_allows_unreleased_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pull requests run plain `cite --check` while [Unreleased] fills up.
    _write_release(tmp_path, changelog=_changelog("\n### Added\n\n- A feature.\n"))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check"])
    assert result.exit_code == 0, result.output


def test_cite_release_check_prints_bracketed_headings_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # rich would read "[beta]" as markup and drop it without the escape.
    _write_release(tmp_path, changelog=_changelog("\n### Added [beta]\n\n- A feature.\n"))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["cite", "--check", "--release-date", "2026-12-04"])
    assert result.exit_code == 1
    assert "(Added [beta])" in result.output
