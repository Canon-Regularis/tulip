"""The community files: security policy, code of conduct, issue forms and PR template.

GitHub reads these from fixed paths and shows them to reporters and contributors,
so these tests keep them valid and in step with the code they describe: the
supported version, the CLI commands a bug report asks for, the commands CI runs,
and the maintainer contact.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import tomllib
import yaml
from typer.testing import CliRunner

from tulip import __version__
from tulip.cli.app import app

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_GITHUB = _ROOT / ".github"
_FORMS = _GITHUB / "ISSUE_TEMPLATE"
_SECURITY = _GITHUB / "SECURITY.md"
_CONDUCT = _ROOT / "CODE_OF_CONDUCT.md"
_PR_TEMPLATE = _GITHUB / "pull_request_template.md"
_ADVISORY_URL = "https://github.com/Canon-Regularis/tulip/security/advisories/new"

#: Labels that exist on the repository. GitHub silently drops a form label that
#: does not exist, so a typo here would leave new issues unlabelled.
_REPO_LABELS = {
    "bug",
    "documentation",
    "duplicate",
    "enhancement",
    "good first issue",
    "help wanted",
    "invalid",
    "question",
    "wontfix",
    "dependencies",
    "github_actions",
    "python",
    "release",
    "data",
    "evaluation",
    "ci",
    "test",
    "security",
    "research",
    "chore",
}
_ELEMENT_TYPES = {"markdown", "input", "textarea", "dropdown", "checkboxes", "upload"}
_FORM_NAMES = ("bug.yml", "feature.yml", "dataset.yml")


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _form(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((_FORMS / name).read_text(encoding="utf-8"))
    return data


def _fields(name: str) -> dict[str, dict[str, Any]]:
    """A form's input elements, by id."""
    return {item["id"]: item for item in _form(name)["body"] if "id" in item}


# --- issue forms ----------------------------------------------------------------


def test_every_form_in_the_folder_is_checked() -> None:
    found = {path.name for path in _FORMS.iterdir()} - {"config.yml"}
    assert found == set(_FORM_NAMES)


@pytest.mark.parametrize("name", _FORM_NAMES)
def test_each_issue_form_is_well_formed(name: str) -> None:
    form = _form(name)
    assert {"name", "description", "body"} <= set(form)
    assert set(form["labels"]) <= _REPO_LABELS, form["labels"]
    ids = [item["id"] for item in form["body"] if "id" in item]
    assert len(ids) == len(set(ids)), f"{name}: duplicate ids"
    for item in form["body"]:
        assert item["type"] in _ELEMENT_TYPES, item
        if item["type"] != "markdown":
            assert "id" in item and item["attributes"]["label"], item
        if item["type"] in {"dropdown", "checkboxes"}:
            assert item["attributes"]["options"], item


def test_the_bug_form_asks_for_the_version_and_doctor_output() -> None:
    fields = _fields("bug.yml")
    for field_id, command in (("version", "tulip --version"), ("doctor", "tulip doctor")):
        field = fields[field_id]
        assert field["validations"]["required"] is True
        assert command in field["attributes"]["label"]
        assert field["attributes"]["render"] == "text"
    assert fields["problem"]["validations"]["required"] is True
    assert fields["reproduce"]["validations"]["required"] is True


def test_the_commands_the_bug_form_asks_for_exist() -> None:
    # Run them rather than reading `--help`. In CI, Rich colours its output (it
    # even splits "0.1.0" into highlighted parts), so compare it with the colour
    # codes stripped.
    runner = CliRunner()
    version = runner.invoke(app, ["--version"])
    assert version.exit_code == 0, version.output
    assert __version__ in re.sub(r"\x1b\[[0-9;]*m", "", version.output)
    doctor = runner.invoke(app, ["doctor", "--help"])
    assert doctor.exit_code == 0, doctor.output


def test_the_feature_form_follows_the_issue_layout() -> None:
    fields = _fields("feature.yml")
    assert [fields[key]["attributes"]["label"] for key in ("problem", "work", "done-when")] == [
        "Problem",
        "Work",
        "Done when",
    ]
    assert fields["problem"]["validations"]["required"] is True


def test_the_dataset_form_requires_the_licence() -> None:
    assert _fields("dataset.yml")["licence"]["validations"]["required"] is True


def test_blank_issues_are_off_and_vulnerabilities_go_to_private_reporting() -> None:
    config = yaml.safe_load((_FORMS / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is False
    assert _ADVISORY_URL in [link["url"] for link in config["contact_links"]]


# --- security policy ------------------------------------------------------------


def test_the_security_policy_supports_the_current_minor_release() -> None:
    major, minor = _pyproject()["project"]["version"].split(".")[:2]
    text = _SECURITY.read_text(encoding="utf-8")
    supported = re.findall(r"^\| (\S+)\s+\| yes\s+\|$", text, flags=re.MULTILINE)
    assert supported == [f"{major}.{minor}.x"]


def test_the_security_policy_names_the_private_route_and_response_times() -> None:
    text = " ".join(_SECURITY.read_text(encoding="utf-8").split())
    assert _ADVISORY_URL in text
    for promise in ("Within 7 days", "Within 14 days", "Within 90 days"):
        assert promise in text


def test_the_security_policy_links_a_guards_section_that_exists() -> None:
    assert "/guide/serving/#guards" in _SECURITY.read_text(encoding="utf-8")
    serving = (_ROOT / "docs" / "guide" / "serving.md").read_text(encoding="utf-8")
    assert re.search(r"^## Guards$", serving, flags=re.MULTILINE)


# --- code of conduct ------------------------------------------------------------


def test_the_code_of_conduct_is_filled_in_with_the_maintainer_contact() -> None:
    text = _CONDUCT.read_text(encoding="utf-8")
    assert "[INSERT" not in text
    assert "Contributor Covenant][homepage], version 2.1" in text
    email = _pyproject()["project"]["authors"][0]["email"]
    assert f"enforcement at <{email}>." in text


# --- pull request template ------------------------------------------------------


def test_every_check_the_pr_template_lists_is_one_ci_runs() -> None:
    template = _PR_TEMPLATE.read_text(encoding="utf-8")
    # Each checklist item with its indented continuation lines, so a command on
    # a wrapped line is checked too.
    items: list[str] = []
    for line in template.splitlines():
        if line.startswith("- [ ]"):
            items.append(line)
        elif items and line.startswith("  ") and line.strip():
            items[-1] += " " + line.strip()
    checklist = "\n".join(items)
    commands = re.findall(r"`([^`]+)`", checklist)
    assert commands, "the checklist names no commands"
    ci = (_GITHUB / "workflows" / "ci.yml").read_text(encoding="utf-8")
    run_lines = [line.split("run:", 1)[1].strip() for line in ci.splitlines() if "run:" in line]
    files = {"CHANGELOG.md", "[Unreleased]"}
    for command in commands:
        if command in files:
            continue
        # The same command, or CI's with extra options (pytest adds --cov). A
        # changed path list must fail, so the template follows CI's paths.
        assert any(line == command or line.startswith(f"{command} --") for line in run_lines), (
            f"CI does not run `{command}`"
        )


def test_the_pr_template_mentions_the_just_recipe_that_exists() -> None:
    assert "`just check`" in _PR_TEMPLATE.read_text(encoding="utf-8")
    justfile = (_ROOT / "justfile").read_text(encoding="utf-8")
    assert re.search(r"^check:", justfile, flags=re.MULTILINE)
