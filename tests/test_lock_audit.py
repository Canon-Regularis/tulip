"""The lock audit: .github/scripts/audit_lock.py, its allowlist, and its workflow.

The script sorts a ``uv audit`` report against the reviewed allowlist, so these
tests feed it reports built here, with no network. They also pin the parts that
make the audit cover the whole lock: the uv command audits every fork and every
extra, and the workflow runs on lock changes and on a schedule.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import tomllib
import yaml

if TYPE_CHECKING:
    from types import ModuleType

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github" / "scripts" / "audit_lock.py"
_WORKFLOW = _ROOT / ".github" / "workflows" / "audit.yml"
_ALLOWLIST = _ROOT / ".github" / "vulnerability-allowlist.toml"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("audit_lock", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up by name while the class body runs.
    sys.modules["audit_lock"] = module
    spec.loader.exec_module(module)
    return module


audit = _load_script()


def _vuln(
    package: str = "lightgbm",
    version: str = "4.6.0",
    advisory: str = "GHSA-aaaa-bbbb-cccc",
    aliases: tuple[str, ...] = ("CVE-2026-1",),
    fixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "dependency": {"name": package, "version": version},
        "id": advisory,
        "aliases": list(aliases),
        "summary": "something bad",
        "link": f"https://example.invalid/{advisory}",
        "fix_versions": list(fixes),
    }


def _report(*vulns: dict[str, Any], audited: int = 192) -> dict[str, Any]:
    return {
        "schema": {"version": "preview"},
        "summary": {"audited_packages": audited, "vulnerabilities": len(vulns)},
        "vulnerabilities": list(vulns),
        "adverse_statuses": [],
    }


def _parsed(*vulns: dict[str, Any], audited: int = 192) -> Any:
    return audit.parse_report(json.dumps(_report(*vulns, audited=audited)), "test report")


def _entry(
    advisory: str = "GHSA-aaaa-bbbb-cccc", package: str = "lightgbm", *, until_fixed: bool = True
) -> Any:
    return audit.Accepted(
        id=advisory, package=package, reason="not exposed", until_fixed=until_fixed
    )


# --- classification -------------------------------------------------------------


def test_a_clean_report_with_an_empty_allowlist_passes() -> None:
    outcome = audit.classify(_parsed(), [], locked=192)
    assert outcome.problems == [] and outcome.accepted == []


def test_an_audit_that_missed_part_of_the_lock_fails() -> None:
    [problem] = audit.classify(_parsed(audited=150), [], locked=192).problems
    assert "uv audited 150 packages but uv.lock holds 192" in problem


def test_an_unlisted_advisory_fails_and_says_what_fixes_it() -> None:
    outcome = audit.classify(_parsed(_vuln(fixes=("4.8.0",))), [])
    [problem] = outcome.problems
    assert "lightgbm 4.6.0: GHSA-aaaa-bbbb-cccc is not allowlisted, fixed in 4.8.0" in problem
    assert "Bump lightgbm to a fixed version" in problem
    assert "https://example.invalid/GHSA-aaaa-bbbb-cccc" in problem


def test_an_unlisted_advisory_without_a_fix_says_when_it_may_be_accepted() -> None:
    [problem] = audit.classify(_parsed(_vuln()), []).problems
    assert "no fixed release yet. Allowlist it, with the reason, only if tulip" in problem
    assert "Bump" not in problem


def test_an_accepted_advisory_without_a_fix_passes_with_its_reason() -> None:
    outcome = audit.classify(_parsed(_vuln()), [_entry()])
    assert outcome.problems == []
    assert outcome.accepted == ["lightgbm 4.6.0: GHSA-aaaa-bbbb-cccc: not exposed"]


def test_an_accepted_advisory_fails_once_a_fix_is_released() -> None:
    outcome = audit.classify(_parsed(_vuln(fixes=("4.8.0",))), [_entry()])
    [problem] = outcome.problems
    assert "now has a fixed release (4.8.0)" in problem
    assert "delete its allowlist entry" in problem


def test_an_entry_accepted_for_good_survives_a_fix() -> None:
    outcome = audit.classify(_parsed(_vuln(fixes=("4.8.0",))), [_entry(until_fixed=False)])
    assert outcome.problems == []
    assert len(outcome.accepted) == 1


def test_an_entry_may_name_an_alias() -> None:
    outcome = audit.classify(_parsed(_vuln()), [_entry(advisory="CVE-2026-1")])
    assert outcome.problems == []


def test_one_entry_covers_both_locked_versions_of_a_split_package() -> None:
    report = _parsed(_vuln("numpy", "2.4.6"), _vuln("numpy", "2.5.1"))
    outcome = audit.classify(report, [_entry(package="numpy")])
    assert outcome.problems == []
    assert len(outcome.accepted) == 2


def test_an_entry_that_matches_nothing_is_stale() -> None:
    outcome = audit.classify(_parsed(), [_entry()])
    [problem] = outcome.problems
    assert "GHSA-aaaa-bbbb-cccc (lightgbm) matches no reported advisory" in problem


def test_an_entry_for_the_wrong_package_fails() -> None:
    outcome = audit.classify(_parsed(_vuln(package="pillow")), [_entry(package="lightgbm")])
    [problem] = outcome.problems
    assert "for package 'lightgbm'" in problem and "reports it for 'pillow'" in problem


def test_package_names_compare_as_pypi_does() -> None:
    outcome = audit.classify(
        _parsed(_vuln(package="Scikit__Learn")), [_entry(package="scikit-learn")]
    )
    assert outcome.problems == []
    assert audit.normalise("Zope..Interface_-x") == "zope-interface-x"


def test_adverse_statuses_are_reported_as_warnings() -> None:
    raw = _report()
    raw["adverse_statuses"] = [{"name": "somepkg", "status": "yanked"}]
    outcome = audit.classify(audit.parse_report(json.dumps(raw), "test"), [])
    assert outcome.problems == []
    assert outcome.warnings == ['adverse status: {"name": "somepkg", "status": "yanked"}']


# --- reading uv's report --------------------------------------------------------


def test_null_or_absent_aliases_and_fixes_read_as_empty() -> None:
    raw = _vuln()
    raw["aliases"] = None
    del raw["fix_versions"]
    [vulnerability] = _parsed(raw).vulnerabilities
    assert vulnerability.aliases == () and vulnerability.fix_versions == ()


def _broken(change: str) -> str:
    """A report with one thing wrong, as JSON."""
    raw: Any = _report(_vuln())
    if change == "empty":
        raw = {}
    elif change == "array":
        raw = []
    elif change == "schema":
        raw["schema"] = {"version": "1"}
    elif change == "no summary":
        del raw["summary"]
    elif change == "bool count":
        raw["summary"]["audited_packages"] = True
    elif change == "renamed list":
        raw["findings"] = raw.pop("vulnerabilities")
    elif change == "count mismatch":
        raw["summary"]["vulnerabilities"] = 0
    elif change == "entry not an object":
        raw["vulnerabilities"] = ["GHSA-x"]
    elif change == "null dependency":
        raw["vulnerabilities"][0]["dependency"] = None
    elif change == "no id":
        del raw["vulnerabilities"][0]["id"]
    elif change == "aliases not strings":
        raw["vulnerabilities"][0]["aliases"] = [1]
    elif change == "adverse not a list":
        raw["adverse_statuses"] = {}
    return json.dumps(raw)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("empty", "report schema None"),
        ("array", "not a JSON object"),
        ("schema", "report schema '1'"),
        ("no summary", "no `summary` object"),
        ("bool count", "integer audited_packages"),
        ("renamed list", "no `vulnerabilities` list"),
        ("count mismatch", "counts 0 vulnerabilities but lists 1"),
        ("entry not an object", "vulnerability #1 is not an object"),
        ("null dependency", "no `dependency` object"),
        ("no id", "needs a dependency name, a version and an id"),
        ("aliases not strings", "aliases must be a list of strings"),
        ("adverse not a list", "`adverse_statuses` must be a list"),
    ],
)
def test_a_report_in_an_unexpected_shape_is_refused(change: str, message: str) -> None:
    # The format is experimental: a missing or renamed key must never read as clean.
    with pytest.raises(audit.AuditError, match=message):
        audit.parse_report(_broken(change), "test")


# --- the allowlist --------------------------------------------------------------


def _write_allowlist(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "allowlist.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_allowlist_reads_entries_and_defaults_to_until_fixed(tmp_path: Path) -> None:
    path = _write_allowlist(
        tmp_path,
        '[[advisory]]\nid = "GHSA-x"\npackage = "Pillow"\nreason = """\nwhy\n  not"""\n',
    )
    assert audit.load_allowlist(path) == [
        audit.Accepted(id="GHSA-x", package="pillow", reason="why not", until_fixed=True)
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[[advisory]]\nid = "GHSA-x"\npackage = "p"\n', "`reason` must be a non-empty string"),
        ('[[advisory]]\nid = "GHSA-x"\npackage = "p"\nreason = "  "\n', "`reason` must be"),
        ('[[advisory]]\npackage = "p"\nreason = "r"\n', "`id` must be a non-empty string"),
        (
            '[[advisory]]\nid = "A"\npackage = "p"\nreason = "r"\n'
            '[[advisory]]\nid = "A"\npackage = "q"\nreason = "r"\n',
            "A is listed twice",
        ),
        (
            '[[advisory]]\nid = "A"\npackage = "p"\nreason = "r"\nuntil_fixed = "yes"\n',
            "`until_fixed` must be true or false",
        ),
        ('[[advisory]]\nid = "A"\npackage = "p"\nreason = "r"\nexpires = 1\n', "unknown keys"),
        ('ignore = ["A"]\n', "unknown top-level keys"),
        ("[[advisory\n", "cannot read the allowlist"),
    ],
)
def test_a_malformed_allowlist_is_refused(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(audit.AuditError, match=message):
        audit.load_allowlist(_write_allowlist(tmp_path, text))


def test_the_committed_allowlist_is_valid_and_names_locked_packages() -> None:
    entries = audit.load_allowlist(_ALLOWLIST)
    lock = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {audit.normalise(package["name"]) for package in lock["package"]}
    for entry in entries:
        assert entry.package in locked, entry
        assert len(entry.reason) > 40, f"{entry.id}: say why tulip is not exposed"


# --- counting the lock ----------------------------------------------------------


def _write_lock(tmp_path: Path, registry: int = 192) -> Path:
    """A uv.lock with ``registry`` audited packages, plus the project itself."""
    packages = [
        f'[[package]]\nname = "pkg{n}"\nversion = "1.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
        for n in range(registry)
    ]
    packages.append('[[package]]\nname = "tulip-dialect"\nsource = { editable = "." }\n')
    packages.append('[[package]]\nname = "workspace"\nsource = { virtual = "." }\n')
    path = tmp_path / "uv.lock"
    path.write_text("version = 1\n\n" + "\n".join(packages), encoding="utf-8")
    return path


def test_the_lock_count_leaves_out_the_project_itself(tmp_path: Path) -> None:
    assert audit.locked_package_count(_write_lock(tmp_path, registry=3)) == 3


def test_an_unreadable_lock_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(audit.AuditError, match="cannot read"):
        audit.locked_package_count(tmp_path / "missing.lock")


# --- main, end to end -----------------------------------------------------------


def _main(
    tmp_path: Path,
    report: dict[str, Any] | str | None,
    allowlist: str = "",
    locked: int = 192,
) -> int:
    args = [
        "--allowlist",
        str(_write_allowlist(tmp_path, allowlist)),
        "--lock",
        str(_write_lock(tmp_path, locked)),
    ]
    if report is not None:
        report_path = tmp_path / "report.json"
        text = report if isinstance(report, str) else json.dumps(report)
        report_path.write_text(text, encoding="utf-8")
        args += ["--report", str(report_path)]
    result: int = audit.main(args)
    return result


def test_main_exits_0_when_everything_is_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    allowlist = '[[advisory]]\nid = "GHSA-aaaa-bbbb-cccc"\npackage = "lightgbm"\nreason = "r"\n'
    assert _main(tmp_path, _report(_vuln()), allowlist) == 0
    out = capsys.readouterr().out
    assert "uv audit checked 192 of 192 locked packages." in out
    assert "accepted: lightgbm 4.6.0: GHSA-aaaa-bbbb-cccc: r" in out


def test_main_exits_1_on_a_problem_without_annotations_locally(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert _main(tmp_path, _report(_vuln())) == 1
    out = capsys.readouterr().out
    assert "error: lightgbm 4.6.0: GHSA-aaaa-bbbb-cccc is not allowlisted" in out
    assert "::error::" not in out


def test_main_exits_1_when_the_audit_missed_part_of_the_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _main(tmp_path, _report(), locked=193) == 1
    assert "uv audited 192 packages but uv.lock holds 193" in capsys.readouterr().out


def test_main_annotates_in_github_actions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert _main(tmp_path, _report(_vuln())) == 1
    assert "::error::lightgbm 4.6.0" in capsys.readouterr().out


def test_annotations_escape_what_would_end_or_forge_a_command() -> None:
    message = "50% done\r\n::error::forged"
    assert audit.annotated("error", message, True) == "::error::50%25 done%0D%0A::error::forged"
    assert audit.annotated("warning", message, False) == f"warning: {message}"


@pytest.mark.parametrize("bad", ["not json", "[]", "{}", '{"vulnerabilities": {}}'])
def test_main_exits_2_on_a_report_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad: str
) -> None:
    assert _main(tmp_path, bad) == 2
    assert "report.json" in capsys.readouterr().out


@pytest.mark.parametrize("which", ["report", "allowlist", "lock"])
def test_main_exits_2_on_a_file_that_is_not_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], which: str
) -> None:
    # `uv audit ... > report.json` in Windows PowerShell 5.1 writes UTF-16.
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report()), encoding="utf-8")
    paths = {
        "report": report,
        "allowlist": _write_allowlist(tmp_path, ""),
        "lock": _write_lock(tmp_path),
    }
    target = paths[which]
    target.write_bytes(target.read_text(encoding="utf-8").encode("utf-16"))
    args = ["--report", str(report), "--allowlist", str(paths["allowlist"])]
    assert audit.main([*args, "--lock", str(paths["lock"])]) == 2
    assert f"cannot read {target}: it is not UTF-8 text" in capsys.readouterr().out


def test_main_prints_non_ascii_advisory_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    raw = _vuln()
    raw["summary"] = "Zażółć gęślą jaźń"
    assert _main(tmp_path, _report(raw)) == 1
    assert "Zażółć gęślą jaźń" in capsys.readouterr().out


def test_main_exits_2_on_a_malformed_allowlist(tmp_path: Path) -> None:
    assert _main(tmp_path, _report(), allowlist="[[advisory]]\nid = 1\n") == 2


def test_main_warns_when_uv_is_not_the_version_ci_pins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(audit, "uv_command", lambda: ["uv"])
    monkeypatch.setattr(audit, "uv_version", lambda command: "0.11.28")
    monkeypatch.setattr(audit, "run_audit", lambda command: _parsed())
    assert _main(tmp_path, None) == 0
    out = capsys.readouterr().out
    assert f"warning: running uv 0.11.28, but CI pins {audit.EXPECTED_UV}" in out


# --- running uv -----------------------------------------------------------------


def test_the_audit_covers_every_fork_and_every_extra() -> None:
    args = list(audit.AUDIT_ARGS)
    assert args[0] == "audit" and "--frozen" in args
    assert args[args.index("--output-format") + 1] == "json"
    narrowing = (
        "--python-version",
        "--python-platform",
        "--no-extra",
        "--no-dev",
        "--no-group",
        "--only-group",
        "--only-dev",
        "--no-default-groups",
    )
    assert not any(flag in args for flag in narrowing)


def _fake_run(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str, stderr: str = ""
) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs["check"] is False
        # uv writes UTF-8; the console code page must not decide how it is read.
        assert kwargs["encoding"] == "utf-8" and kwargs["text"] is True
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    monkeypatch.setattr(audit.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("returncode", [0, 1])
def test_run_audit_accepts_uvs_clean_and_found_exit_codes(
    monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    calls = _fake_run(monkeypatch, returncode, json.dumps(_report(_vuln())))
    assert audit.run_audit(["uv"]) == _parsed(_vuln())
    assert calls == [["uv", *audit.AUDIT_ARGS]]


def test_run_audit_reads_non_ascii_advisory_text(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _vuln()
    raw["summary"] = "Zażółć gęślą jaźń"
    _fake_run(monkeypatch, 1, json.dumps(_report(raw), ensure_ascii=False))
    [vulnerability] = audit.run_audit(["uv"]).vulnerabilities
    assert vulnerability.summary == "Zażółć gęślą jaźń"


def test_run_audit_fails_when_uv_itself_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_run(monkeypatch, 2, "", "error: no uv.lock")
    with pytest.raises(audit.AuditError, match=r"uv audit failed \(exit 2\): error: no uv.lock"):
        audit.run_audit(["uv"])


def test_run_audit_shows_uvs_stderr_when_its_output_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_run(monkeypatch, 1, "warning: something\n{", "error: network down")
    with pytest.raises(audit.AuditError, match=r"not valid JSON.*uv said: error: network down"):
        audit.run_audit(["uv"])


def test_uv_version_reads_uvs_own_report(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_run(monkeypatch, 0, "uv 0.12.0 (abc123 2026-12-01)\n")
    assert audit.uv_version(["uv"]) == "0.12.0"
    assert calls == [["uv", "--version"]]
    _fake_run(monkeypatch, 2, "")
    assert audit.uv_version(["uv"]) is None


def test_uv_comes_from_this_interpreter_when_installed_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(audit.importlib.util, "find_spec", lambda name: object())
    assert audit.uv_command() == [sys.executable, "-m", "uv"]


def test_uv_falls_back_to_the_path_and_then_explains(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(audit.shutil, "which", lambda name: "/usr/bin/uv")
    assert audit.uv_command() == ["/usr/bin/uv"]
    monkeypatch.setattr(audit.shutil, "which", lambda name: None)
    with pytest.raises(audit.AuditError, match="pip install"):
        audit.uv_command()


# --- the workflow and the justfile ----------------------------------------------


def _workflow() -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    return data


def _triggers() -> dict[str, Any]:
    workflow = _workflow()
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers: dict[str, Any] = workflow.get("on", workflow.get(True))
    return triggers


def test_the_workflow_runs_on_lock_changes_weekly_and_by_hand() -> None:
    triggers = _triggers()
    assert triggers["schedule"] and "workflow_dispatch" in triggers
    watched = {
        "uv.lock",
        "pyproject.toml",
        ".github/vulnerability-allowlist.toml",
        ".github/scripts/audit_lock.py",
        ".github/workflows/audit.yml",
    }
    assert set(triggers["pull_request"]["paths"]) == watched
    assert set(triggers["push"]["paths"]) == watched
    assert triggers["push"]["branches"] == ["main"]


def _pin(text: str) -> str:
    return text.split('"uv==', 1)[1].split('"', 1)[0]


def test_ci_the_justfile_and_the_script_agree_on_the_uv_release() -> None:
    # `uv audit` and its JSON are experimental, so every place that runs it uses
    # the release the checker was written against.
    release = (_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    justfile = (_ROOT / "justfile").read_text(encoding="utf-8")
    assert _pin(release) == _pin(_WORKFLOW.read_text(encoding="utf-8")) == audit.EXPECTED_UV
    assert _pin(justfile.split("\naudit:\n", 1)[1]) == audit.EXPECTED_UV
    assert _pin(justfile.split("\ninstall:\n", 1)[1]) == audit.EXPECTED_UV


def test_the_workflow_installs_uv_and_then_runs_the_checker() -> None:
    steps = _workflow()["jobs"]["audit"]["steps"]
    runs = [str(step.get("run", "")) for step in steps]
    install = runs.index(f'pip install "uv=={audit.EXPECTED_UV}"')
    check = runs.index("python .github/scripts/audit_lock.py")
    assert install < check


def test_the_justfile_audits_and_lints_the_script() -> None:
    justfile = (_ROOT / "justfile").read_text(encoding="utf-8")
    recipe = justfile.split("\naudit:\n", 1)[1].split("\n\n", 1)[0]
    assert recipe.splitlines() == [
        f'    {{{{ py }}}} -m pip install --quiet "uv=={audit.EXPECTED_UV}"',
        "    {{ py }} .github/scripts/audit_lock.py",
    ]
    for lint in (
        "ruff format src tests",
        "ruff format --check src tests",
        "ruff check src tests",
    ):
        assert f"{lint} .github/scripts\n" in justfile, lint
    ci = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "ruff check src tests .github/scripts\n" in ci
    assert "ruff format --check src tests .github/scripts\n" in ci
