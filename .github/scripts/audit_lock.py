"""Audit every package in uv.lock for known advisories, against a reviewed allowlist.

``uv audit`` reads uv.lock directly, so it checks every locked version, both
Python ranges of a package the lock splits included. This script runs it, then
compares what it reports with ``.github/vulnerability-allowlist.toml``. It fails
when:

- an advisory is reported that the allowlist does not accept;
- an accepted advisory now has a fixed release, and the entry says to accept it
  only until then (time to bump the package and delete the entry);
- an allowlist entry matches nothing uv reports (a stale entry, to delete);
- an entry names a different package than the advisory it matches;
- uv audited fewer packages than uv.lock holds.

Exit codes: 0 clean, 1 problems found, 2 the audit itself could not run, or its
report or the allowlist is malformed. ``--report FILE`` reads a saved JSON report
instead of running uv, for offline checks and tests.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALLOWLIST = ROOT / ".github" / "vulnerability-allowlist.toml"
DEFAULT_LOCK = ROOT / "uv.lock"

#: The uv release CI pins (audit.yml, release.yml, the justfile). `uv audit` and
#: its JSON output are experimental, so another release may report differently.
EXPECTED_UV = "0.12.0"
#: The report schema that EXPECTED_UV writes. A different one fails loudly
#: rather than being read as a clean report.
EXPECTED_SCHEMA = "preview"

#: No --python-version and no extra or group filter: every fork of the lock and
#: every optional dependency is audited.
AUDIT_ARGS = (
    "audit",
    "--frozen",
    "--preview-features",
    "audit-command,json-output",
    "--output-format",
    "json",
)


class AuditError(Exception):
    """The audit could not run, or its input is malformed (exit code 2)."""


@dataclass(frozen=True)
class Accepted:
    """One allowlist entry."""

    id: str
    package: str
    reason: str
    until_fixed: bool = True


@dataclass(frozen=True)
class Vulnerability:
    """One advisory against one locked package version, as uv reports it."""

    package: str
    version: str
    id: str
    aliases: tuple[str, ...]
    fix_versions: tuple[str, ...]
    summary: str
    link: str


@dataclass(frozen=True)
class Report:
    """A validated ``uv audit`` JSON report."""

    audited: int
    vulnerabilities: tuple[Vulnerability, ...]
    adverse_statuses: tuple[Any, ...] = ()


@dataclass
class Outcome:
    """What the audit found, sorted into what fails and what is accepted."""

    problems: list[str] = field(default_factory=list)
    accepted: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_allowlist(path: Path) -> list[Accepted]:
    """Read and validate the allowlist. Raises :class:`AuditError` if malformed."""
    try:
        data = tomllib.loads(_read(path))
    except tomllib.TOMLDecodeError as exc:
        raise AuditError(f"cannot read the allowlist {path}: {exc}") from exc
    unknown = set(data) - {"advisory"}
    if unknown:
        raise AuditError(f"{path}: unknown top-level keys {sorted(unknown)}")
    entries = data.get("advisory", [])
    if not isinstance(entries, list):
        raise AuditError(f"{path}: `advisory` must be a list of [[advisory]] tables")
    accepted: list[Accepted] = []
    seen: set[str] = set()
    for number, entry in enumerate(entries, start=1):
        where = f"{path} advisory #{number}"
        if not isinstance(entry, dict):
            raise AuditError(f"{where}: must be a table")
        extra = set(entry) - {"id", "package", "reason", "until_fixed"}
        if extra:
            raise AuditError(f"{where}: unknown keys {sorted(extra)}")
        for key in ("id", "package", "reason"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise AuditError(f"{where}: `{key}` must be a non-empty string")
        until_fixed = entry.get("until_fixed", True)
        if not isinstance(until_fixed, bool):
            raise AuditError(f"{where}: `until_fixed` must be true or false")
        advisory_id = entry["id"].strip()
        if advisory_id in seen:
            raise AuditError(f"{where}: {advisory_id} is listed twice")
        seen.add(advisory_id)
        accepted.append(
            Accepted(
                id=advisory_id,
                package=normalise(entry["package"]),
                reason=" ".join(entry["reason"].split()),
                until_fixed=until_fixed,
            )
        )
    return accepted


def parse_report(text: str, source: str) -> Report:
    """Validate a ``uv audit`` JSON report. Anything unexpected is an AuditError.

    The report format is experimental, so a missing or renamed key must never be
    read as "no vulnerabilities".
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AuditError(f"{source} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise AuditError(f"{source} is not a uv audit report (not a JSON object)")
    schema = data.get("schema")
    version = schema.get("version") if isinstance(schema, dict) else None
    if version != EXPECTED_SCHEMA:
        raise AuditError(
            f"{source} uses report schema {version!r}, not {EXPECTED_SCHEMA!r}. "
            f"Run uv {EXPECTED_UV}, or update this script for the new schema."
        )
    summary = data.get("summary")
    if not isinstance(summary, dict):
        raise AuditError(f"{source} has no `summary` object")
    audited = summary.get("audited_packages")
    count = summary.get("vulnerabilities")
    if not _is_int(audited) or not _is_int(count):
        raise AuditError(f"{source}: summary needs integer audited_packages and vulnerabilities")
    raw = data.get("vulnerabilities")
    if not isinstance(raw, list):
        raise AuditError(f"{source} has no `vulnerabilities` list")
    if count != len(raw):
        raise AuditError(f"{source}: summary counts {count} vulnerabilities but lists {len(raw)}")
    adverse = data.get("adverse_statuses", [])
    if not isinstance(adverse, list):
        raise AuditError(f"{source}: `adverse_statuses` must be a list")
    vulnerabilities = tuple(
        _vulnerability(item, f"{source} vulnerability #{number}")
        for number, item in enumerate(raw, start=1)
    )
    return Report(audited=audited, vulnerabilities=vulnerabilities, adverse_statuses=tuple(adverse))


def classify(report: Report, allowlist: list[Accepted], locked: int | None = None) -> Outcome:
    """Sort a report into problems and accepted advisories.

    ``locked`` is how many packages uv.lock holds; when given, an audit that
    covered a different number is a problem.
    """
    outcome = Outcome()
    if locked is not None and report.audited != locked:
        outcome.problems.append(
            f"uv audited {report.audited} packages but uv.lock holds {locked}, so the audit "
            "did not cover exactly the lock."
        )
    matched: set[str] = set()
    for vulnerability in report.vulnerabilities:
        names = {vulnerability.id, *vulnerability.aliases}
        label = f"{vulnerability.package} {vulnerability.version}: {vulnerability.id}"
        detail = f"{vulnerability.summary} ({vulnerability.link})"
        fixes = ", ".join(vulnerability.fix_versions)
        entry = next((item for item in allowlist if item.id in names), None)
        if entry is None:
            if fixes:
                step = f"fixed in {fixes}. Bump {vulnerability.package} to a fixed version"
            else:
                step = (
                    "no fixed release yet. Allowlist it, with the reason, only if tulip is "
                    "not exposed"
                )
            outcome.problems.append(
                f"{label} is not allowlisted, {step} (see docs/development.md). {detail}."
            )
            continue
        matched.add(entry.id)
        if entry.package != vulnerability.package:
            outcome.problems.append(
                f"{label} is allowlisted as {entry.id} for package {entry.package!r}, "
                f"but uv reports it for {vulnerability.package!r}. Fix the entry."
            )
        elif entry.until_fixed and fixes:
            outcome.problems.append(
                f"{label} now has a fixed release ({fixes}). Bump {vulnerability.package} "
                f"and delete its allowlist entry. {detail}."
            )
        else:
            outcome.accepted.append(f"{label}: {entry.reason}")
    for entry in allowlist:
        if entry.id not in matched:
            outcome.problems.append(
                f"allowlist entry {entry.id} ({entry.package}) matches no reported "
                "advisory. Delete it."
            )
    for status in report.adverse_statuses:
        outcome.warnings.append(f"adverse status: {json.dumps(status, sort_keys=True)}")
    return outcome


def locked_package_count(lock_path: Path) -> int:
    """How many packages uv.lock holds, leaving out the project itself."""
    try:
        lock = tomllib.loads(_read(lock_path))
    except tomllib.TOMLDecodeError as exc:
        raise AuditError(f"cannot read {lock_path}: {exc}") from exc
    own = {"editable", "virtual"}
    return sum(1 for package in lock.get("package", []) if not own & set(package.get("source", {})))


def uv_command() -> list[str]:
    """How to run uv: the module next to this interpreter, else uv on PATH."""
    if importlib.util.find_spec("uv") is not None:
        return [sys.executable, "-m", "uv"]
    found = shutil.which("uv")
    if found:
        return [found]
    raise AuditError(f'uv is not installed; install it with `pip install "uv=={EXPECTED_UV}"`')


def uv_version(command: list[str]) -> str | None:
    """The version of the uv that ``command`` runs, or None if it cannot tell."""
    # uv is a trusted tool, and the argument is a constant.
    completed = subprocess.run(  # noqa: S603
        [*command, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    match = re.match(r"uv (\S+)", (completed.stdout or "").strip())
    return match.group(1) if match else None


def run_audit(command: list[str], cwd: Path = ROOT) -> Report:
    """Run ``uv audit`` over uv.lock and return its validated report."""
    # uv is a trusted tool, and every argument is a constant. Its JSON is UTF-8
    # whatever the console's code page.
    completed = subprocess.run(  # noqa: S603
        [*command, *AUDIT_ARGS],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    stderr = (completed.stderr or "").strip()
    # uv audit exits 1 when it finds vulnerabilities; anything else is a failure.
    if completed.returncode not in (0, 1):
        raise AuditError(f"uv audit failed (exit {completed.returncode}): {stderr}")
    try:
        return parse_report(completed.stdout or "", "uv audit output")
    except AuditError as exc:
        raise AuditError(f"{exc} uv said: {stderr or '(nothing on stderr)'}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument(
        "--report", type=Path, help="read a saved `uv audit` JSON report instead of running uv"
    )
    args = parser.parse_args(argv)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        # Advisory text is UTF-8; a Windows console code page must not break printing.
        reconfigure(encoding="utf-8", errors="replace")
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"
    warnings: list[str] = []
    try:
        allowlist = load_allowlist(args.allowlist)
        locked = locked_package_count(args.lock)
        if args.report is not None:
            report = parse_report(_read(args.report), str(args.report))
        else:
            command = uv_command()
            found = uv_version(command)
            if found != EXPECTED_UV:
                warnings.append(
                    f"running uv {found or 'of an unknown version'}, but CI pins {EXPECTED_UV}; "
                    f'results may differ (pip install "uv=={EXPECTED_UV}")'
                )
            report = run_audit(command)
    except AuditError as exc:
        print(annotated("error", str(exc), annotate))
        return 2
    outcome = classify(report, allowlist, locked)
    print(f"uv audit checked {report.audited} of {locked} locked packages.")
    for line in outcome.accepted:
        print(f"accepted: {line}")
    for line in [*warnings, *outcome.warnings]:
        print(annotated("warning", line, annotate))
    for line in outcome.problems:
        print(annotated("error", line, annotate))
    if outcome.problems:
        print(f"{len(outcome.problems)} problem(s) found.")
        return 1
    print("No unaccepted advisories.")
    return 0


def normalise(name: str) -> str:
    """A package name as PyPI compares it (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def annotated(level: str, message: str, annotate: bool) -> str:
    """``message`` as a GitHub workflow annotation, or as a plain log line."""
    if not annotate:
        return f"{level}: {message}"
    # A workflow command ends at a newline, so escape it (and % first). A
    # multi-line message then stays one annotation, and no later line of it can
    # be read as a command of its own.
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return f"::{level}::{escaped}"


def _read(path: Path) -> str:
    """A UTF-8 text file. A missing or differently encoded file is an AuditError.

    `uv audit ... > report.json` in Windows PowerShell 5.1 writes UTF-16, for
    example, which must exit 2 with a message rather than with a traceback.
    """
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AuditError(f"cannot read {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise AuditError(f"cannot read {path}: it is not UTF-8 text ({exc.reason})") from exc


def _vulnerability(item: Any, where: str) -> Vulnerability:
    if not isinstance(item, dict):
        raise AuditError(f"{where} is not an object")
    dependency = item.get("dependency")
    if not isinstance(dependency, dict):
        raise AuditError(f"{where} has no `dependency` object")
    name, version, advisory = dependency.get("name"), dependency.get("version"), item.get("id")
    if not all(isinstance(value, str) and value for value in (name, version, advisory)):
        raise AuditError(f"{where} needs a dependency name, a version and an id")
    return Vulnerability(
        package=normalise(str(name)),
        version=str(version),
        id=str(advisory),
        aliases=_strings(item.get("aliases"), f"{where} aliases"),
        fix_versions=_strings(item.get("fix_versions"), f"{where} fix_versions"),
        summary=str(item.get("summary") or "no summary"),
        link=str(item.get("link") or "no link"),
    )


def _strings(value: Any, where: str) -> tuple[str, ...]:
    """An optional list of strings; null or absent reads as empty."""
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AuditError(f"{where} must be a list of strings")
    return tuple(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


if __name__ == "__main__":
    sys.exit(main())
