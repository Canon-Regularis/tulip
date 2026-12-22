"""Pin the release workflow's order: test, build, publish to PyPI, then Release.

PyPI never accepts the same version twice, and a GitHub Release can mint a
Zenodo DOI, so the order of these jobs is a guarantee, not a style choice. These
tests read the committed workflow files, so an edit that runs the jobs in
parallel again, or publishes without testing the tag, fails here first.

The same file also rehearses a release on TestPyPI when run by hand. These
tests keep the two paths apart: a tag publishes only to PyPI, and a rehearsal
publishes only to TestPyPI and never creates a GitHub Release. Both paths sign
build provenance and an SBOM for what they publish, in a job of their own.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import tomllib
import yaml

# tests/ sits directly under the repository root.
_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = _ROOT / ".github" / "workflows"


def _load(name: str) -> dict[str, Any]:
    data: dict[Any, Any] = yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))
    return data


def _triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers: dict[str, Any] = workflow.get("on", workflow.get(True)) or {}
    return triggers


def _needs(job: dict[str, Any]) -> set[str]:
    needs = job.get("needs", [])
    return {needs} if isinstance(needs, str) else set(needs)


@pytest.fixture(scope="module")
def release_jobs() -> dict[str, Any]:
    jobs: dict[str, Any] = _load("release.yml")["jobs"]
    return jobs


def test_ci_can_be_called_by_another_workflow() -> None:
    assert "workflow_call" in _triggers(_load("ci.yml"))


def test_release_runs_the_full_ci_suite_first(release_jobs: dict[str, Any]) -> None:
    # `$/` is GitHub's recommended same-repository form (see test_workflow_hardening.py).
    assert release_jobs["ci"]["uses"] == "$/.github/workflows/ci.yml"
    assert _needs(release_jobs["build"]) == {"ci"}


def test_pypi_publishes_only_a_built_and_tested_distribution(
    release_jobs: dict[str, Any],
) -> None:
    # Attested too: no file reaches an index without its attestations.
    assert _needs(release_jobs["pypi"]) == {"build", "attest"}


def test_github_release_waits_for_the_pypi_upload(release_jobs: dict[str, Any]) -> None:
    assert _needs(release_jobs["github-release"]) == {"build", "attest", "pypi"}


def test_every_release_job_is_gated(release_jobs: dict[str, Any]) -> None:
    # Only the CI call may start on its own; anything else would skip the tests.
    ungated = {name for name, job in release_jobs.items() if not _needs(job)}
    assert ungated == {"ci"}


def test_strict_docs_build_runs_on_a_release() -> None:
    condition = _load("ci.yml")["jobs"]["docs"]["if"]
    assert "github.ref_type == 'tag'" in condition


def test_a_rehearsal_never_shares_a_tag_release_ci_group() -> None:
    # Under workflow_call the event is the caller's, so a rehearsal started on
    # a tag's ref must still land in a different group from the tag's release,
    # or cancel-in-progress would let one stop the other.
    group = _load("ci.yml")["concurrency"]["group"]
    assert "github.event_name" in group
    assert "github.ref" in group


def test_strict_docs_build_runs_on_a_rehearsal() -> None:
    # Called from a Release run by hand, the event is the caller's dispatch.
    condition = _load("ci.yml")["jobs"]["docs"]["if"]
    assert "github.event_name == 'workflow_dispatch'" in condition


# The awk program release.yml uses to cut this version's notes out of
# CHANGELOG.md. The port below must stay in step with it.
_NOTES_AWK = (
    r"""'$0 ~ "^## \\[" ver "\\]" {flag=1; next} /^## \[/ {flag=0} /^\[[^]]*\]: / {flag=0} flag'"""
)


def _release_notes(changelog: str, version: str) -> str:
    """Cut a version's notes out of the CHANGELOG exactly as the awk does."""
    notes: list[str] = []
    taking = False
    for line in changelog.splitlines():
        if re.match(rf"## \[{re.escape(version)}\]", line):
            taking = True
            continue
        if line.startswith("## ["):
            taking = False
        if re.match(r"\[[^]]*\]: ", line):
            taking = False
        if taking:
            notes.append(line)
    return "\n".join(notes)


def test_release_notes_awk_is_the_one_ported_here() -> None:
    assert _NOTES_AWK in (_WORKFLOWS / "release.yml").read_text(encoding="utf-8")


def test_this_version_has_release_notes() -> None:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    notes = _release_notes((_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    assert "### Added" in notes
    # The notes stop before the next version heading and the link definitions.
    assert "## [" not in notes
    assert "]: https://" not in notes


def _step_index(steps: list[dict[str, Any]], needle: str) -> int:
    """The index of the only build step whose shell holds ``needle``."""
    found = [i for i, step in enumerate(steps) if needle in str(step.get("run", ""))]
    assert len(found) == 1, f"expected one step running {needle!r}, found {len(found)}"
    return found[0]


def test_build_reads_the_tag_date_from_the_tag_itself(release_jobs: dict[str, Any]) -> None:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    run = str(steps[_step_index(steps, "creatordate")]["run"])
    # The tag object is fetched explicitly, then dated by its creator.
    assert 'refs/tags/${GITHUB_REF_NAME}:refs/tags/${GITHUB_REF_NAME}"' in run
    assert "%(creatordate:short)" in run
    # A lightweight tag carries no date of its own, so it is refused.
    assert 'git cat-file -t "refs/tags/${GITHUB_REF_NAME}")" != tag' in run
    assert run.index("cat-file") < run.index("creatordate")
    assert 'echo "TAG_DATE=$TAG_DATE" >> "$GITHUB_ENV"' in run


def test_build_refuses_unreleased_entries_and_another_day(
    release_jobs: dict[str, Any],
) -> None:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    dated = _step_index(steps, "creatordate")
    guard = _step_index(steps, 'tulip cite --check --release-date "$TAG_DATE"')
    # A tag takes the strict branch; only a rehearsal, which has no tag, may
    # fall back to the parity checks.
    run = " ".join(str(steps[guard]["run"]).split())
    assert (
        'if [ "$GITHUB_EVENT_NAME" = push ]; then tulip cite --check --release-date "$TAG_DATE"'
        " else tulip cite --check fi"
    ) in run
    upload = next(i for i, step in enumerate(steps) if "upload-artifact" in str(step.get("uses")))
    # The date is read first, and the guard runs before the distribution leaves
    # the build job, so a refused tag publishes nothing.
    assert dated < guard < upload


# The two paths through release.yml: a pushed tag, and a rehearsal run by hand.
_ON_TAG = "github.event_name == 'push'"
_ON_REHEARSAL = "github.event_name == 'workflow_dispatch'"


def _named_step(steps: list[dict[str, Any]], name: str) -> int:
    found = [i for i, step in enumerate(steps) if step.get("name") == name]
    assert len(found) == 1, f"expected one step named {name!r}, found {len(found)}"
    return found[0]


def _uses_index(steps: list[dict[str, Any]], action: str, artifact: str) -> int:
    """The index of the only step using ``action`` on the artifact named ``artifact``."""
    found = [
        i
        for i, step in enumerate(steps)
        if action in str(step.get("uses")) and step.get("with", {}).get("name") == artifact
    ]
    assert len(found) == 1, f"expected one {action} of {artifact!r}, found {len(found)}"
    return found[0]


def _publish_step(job: dict[str, Any]) -> dict[str, Any]:
    steps = [s for s in job["steps"] if "pypa/gh-action-pypi-publish" in str(s.get("uses"))]
    assert len(steps) == 1
    step: dict[str, Any] = steps[0]
    return step


def test_release_can_be_rehearsed_by_hand() -> None:
    triggers = _triggers(_load("release.yml"))
    assert triggers["push"] == {"tags": ["v*"]}
    # No inputs: a rehearsal always runs the same steps.
    assert "workflow_dispatch" in triggers
    assert not triggers["workflow_dispatch"]


def test_pypi_and_the_github_release_need_a_tag(release_jobs: dict[str, Any]) -> None:
    assert release_jobs["pypi"]["if"] == _ON_TAG
    assert release_jobs["github-release"]["if"] == _ON_TAG


def test_pypi_publishes_to_the_real_index(release_jobs: dict[str, Any]) -> None:
    pypi = release_jobs["pypi"]
    assert pypi["environment"] == "pypi"
    assert pypi["permissions"] == {"id-token": "write"}
    assert "repository-url" not in (_publish_step(pypi).get("with") or {})


def test_a_rehearsal_publishes_only_to_testpypi(release_jobs: dict[str, Any]) -> None:
    testpypi = release_jobs["testpypi"]
    assert testpypi["if"] == _ON_REHEARSAL
    assert _needs(testpypi) == {"build", "attest"}
    assert testpypi["environment"]["name"] == "testpypi"
    assert testpypi["permissions"] == {"id-token": "write"}
    assert _publish_step(testpypi)["with"]["repository-url"] == "https://test.pypi.org/legacy/"


def test_a_rehearsal_installs_back_from_testpypi(release_jobs: dict[str, Any]) -> None:
    verify = release_jobs["verify-testpypi"]
    assert verify["if"] == _ON_REHEARSAL
    assert _needs(verify) == {"build", "testpypi"}
    run = "\n".join(str(step.get("run", "")) for step in verify["steps"])
    assert "--index-url https://test.pypi.org/simple/" in run
    # Only tulip's own wheel comes from TestPyPI, where anyone can register a
    # name; never let pip resolve a dependency there.
    assert "--no-deps" in run
    assert "extra-index-url" not in run
    assert "tulip --version" in run
    env = "".join(str(step.get("env", {}).get("VERSION", "")) for step in verify["steps"])
    assert env == "${{ needs.build.outputs.version }}"


def test_build_records_the_version_it_built(release_jobs: dict[str, Any]) -> None:
    build = release_jobs["build"]
    assert build["outputs"]["version"] == "${{ steps.built.outputs.version }}"
    steps: list[dict[str, Any]] = build["steps"]
    recorded = [i for i, step in enumerate(steps) if step.get("id") == "built"]
    assert len(recorded) == 1
    # Recorded after any stamp and rebuild, so the output is what was uploaded.
    stamp = _named_step(steps, "Stamp a development version for TestPyPI")
    rebuild = _named_step(steps, "Rebuild and check the development version")
    assert stamp < rebuild < recorded[0] < _uses_index(steps, "upload-artifact", "dist")


def test_tag_checks_run_only_for_a_tag(release_jobs: dict[str, Any]) -> None:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    for needle in ("GITHUB_REF_NAME#v", "creatordate"):
        assert steps[_step_index(steps, needle)]["if"] == _ON_TAG


def test_build_cuts_the_notes_before_anything_is_published(
    release_jobs: dict[str, Any],
) -> None:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    checked = _step_index(steps, "tulip cite --check")
    notes = _step_index(steps, "CHANGELOG.md > release-notes.md")
    assert "if" not in steps[notes]
    assert checked < notes < _uses_index(steps, "upload-artifact", "release-notes")
    assert notes < _uses_index(steps, "upload-artifact", "dist")


def test_the_github_release_uses_the_notes_from_build(release_jobs: dict[str, Any]) -> None:
    steps: list[dict[str, Any]] = release_jobs["github-release"]["steps"]
    _uses_index(steps, "download-artifact", "release-notes")
    run = "\n".join(str(step.get("run", "")) for step in steps)
    assert "awk" not in run
    assert "--notes-file release-notes.md" in run


def test_the_dev_stamp_runs_only_in_a_rehearsal_after_the_real_checks(
    release_jobs: dict[str, Any],
) -> None:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    stamp = _named_step(steps, "Stamp a development version for TestPyPI")
    rebuild = _named_step(steps, "Rebuild and check the development version")
    assert steps[stamp]["if"] == _ON_REHEARSAL
    assert steps[rebuild]["if"] == _ON_REHEARSAL
    # The parity checks and the notes see the real version, never the stamp.
    assert _step_index(steps, "tulip cite --check") < stamp
    assert _step_index(steps, "CHANGELOG.md > release-notes.md") < stamp < rebuild


def _stamp_script(release_jobs: dict[str, Any]) -> str:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    run = str(steps[_named_step(steps, "Stamp a development version for TestPyPI")]["run"])
    match = re.search(r"python - <<'EOF'\n(.*?)\nEOF\n", run, re.DOTALL)
    assert match, "the stamp step should run one Python heredoc"
    return match.group(1)


def _run_stamp(
    release_jobs: dict[str, Any], directory: Path, run_number: str
) -> subprocess.CompletedProcess[str]:
    # The script is this repository's own workflow text.
    return subprocess.run(  # noqa: S603  (trusted, committed input)
        [sys.executable, "-c", _stamp_script(release_jobs)],
        cwd=directory,
        env={**os.environ, "GITHUB_RUN_NUMBER": run_number},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_stamp_sets_only_the_project_version(
    release_jobs: dict[str, Any], tmp_path: Path
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "tulip-dialect"\nversion = "0.1.0"\n\n'
        '[tool.other]\nversion_note = "0.1.0"\n',
        encoding="utf-8",
    )
    result = _run_stamp(release_jobs, tmp_path, "7")
    assert result.returncode == 0, result.stderr
    with pyproject.open("rb") as handle:
        data = tomllib.load(handle)
    assert data["project"]["version"] == "0.1.0.dev7"
    assert data["tool"]["other"]["version_note"] == "0.1.0"


def test_the_stamp_refuses_a_version_line_it_cannot_find(
    release_jobs: dict[str, Any], tmp_path: Path
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    original = '[project]\nname = "tulip-dialect"\nversion="0.1.0"\n'
    pyproject.write_text(original, encoding="utf-8")
    result = _run_stamp(release_jobs, tmp_path, "7")
    assert result.returncode != 0
    assert "could not stamp 0.1.0.dev7" in result.stderr
    assert pyproject.read_text(encoding="utf-8") == original


def test_the_workflow_awk_cuts_the_same_notes_as_the_port(tmp_path: Path) -> None:
    awk = shutil.which("awk")
    if awk is None:
        pytest.skip("awk is not installed")
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    # The program between the shell's single quotes, as awk receives it. It goes
    # in a file because Windows rewrites backslashes in command-line arguments.
    program = tmp_path / "notes.awk"
    program.write_text(_NOTES_AWK[1:-1], encoding="utf-8")
    result = subprocess.run(  # noqa: S603  (trusted, committed input)
        [awk, "-v", f"ver={version}", "-f", str(program), str(_ROOT / "CHANGELOG.md")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    changelog = (_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert result.stdout.strip()
    assert result.stdout.rstrip("\n") == _release_notes(changelog, version).rstrip("\n")


# The predicate type of a CycloneDX SBOM attestation.
_CYCLONEDX = "https://cyclonedx.org/bom"


def _verify_commands(run: str) -> list[str]:
    """Each ``gh attestation verify`` command in ``run``, continuation lines joined."""
    joined = re.sub(r"\\\n\s*", "", run)
    return [line.strip() for line in joined.splitlines() if "gh attestation verify" in line]


def _assert_verifies_both(run: str, subject: str) -> None:
    # One plain check (SLSA provenance, the default predicate) and one for the
    # SBOM, as separate commands, so dropping either one is caught.
    assert _verify_commands(run) == [
        f'gh attestation verify {subject} "${{identity[@]}}"',
        f'gh attestation verify {subject} "${{identity[@]}}" --predicate-type {_CYCLONEDX}',
    ]
    # Both must require who signed, not just which repository: --repo alone
    # accepts a file any workflow in the repository signed, from any branch.
    identity = re.search(r"identity=\((.*?)\)", run, re.DOTALL)
    assert identity, "the verify step should name the signer identity once"
    flags = " ".join(identity.group(1).split())
    assert flags == (
        '--repo "$GITHUB_REPOSITORY" --source-ref "$GITHUB_REF" '
        '--signer-workflow "$GITHUB_REPOSITORY/.github/workflows/release.yml" '
        "--deny-self-hosted-runners"
    )


def test_only_the_attest_job_can_sign(release_jobs: dict[str, Any]) -> None:
    # build installs and runs project code, so it must never hold a token that
    # can sign or publish, neither its own nor one inherited from the workflow.
    assert _load("release.yml")["permissions"] == {"contents": "read"}
    assert "id-token" not in (release_jobs["build"].get("permissions") or {})
    attest = release_jobs["attest"]
    assert attest["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "attestations": "write",
        "artifact-metadata": "write",
    }
    # It runs nothing but GitHub's own actions: no shell, no third-party code.
    assert all("run" not in step for step in attest["steps"])
    assert all(str(step["uses"]).startswith("actions/") for step in attest["steps"])


def test_both_paths_attest_what_build_made(release_jobs: dict[str, Any]) -> None:
    attest = release_jobs["attest"]
    assert _needs(attest) == {"build"}
    assert "if" not in attest
    steps: list[dict[str, Any]] = attest["steps"]
    _uses_index(steps, "download-artifact", "dist")
    _uses_index(steps, "download-artifact", "sbom")
    signing = [step for step in steps if str(step["uses"]).startswith("actions/attest@")]
    # Both run the same pinned release; tests/test_workflow_hardening.py pins the SHA.
    assert len(signing) == 2
    assert len({step["uses"] for step in signing}) == 1
    assert all(step["with"]["subject-path"] == "dist/*" for step in signing)
    provenance, sbom = signing
    assert "sbom-path" not in provenance["with"]
    assert sbom["with"]["sbom-path"] == (
        "sbom/tulip_dialect-${{ needs.build.outputs.version }}.cdx.json"
    )


def test_the_github_release_verifies_then_attaches_the_sbom(
    release_jobs: dict[str, Any],
) -> None:
    job = release_jobs["github-release"]
    assert job["permissions"] == {"contents": "write", "attestations": "read"}
    steps: list[dict[str, Any]] = job["steps"]
    _uses_index(steps, "download-artifact", "sbom")
    verify = _named_step(steps, "Verify the attestations")
    create = _named_step(steps, "Create the GitHub Release")
    assert verify < create
    run = str(steps[verify]["run"])
    _assert_verifies_both(run, '"$file"')
    assert "for file in dist/*; do" in run
    assert 'gh release create "$GITHUB_REF_NAME" dist/* sbom/*.cdx.json' in str(
        steps[create]["run"]
    )


def test_a_rehearsal_verifies_the_wheel_testpypi_serves(release_jobs: dict[str, Any]) -> None:
    job = release_jobs["verify-testpypi"]
    assert job["permissions"] == {"contents": "read", "attestations": "read"}
    steps: list[dict[str, Any]] = job["steps"]
    installed = _named_step(steps, "Install the published wheel and check its version")
    verified = _named_step(steps, "Verify the attestations on the wheel TestPyPI serves")
    assert installed < verified
    _assert_verifies_both(str(steps[verified]["run"]), "wheelhouse/*.whl")


def _sbom_step(release_jobs: dict[str, Any]) -> dict[str, Any]:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    step: dict[str, Any] = steps[_named_step(steps, "Write the SBOM from uv.lock")]
    return step


def test_the_sbom_covers_every_runtime_extra(release_jobs: dict[str, Any]) -> None:
    run = " ".join(str(_sbom_step(release_jobs)["run"]).split())
    # The export format is a uv preview feature, so its version is pinned, and
    # the lockfile is used as committed.
    assert re.search(r'pip install --quiet "uv==\d+\.\d+\.\d+"', run)
    assert "uv export --frozen --preview-features sbom-export --format cyclonedx1.5" in run
    excluded = set(re.findall(r"--no-extra (\S+)", run))
    assert "--all-extras" in run
    # Only the tooling extras are left out; anything a user installs is listed.
    assert excluded == {"dev", "docs"}
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        extras = set(tomllib.load(handle)["project"]["optional-dependencies"])
    assert excluded <= extras


def test_the_sbom_is_written_after_the_final_build_and_uploaded(
    release_jobs: dict[str, Any],
) -> None:
    steps: list[dict[str, Any]] = release_jobs["build"]["steps"]
    sbom = _named_step(steps, "Write the SBOM from uv.lock")
    recorded = next(i for i, step in enumerate(steps) if step.get("id") == "built")
    assert recorded < sbom < _uses_index(steps, "upload-artifact", "sbom")
    assert _sbom_step(release_jobs)["env"]["VERSION"] == "${{ steps.built.outputs.version }}"
    # The name build writes is the name attest signs.
    assert 'SBOM="sbom/tulip_dialect-${VERSION}.cdx.json"' in str(_sbom_step(release_jobs)["run"])


def _sbom_check(release_jobs: dict[str, Any]) -> str:
    run = str(_sbom_step(release_jobs)["run"])
    match = re.search(r"python - \"\$SBOM\" <<'EOF'\n(.*?)\nEOF\n", run, re.DOTALL)
    assert match, "the SBOM step should check the export with one Python heredoc"
    return match.group(1)


def _run_sbom_check(
    release_jobs: dict[str, Any], sbom: Path, *, event: str, version: str
) -> subprocess.CompletedProcess[str]:
    # The script is this repository's own workflow text.
    return subprocess.run(  # noqa: S603  (trusted, committed input)
        [sys.executable, "-c", _sbom_check(release_jobs), str(sbom)],
        env={**os.environ, "GITHUB_EVENT_NAME": event, "VERSION": version},
        capture_output=True,
        text=True,
        check=False,
    )


def _write_sbom(path: Path, *, version: str, components: int = 2) -> Path:
    import json

    document = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "metadata": {"component": {"name": "tulip-dialect", "version": version}},
        "components": [{"name": f"dep{i}", "version": "1.0"} for i in range(components)],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_the_sbom_check_names_the_stamped_version_in_a_rehearsal(
    release_jobs: dict[str, Any], tmp_path: Path
) -> None:
    import json

    sbom = _write_sbom(tmp_path / "sbom.cdx.json", version="0.1.0")
    result = _run_sbom_check(release_jobs, sbom, event="workflow_dispatch", version="0.1.0.dev7")
    assert result.returncode == 0, result.stderr
    written = json.loads(sbom.read_text(encoding="utf-8"))
    assert written["metadata"]["component"]["version"] == "0.1.0.dev7"
    assert len(written["components"]) == 2


def test_the_sbom_check_refuses_a_tag_the_lock_does_not_match(
    release_jobs: dict[str, Any], tmp_path: Path
) -> None:
    sbom = _write_sbom(tmp_path / "sbom.cdx.json", version="0.1.0")
    result = _run_sbom_check(release_jobs, sbom, event="push", version="0.2.0")
    assert result.returncode != 0
    assert "uv.lock names version 0.1.0, the build made 0.2.0" in result.stderr
    assert _run_sbom_check(release_jobs, sbom, event="push", version="0.1.0").returncode == 0


def test_the_sbom_check_refuses_an_empty_export(
    release_jobs: dict[str, Any], tmp_path: Path
) -> None:
    sbom = _write_sbom(tmp_path / "sbom.cdx.json", version="0.1.0", components=0)
    result = _run_sbom_check(release_jobs, sbom, event="push", version="0.1.0")
    assert result.returncode != 0
    assert "does not describe tulip-dialect and its dependencies" in result.stderr
