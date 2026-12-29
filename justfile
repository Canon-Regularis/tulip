# Task runner for tulip. `just` is entirely optional -- every recipe below is a
# single command you can copy and run by hand, and CI does not depend on it.
# Its only job is to keep local commands and .github/workflows/ci.yml identical,
# so "it passed locally" means something.
#
#   just            # list recipes
#   just install    # set up .venv; run it again when uv.lock changes
#   just check      # every CI job except `build` and those listed below
#   just build      # CI's `build` job
#
# These CI jobs have no recipe, because they need repeated benchmark runs, another
# Python environment, Docker or the results of other jobs: repro, minimum, docker,
# docker-serve, coverage.
# tests/test_justfile.py fails when a CI job is neither run here nor listed above.
#
# Install: https://github.com/casey/just

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# The project is developed on Windows and tested on Linux in CI.
py := if os_family() == "windows" { ".venv\\Scripts\\python.exe" } else { ".venv/bin/python" }

# import-linter has no `python -m` form, so its command is called by path.
lint-imports := if os_family() == "windows" { ".venv\\Scripts\\lint-imports.exe" } else { ".venv/bin/lint-imports" }

# The extra set CI installs. torch-backed extras (transformers/speech) are
# omitted deliberately: their tests skip via pytest.importorskip.
extras := "--extra dev --extra boosting --extra viz --extra explain --extra serve --extra hf --extra audio"

_default:
    @just --list

# The versions are the ones uv.lock pins, which CI tests with. --inexact keeps
# anything else installed there.
# Install the package, the CI extra set and the docs tools into ./.venv
install:
    {{ py }} -m pip install --quiet "uv==0.12.0"
    {{ py }} -m uv sync --locked --inexact {{ extras }} --extra docs

# Format sources in place
fmt:
    {{ py }} -m ruff format src tests .github/scripts

# Fail if anything is unformatted (what CI runs)
fmt-check:
    {{ py }} -m ruff format --check src tests .github/scripts

# Lint
lint:
    {{ py }} -m ruff check src tests .github/scripts

# Fail if a module breaks the layered-import contracts in .importlinter
imports:
    {{ lint-imports }}

# Audit the GitHub workflows. Set GH_TOKEN to include the online audits, as CI does
workflows:
    {{ py }} -m uv tool run zizmor@1.33.1 .github/

# Type-check (blocking in CI)
typecheck:
    {{ py }} -m mypy

# Full test suite, including slow-marked tests
test:
    {{ py }} -m pytest -q

# Skip slow-marked tests (what CI runs)
test-fast:
    {{ py }} -m pytest -q -m "not slow"

# Tests with coverage; fails below the fail_under floor in pyproject.toml
cov:
    {{ py }} -m pytest -q -m "not slow" --cov=tulip --cov-report=term

# Re-resolve uv.lock after changing dependencies in pyproject.toml
lock:
    {{ py }} -m uv lock

# Fail if uv.lock is stale relative to pyproject.toml (what CI checks)
lock-check:
    {{ py }} -m uv lock --check

# Audit every package in uv.lock against the allowlist (what the Audit workflow
# runs). `uv audit` is experimental, so this installs the uv release CI pins.
audit:
    {{ py }} -m pip install --quiet "uv==0.12.0"
    {{ py }} .github/scripts/audit_lock.py

# Fail if CITATION.cff or .zenodo.json disagrees with pyproject.toml
cite:
    {{ py }} -m tulip.cli.app cite --check

# Build the docs site into site/; fails on a broken link or API reference
docs:
    {{ py }} -m mkdocs build --strict

# Every CI job except `build` and those the header lists, quick ones first
check: fmt-check lint imports workflows typecheck lock-check cite docs cov

# Write the generated synthetic corpus to data/raw/synthetic
synth:
    {{ py }} -m tulip.cli.app data synthesize --out data/raw/synthetic

# Regenerate the committed, byte-reproducible leaderboard
bench:
    {{ py }} -m tulip.cli.app leaderboard benchmarks/suite.yaml --out benchmarks/results

# Build the package, then check the wheel in a clean environment (CI's `build` job)
build:
    {{ py }} -m pip install --quiet build twine
    {{ py }} -m build
    {{ py }} -m twine check dist/*
    {{ py }} .github/scripts/check_wheel.py
