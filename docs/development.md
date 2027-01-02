# Development guide

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; source .venv/bin/activate elsewhere
pip install -e ".[dev]"           # plus any extras you work on, e.g. .[viz,explain]
pre-commit install
```

pip installs the newest releases that `pyproject.toml` allows. CI tests with the
versions in `uv.lock`. To work with exactly those, use
[uv](https://docs.astral.sh/uv/) instead of the pip line. It creates `.venv` if
there is none:

```bash
uv sync --locked --extra dev --extra boosting --extra viz --extra explain --extra serve --extra hf --extra audio
```

This also removes packages from `.venv` that these extras do not need. Add
`--inexact` to keep them. `just install` runs the same command with `--inexact`, and
adds `--extra docs` for the docs build. It and some other `just` recipes need pip in
`.venv`, so make that one with `python -m venv .venv` first. A `.venv` that `uv sync`
created has no pip.

## Everyday commands

```bash
python -m pytest -q                 # full suite (optional-dep tests skip cleanly)
python -m pytest -q -m "not slow"   # what CI runs on every pull request
python -m ruff format src tests     # format
python -m ruff check src tests      # lint (--fix for autofixes)
python -m mypy                      # type check (config in pyproject.toml)
```

With [just](https://github.com/casey/just) installed, two recipes run what CI runs:

- `just check` runs the formatting, lint, import contract, workflow, type, lock,
  citation, docs and test checks. It stops at the first failure.
- `just build` builds the package and checks the wheel in a clean environment.

Run `just install` first, and again when `uv.lock` changes, so that `.venv` holds the
versions CI uses. CI's `repro`, `minimum`, `docker`, `docker-serve` and `coverage`
jobs have no recipe, because they need repeated benchmark runs, another Python
environment, Docker or the results of other jobs.

Pull requests skip the slow tests, and run the heavy extras only at their
[minimum versions](#minimum-versions). The `Extras` workflow
(`.github/workflows/extras.yml`, job `extras`) covers them: every Monday, and on
demand with `gh workflow run extras.yml`, it installs CPU torch plus the `docs`,
`transformers`, `fasttext` and `umap` extras on top of the pull request set, on
Python 3.12, and runs the whole suite, slow tests included. It sets `TULIP_FORBID_IMPORT_SKIPS=1`, which
turns any `pytest.importorskip` skip into a failure, so a green run means those
tests passed. Set the same variable locally to check that your own install runs
everything:

```bash
TULIP_FORBID_IMPORT_SKIPS=1 python -m pytest -q
```

A test that imports a new optional module with `importorskip` must also have its
extra installed by that workflow; `tests/test_ci_extras.py` checks this.

**Coverage.** `just cov` measures it, and fails below the floor, `fail_under` in
`pyproject.toml`. So does each CI `test` job. The floor assumes the extras those jobs
install, so run `just install` first. With only the `dev` extra, many tests skip and
the figure can fall below it. The floor sits a little below the measured figure. Raise
it when that figure has clearly risen.

To see a pull request's coverage, open its CI run. The `coverage` job adds the total to
the run summary, with the lines the `test` jobs do not run in each source file the pull
request changes. Those jobs skip the slow tests and the tests that need torch, fastText
or UMAP, so lines that only those tests run are listed too. The `Extras` run includes
them, and shows its own figure in the same place.

The architecture contract is in [docs/architecture.md](architecture.md). It
covers the module layout, the canonical registry names, and the conventions
reviews enforce (lazy optional imports, seeded randomness, UTF-8 IO, `TulipError`
subclasses). Read it before adding a subsystem.

## Adding components

Everything extends through registries. No core code changes.

**A model.** Register a factory in `tulip/models/` (see
`tulip/models/classical.py`):

<!-- not run: a template, which would register a model that does not exist -->
```python
from tulip.models.registry import MODELS

@MODELS.register("my_model")
def my_model(*, alpha: float = 1.0, **params):
    return SomeSklearnCompatibleClassifier(alpha=alpha, **params)
```

It is then usable as `model: {name: my_model, params: {alpha: 0.5}}` in an
experiment YAML, in `tulip benchmark -m my_model`, and in
`DialectClassifier(model="my_model")`. The contract is
`fit`/`predict`/`predict_proba`/`classes_`. Import heavy dependencies lazily with
`tulip.utils.optional.optional_import` inside methods, never at module level.

**A feature extractor.** Register an sklearn transformer in `TEXT_FEATURES` or
`AUDIO_FEATURES` (`tulip/features/registries.py`). sklearn must see it as fitted
after `fit`, or explanations and uncertainty fail on a trained model. A stateful
extractor sets a trailing-underscore attribute in `fit`, such as
`vocabulary_`. One that learns nothing lists `StatelessTransformerMixin`
(`tulip/features/_stateless.py`) first in its bases. `tests/test_features_fitted.py`
checks every registered extractor.

**A dataset.** Subclass `ManifestBackedLoader` (`tulip/data/loaders/_base.py`).
Set `dataset_name`, `label_defaults`, and an `acquisition` string (shown by
`tulip data download`). Register with `@DATASETS.register(...)`. Add a
`DatasetInfo` entry to `tulip/data/catalog.py`. Document the local layout in
[docs/datasets.md](datasets.md). If the corpus has a licence-clean bulk source,
set `auto_downloadable = True` and override `download(root, **options)` to write
the documented layout (see `BigosLoader`).

**An explainer.** Register in `EXPLAINERS` (`tulip/explain/registry.py`).
Implement `explain(pipeline, raw_input, **kwargs) -> Explanation`.

**A command.** Add it to the module in `tulip/cli/commands/` that fits, or to a new
one imported in `tulip/cli/app.py`. A new top-level command also needs a place in
`PANELS` (`tulip/cli/_panels.py`), which groups `tulip --help` and the
[CLI reference](reference/cli.md). Write its help in plain text, with single
backticks around code. Other markup, such as bold or links, does not show correctly in
both places. The reference page is built from that help during the docs build, so there
is nothing else to write. `mkdocs serve` shows changed help after a restart.

**Document what you add.** A name is public once it has an entry in `docs/reference/`.
`tests/test_public_api.py`, and `tests/test_docs_configuration.py` for config keys, fail
until each of these is done. They say which file to change:

- A name in the `__all__` of a public package needs a `:::` entry on a reference page.
- A new entry, or a new name in `tulip` itself, goes into `tests/public_api.txt`.
- A component name needs a place on the reference page of its kind.
- A new config key goes into the example in `docs/reference/configuration.md` and the
  docstring of its class.

Each addition ships with tests under `tests/`. File names are flat and
area-prefixed, e.g. `test_models_*.py`. Optional-dependency tests guard with
`pytest.importorskip`.

## Naming other code in docstrings

Write the name as a Sphinx role, such as `` :func:`load_model` ``. The docs build turns it
into a link if the name has an entry on a reference page, and into plain code if it has
none. Use `class`, `func`, `meth`, `attr`, `data`, `mod` or `exc`.

- A name is looked up from where the docstring stands: first in the class, then in the
  module with its imports, then in the packages above it. Any other name needs its full
  path.
- `` :func:`~tulip.data.deduplicate_samples` `` shows only the last part,
  `deduplicate_samples`. Without the `~` the page shows the path as written.
- The public path and the path of the module that defines the name both work.
- In a `Raises:` section, write the name of the error as plain text, without a role. It
  becomes a link by itself.

`.github/scripts/docstring_markup.py` does the conversion. It also checks every page, so
`mkdocs build --strict` fails when a page still shows Sphinx markup, for example an unknown
role such as `` :ref:`glossary` ``. The pages themselves are Markdown: link to an entry
there with `` [`load_model`](reference/models.md#tulip.models.load_model) ``.

## Deprecating something

[Public API and deprecations](public-api.md) says what is public and how long a
deprecation lasts. Nothing public goes, changes its name or breaks without these steps.

1. Keep the old way working, and make it give a notice:
    - **Python.** Call `warn_deprecated` from `tulip.utils.deprecation` first thing in the
      old function or constructor, or where the old parameter turns out to be set. For a
      class that saved models contain, keep the old name importable: unpickling does not
      run the constructor.
    - **A command.** Pass `deprecated=True` to `@app.command`, and say in its help what to
      use instead. Also log `deprecation_message(...)` as a warning, because typer's own
      message does not say what to use.
    - **An option.** Start its help with `(deprecated, use --new)`, and log
      `deprecation_message(...)` as a warning when it is set. Do not use `hidden=True`,
      which also removes it from the CLI reference.
    - **A config key or a component name.** Log `deprecation_message(...)` as a warning. A
      `DeprecationWarning` would not reach people who run commands.
    - **Anything else**, such as a `--json` field or an endpoint. The changelog is enough.
2. Add it under "Deprecated" in `CHANGELOG.md`, with the replacement and the first release
   without it.
3. Test that the old way still works and gives the notice.
4. When that release comes, remove it, take it out of the reference page and
   `tests/public_api.txt`, and list it under "Removed" in the changelog.

A change to a file that tulip reads back may need a higher format number. The
[policy](public-api.md#files-tulip-writes) says when.

## Testing philosophy

- The synthetic corpus in `tests/conftest.py` (`make_samples`) covers three
  dialects plus standard Polish, with several speakers per class. That is enough
  to exercise stratified speaker-disjoint splitting and end-to-end training.
- Pure-Python code is tested exactly: hand-computed metrics, split disjointness,
  dedup determinism.
- The Python examples in the README and the docs run, and so do the scripts and the
  notebook in `examples/`. `tests/test_docs_python.py` runs each `python` block in a
  folder with `configs/` and a trained model. If a block cannot run, say why in a
  comment above it, which does not show on the page:
  `<!-- not run: needs the network -->`.
- Heavy-model paths (torch, speechbrain, fasttext) get construction and
  registration tests everywhere. `slow`-marked smoke tests cover the paths where
  a GPU-less run is realistic.

## Dependencies

`pyproject.toml` holds the floors tulip supports, and `uv.lock` pins one tested
resolution of them. CI's `lock` job fails a PR whose `pyproject.toml` changed
without the lock. Every CI job that installs tulip uses the locked versions, except
the [`minimum` job](#minimum-versions), so a new release of a dependency cannot
break an unrelated PR. The tools that build
packages, such as hatchling, are not in the lock and still come at their newest.
The weekly [canary](#the-canary) tests the newest releases instead.

- **Weekly updates.** Dependabot's uv ecosystem opens PRs that update `uv.lock`
  only (`versioning-strategy: lockfile-only` in `.github/dependabot.yml`). Every
  package in the `dev` extra arrives in one grouped `dev-tooling` PR. The
  [pre-commit hooks](#pre-commit-hooks) run ruff and mypy from the lock, so that PR
  moves them too.
- **Raising a floor** is a deliberate edit: change `pyproject.toml`, run
  `uv lock`, and commit both. CI [tests the floors](#minimum-versions).
- **Packages locked twice are bumped by hand.** `uv.lock` holds numpy, scipy,
  shap and xgboost at two versions, one per Python range, because their newest
  releases dropped Python 3.11. Dependabot would pin one version across both
  ranges, so it ignores them. Bump one with `uv lock --upgrade-package <name>`,
  which upgrades every range. A test keeps that ignore list equal to the packages
  the lock actually splits. Dependabot still raises alerts for them but opens no
  security update PR, so the [vulnerability audit](#vulnerability-audit) is what
  fails CI on an advisory in either locked version, and its output names the
  version to bump to.
- **numpy, pandas, scikit-learn and scipy** record their locked versions in the
  committed boards' `provenance.json`. pandas and scikit-learn arrive together as
  one `reproducibility` PR, and numpy and scipy come from a hand bump. Either way,
  `tests/test_dependency_automation.py` fails until the boards are regenerated on
  that branch:

  ```bash
  tulip leaderboard benchmarks/suite.yaml --out benchmarks/results
  tulip leaderboard benchmarks/tracked_suite.yaml --tracks --out benchmarks/results
  tulip repro verify benchmarks/suite.yaml
  tulip repro verify benchmarks/tracked_suite.yaml --tracks
  ```

- **Security.** Dependabot alerts and security updates are enabled on the
  repository. The ignore list applies to security updates too: an advisory for
  numpy, scipy, shap or xgboost still raises an alert, but no PR. The
  [vulnerability audit](#vulnerability-audit) fails CI on it, and it is fixed
  with a hand bump. A
  security update for any of the four provenance packages needs the same
  regeneration.
- **Cooldown.** Dependabot's version updates propose a release only after it
  has been out for a week. A compromised release is usually pulled within days,
  so a routine bump cannot bring one in before then. Security updates skip the
  cooldown and arrive at once.

### Docker base image

Both Dockerfiles build from `python:3.12-slim`, pinned by digest, so a commit always
builds on the same image. The tag moves when the image is rebuilt, for example with
Debian security fixes. Once the newest rebuild has been out for a week, Dependabot
opens one PR that updates the digest in both files, and CI's docker jobs build and test
the images on it. An open PR does not follow later rebuilds, so merge it soon, or
comment `@dependabot recreate` on it to have it checked again.

Dependabot does not propose a newer Python. To move to one, change the tag and the
digest on all four `FROM` lines. Docker follows the digest and ignores the tag, so a
new tag alone changes nothing. This prints the digest of a tag, for every platform:

```bash
docker buildx imagetools inspect python:3.13-slim --format '{{.Manifest.Digest}}'
```

CI gets the pinned image from AWS's or Google's mirror first, because Docker Hub limits
how often GitHub's runners can pull (`.github/scripts/pull_base_images.py`). A local
`docker build` pulls it from Docker Hub.

### Swagger UI

The service's `/docs` page loads Swagger UI from jsDelivr at the version in
`src/tulip/serve/_api_docs.py`, and the browser checks each file against the checksum
there. The version is not in `uv.lock`, so neither Dependabot nor the
[vulnerability audit](#vulnerability-audit) watches it. Look at the
[Swagger UI releases](https://github.com/swagger-api/swagger-ui/releases) now and then,
and move to a newer one by hand:

1. Compute the checksum of both files at the new version:

    ```bash
    version=5.36.0
    for file in swagger-ui-bundle.js swagger-ui.css; do
      echo "$file sha384-$(curl -sSf "https://cdn.jsdelivr.net/npm/swagger-ui-dist@$version/$file" \
        | openssl dgst -sha384 -binary | openssl base64 -A)"
    done
    ```

2. Change the version and both checksums in `_api_docs.py`.
3. Start the service, open `/docs` in a browser, and send a request with "Try it out".
   The tests do not use the network, so they cannot notice a wrong checksum. The
   browser refuses such a file, and its console shows the checksum of the file it got.

### Pre-commit hooks

The ruff and mypy hooks run the versions in `uv.lock`, the same as CI, whatever your
`.venv` holds. pre-commit installs uv for them, so you do not need uv yourself. They
run in an environment that pre-commit keeps for them, and leave `.venv` alone.

- **Network.** The first run downloads every hook and can take a few minutes. After
  that, the ruff and mypy hooks need the network when `uv.lock` moves one of tulip's
  core or `dev` packages, and may need it when `pyproject.toml` changes. To commit
  offline then, skip them with `SKIP=ruff-check,ruff-format,mypy git commit`. In
  PowerShell, set `$env:SKIP` first. CI still runs the checks.
- **Repair.** If you interrupt a run while it installs, or mypy reports missing
  modules that CI does not, run `pre-commit clean` and commit again.
- **Python.** pre-commit itself must run on Python 3.11 or newer, as it does when
  installed in `.venv` as above.
- **uv settings.** The hooks obey your `UV_*` variables. They need `UV_LOCKED` and
  `UV_NO_SYNC` unset. A package mirror must be set up for uv, which does not read
  pip's configuration.
- **Updates.** Nothing pins ruff or mypy in `.pre-commit-config.yaml`. The uv
  release there must match CI's, and `tests/test_precommit_hooks.py` checks it.
  Dependabot updates the hooks that come from another repository.

### Minimum versions

CI's `minimum` job installs the floors on Python 3.11 and runs the tests, so
`pyproject.toml` never promises a version that does not work. It has two entries,
because no single install reaches every floor: FastAPI needs a newer pydantic than
tulip's own floor, and import-linter a newer rich.

- `core` installs tulip alone, plus pytest and hypothesis. It also builds tulip
  with the oldest hatchling that `[build-system]` allows.
- `extras` installs every extra, with CPU torch. It also builds the docs.

Each entry first runs `.github/scripts/check_minimum_versions.py`, which fails when
an installed version is not the declared floor. For the extras it also imports
their main packages, because the tests never import some of them, such as
`datasets`.

Direct dependencies come at their floor. The packages they pull in come at their
newest as of `UV_EXCLUDE_NEWER`, a fixed date in the job, so a new release cannot
fail an unrelated PR.

To run the core entry locally, use a separate environment, so your own `.venv` keeps
its versions (on Windows, `Scripts` replaces `bin`):

```bash
uv venv --python 3.11 .venv-minimum
uv pip install --python .venv-minimum --resolution lowest-direct --exclude-newer 2026-08-01 -e . "pytest>=9.1.1" "hypothesis>=6.156.6"
.venv-minimum/bin/python .github/scripts/check_minimum_versions.py core
.venv-minimum/bin/python -m pytest -q -m "not slow"
```

When the job fails:

- **A test or import fails at a floor.** Raise that floor to the first version that
  works, run `uv lock`, and add a changelog entry. Do not relax the test.
- **The script reports a newer version than the floor.** Another package needs the
  newer one. Raise the floor to match.
- **uv finds no version of a package.** The new floor was released after
  `UV_EXCLUDE_NEWER`. Move the date to just after that release, in the job and in
  the commands above.

### The canary

The Canary workflow (`.github/workflows/canary.yml`) installs the newest release
of every dependency with pip, without the lock, and runs CI's lint, type, test
and docs checks on Python 3.14. It runs every Monday, blocks nothing, and can be
started by hand:

```bash
gh workflow run canary.yml
```

When it fails, a new release has broken something that the locked versions do not
show yet. Its `List the installed versions` step says what it tested; compare
that with `uv.lock` to find the release. Then either:

- **Fix tulip**, if the new release changed something on purpose. The fix must
  also pass with the locked version, since CI still uses it. Once it is in,
  `uv lock --upgrade-package <name>` moves the lock.
- **Exclude the release** in `pyproject.toml` (for example `!=1.10.0`) if it is
  broken, and run `uv lock`. Anyone who installs tulip with pip gets the newest
  release too, so they are affected until then.

### Vulnerability audit

The Audit workflow (`.github/workflows/audit.yml`) runs `uv audit` over every
package in `uv.lock`, using the OSV advisory database. It reads the lock
directly, so a package the lock holds at two versions is checked at both. It
runs on pull requests and pushes that change the lock, `pyproject.toml`, or the
audit itself, and every Monday, since new advisories appear without any change
here. Run the same check locally:

```bash
just audit
# or: python .github/scripts/audit_lock.py
```

Advisories that tulip accepts are listed in `.github/vulnerability-allowlist.toml`,
each with the reason tulip is not exposed. Upgrading is always the first choice.
An entry is only for an advisory with no usable fix that needs a code path
tulip never takes. By default an entry holds only until a fixed release exists.

The audit fails in five ways. Each has one next step:

- **An advisory is not allowlisted.** Bump the package to a fixed version: `uv
  lock --upgrade-package <name>`, which for numpy, scipy, shap and xgboost
  upgrades both locked versions. If the package is numpy, pandas, scikit-learn or
  scipy, regenerate the boards as above. Add an allowlist entry only when no fix
  exists and tulip is not exposed.
- **An accepted advisory now has a fixed release.** Bump the package as above
  and delete its entry.
- **An entry matches no reported advisory.** A bump already cleared it; delete
  the entry.
- **An entry names the wrong package.** Correct the entry.
- **uv audited a different number of packages than `uv.lock` holds.** Part of
  the lock went unchecked, usually because a different uv release reads the lock
  differently. Run the audit with the uv release CI pins (`just audit` installs
  it), and if that still differs, report it to uv.

## Workflow security

The GitHub Actions workflows follow a few rules, and
`tests/test_workflow_hardening.py` checks each one:

- **Actions are pinned to a full commit SHA**, with the release in a comment:
  `uses: actions/checkout@<sha> # v7.0.1`. A tag can be moved to new code; a
  SHA cannot. Dependabot bumps the SHA and the comment together. A workflow in
  this repository is called with `$/.github/workflows/<file>`, which always
  loads it from the running commit. actionlint 1.7.12 does not know the `$/`
  form yet and reports it as an error. Ignore that one report.
- **No checkout keeps the job token** (`persist-credentials: false`), since no
  job pushes with git.
- **Every job has a timeout**, so a hung step cannot run for six hours.
- **Jobs that publish restore no cache.** The release build and the docs deploy
  never read a cache that another run on main could have written.
- **Write permissions are granted job by job.** Each workflow's own
  permissions are read-only.

CI's `lint` job runs [zizmor](https://docs.zizmor.sh/) over `.github/` and fails
on any finding. Run the same release before pushing a workflow change:

```bash
uvx zizmor@1.33.1 .github/
```

Set `GH_TOKEN` (for example `GH_TOKEN=$(gh auth token)`) to include its online
audits, such as checking that every pinned SHA belongs to its action's
repository.

The repository's Actions settings also require every action to be pinned to a
full-length SHA, so an unpinned action cannot run at all. A maintainer turns
that on once, after the pins are on main:

```bash
gh api -X PUT repos/Canon-Regularis/tulip/actions/permissions \
  -F enabled=true -f allowed_actions=all -F sha_pinning_required=true
```

## Release checklist

Releases are automated. Pushing a version tag runs the `Release` workflow. It
first runs the full CI suite on the tagged commit, then builds and verifies the
distribution, publishes it to PyPI with trusted publishing, and only then
creates the GitHub Release with the notes for that version from `CHANGELOG.md`.
Each stage waits for the one before. A failing test stops the release before
anything is uploaded, and a failed upload stops it before the GitHub Release is
created. If only the last stage fails, re-run that job: PyPI already has the
files. An upload can fail partway, leaving the wheel on PyPI without the sdist.
PyPI refuses a file it already has, so recover by yanking that version and
releasing the next one. Documentation deploys to GitHub Pages on every push to
`main`.

1. `python -m pytest` green locally and in CI. `ruff format --check`,
   `ruff check`, and `mypy` clean.
2. Bump `version` in `pyproject.toml`, and match it in `CITATION.cff` and
   `.zenodo.json`. `tulip cite --check` verifies that the version and the
   licence agree across all three files.
3. Move the `[Unreleased]` items in `CHANGELOG.md` into a section for the new
   version, dated the day you tag, and set the same date as `date-released` in
   `CITATION.cff`. `tulip cite --check` fails if the section is missing or the
   two dates differ, and the workflow refuses a tag with no matching section.
   The workflow also runs `tulip cite --check --release-date <tag day>`, which
   refuses the tag while any entry sits above the new section (normally under
   `[Unreleased]`), or when the section and `date-released` name a day other
   than the one you tagged on. Run the same check on the day you tag:
   `tulip cite --check --release-date "$(date +%F)"`.
4. Update the README and docs for any new components or CLI surface.
5. Commit and push, then rehearse the release on TestPyPI from that commit
   (see "Rehearse on TestPyPI first" below) and check that it installs.
6. Make an annotated tag on the same commit and push it:
   `git tag -a v<version> -m "tulip <version>" && git push origin v<version>`
   (`git tag -s` signs it and works too). The workflow refuses a lightweight
   tag, because only an annotated tag records the day it was made.

If the release check fails, nothing has been published yet. Delete the tag
(`git push --delete origin v<version>` and `git tag -d v<version>`), fix the
CHANGELOG and the citation date on `main`, then tag again.

One-time setup for a new repository: add this repository, the `release.yml`
workflow and the environment `pypi` as a trusted publisher on the
`tulip-dialect` PyPI project (PyPI already has an unrelated `tulip`, so the
distribution publishes under that name while the import package and CLI stay
`tulip`), create the `pypi` environment in the repository settings, and enable
GitHub Pages with GitHub Actions as the source. Naming the environment on the
publisher means only the publish job can upload; the jobs that build and attest
cannot.

### Verifying a release

Every release attests its wheel and sdist twice, with GitHub artifact
attestations signed through Sigstore:

- SLSA build provenance, which ties each file to this repository, the
  `release.yml` workflow and the tagged commit;
- a CycloneDX SBOM of the runtime dependencies: the core and every extra except
  `dev` and `docs`, at the versions pinned in `uv.lock`. CI tests the core and the
  `boosting`, `viz`, `explain`, `serve`, `hf` and `audio` extras at those
  versions, but not the other extras. The SBOM is also attached to the GitHub
  Release as `tulip_dialect-<version>.cdx.json`.

A separate `attest` job signs them. It is the only job that can store
attestations, and it runs nothing but GitHub's own actions; the build job,
which installs and runs project code, never holds a signing token. PyPI and
TestPyPI uploads wait for it, and the release job verifies both attestations
before it creates the GitHub Release. To check a wheel or sdist you downloaded
from the GitHub Release or PyPI:

```bash
gh attestation verify tulip_dialect-<version>-py3-none-any.whl \
  --repo Canon-Regularis/tulip --source-ref refs/tags/v<version> \
  --signer-workflow Canon-Regularis/tulip/.github/workflows/release.yml
gh attestation verify tulip_dialect-<version>-py3-none-any.whl \
  --repo Canon-Regularis/tulip --source-ref refs/tags/v<version> \
  --signer-workflow Canon-Regularis/tulip/.github/workflows/release.yml \
  --predicate-type https://cyclonedx.org/bom
```

The first checks the build provenance, the second the SBOM. `--repo` alone
would accept a file signed by any workflow in the repository, including a
rehearsal run from a branch; `--signer-workflow` and `--source-ref` require the
release workflow and the release tag. The Zenodo record archives the tagged
source tree, not these files, so it has no attestation of its own; the signed
tag and commit vouch for it.

### Rehearse on TestPyPI first

PyPI never accepts the same version twice, so the first tag of a version is
the only chance to publish it. Rehearse first. Running the `Release` workflow
by hand runs the same pipeline against TestPyPI:

- the full CI suite, as for a tag;
- the same build checks, except the two that need a tag: the tag-version guard
  and the tag-day `--release-date` check (run that one yourself on the day you
  tag, as step 3 says);
- this version's notes cut out of `CHANGELOG.md`, shown in the run summary;
- a development version, `<version>.dev<run number>`, built and published to
  TestPyPI with the `testpypi` environment;
- the same build provenance and SBOM attestations as a release;
- a fresh runner that installs that wheel back from TestPyPI, checks
  `tulip --version`, and runs `gh attestation verify` on it, so the bytes
  TestPyPI serves are shown to be the ones that were signed.

It never uploads to PyPI and never creates a GitHub Release. Every run
publishes a new development version, so to try again, run it again rather than
re-running the old run.

One-time setup: on [TestPyPI](https://test.pypi.org/), which needs its own
account, add a pending trusted publisher for the project `tulip-dialect`, with
owner `Canon-Regularis`, repository `tulip`, workflow `release.yml` and
environment `testpypi`. The `testpypi` environment already exists in the
repository settings.

To rehearse, run it from the branch you will tag:

```bash
gh workflow run release.yml --ref main
```

It prints the new run's link. Watch it with `gh run watch <run id>`, where the
run id is the number at the end of that link, or run `gh run watch` and pick the
run from its list. The run summary shows the version it published.

To check the result by hand, install it in a clean environment. Take only
tulip's own wheel from TestPyPI (`--no-deps`), since anyone can register a
name there; its dependencies then come from PyPI:

```bash
python -m venv /tmp/tulip-rehearsal
/tmp/tulip-rehearsal/bin/pip download --no-deps --only-binary :all: \
  --index-url https://test.pypi.org/simple/ --dest /tmp/tulip-wheel \
  "tulip-dialect==<version>.dev<run number>"
/tmp/tulip-rehearsal/bin/pip install /tmp/tulip-wheel/*.whl
/tmp/tulip-rehearsal/bin/tulip --version
```

On Windows the venv's programs are in `Scripts\` instead of `bin/`.
