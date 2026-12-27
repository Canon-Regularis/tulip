# Clean-room environment for reproducing the tulip leaderboard from source.
#
# The image installs tulip with the exact dependency versions in uv.lock and, by
# default, reproduces the committed synthetic leaderboard from scratch and diffs
# it against the committed board. provenance.json should match in every field
# except its metrics (`results`): it records the locked versions read from
# uv.lock, so a missing lock shows up there as drift. The metrics, there and in
# leaderboard.md and significance-*, can differ in late digits across platforms,
# because BLAS builds differ, so drift in them alone is informative rather than
# a failure. Run the image on the platform that produced the committed board for
# an exact match of every file.

# Turn uv.lock into a pinned requirements file. uv stays in this stage only.
# The pin matches the SBOM step in release.yml, so both read the lock the same way.
# Both stages use the official python image, pinned by digest so that every build
# of a commit starts from the same one. Dependabot moves the digest. The FROM lines
# use the image's Docker Hub name, because Dependabot cannot reliably list the tags
# on AWS's mirror. CI takes the same digest from a mirror, with
# .github/scripts/pull_base_images.py, because Docker Hub rate-limits its runners.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS lock
RUN pip install --no-cache-dir --disable-pip-version-check "uv==0.12.0"
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project -o /requirements.txt

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install the locked dependencies first, so a source change does not reinstall
# them. The export is the full closure, so --no-deps installs exactly those
# versions and nothing newer. The synthetic leaderboard uses only classical
# models, so the base install (no torch or fasttext extras) is enough.
COPY --from=lock /requirements.txt /tmp/requirements.txt
RUN pip install --no-deps -r /tmp/requirements.txt

# Then tulip itself. uv.lock stays in /app because provenance reads the locked
# versions from it. pip check fails the build if the closure missed anything.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps . && pip check

# The configs, the suite, and the committed board to reproduce and compare with.
COPY benchmarks ./benchmarks

# Reproduce the committed board in full isolation and diff it. Override this
# command to regenerate the board instead, for example:
#   docker run --rm -v "$PWD/out:/out" tulip \
#     tulip leaderboard benchmarks/suite.yaml --out /out
CMD ["tulip", "repro", "from-scratch", "benchmarks/suite.yaml"]
