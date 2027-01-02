# Contributing to tulip

Thanks for considering a contribution! Everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).

1. Read [docs/architecture.md](docs/architecture.md) (the module contract)
   and [docs/development.md](docs/development.md) for setup, commands, and
   worked examples of adding datasets, features, models, and explainers.
   [docs/public-api.md](docs/public-api.md) says what is public. Deprecate it before
   you remove or break it.
2. Keep the conventions: registry-driven components, lazy optional imports
   (`tulip.utils.optional`), full type hints, Google-style docstrings,
   `TulipError` subclasses, seeded randomness, UTF-8 everywhere.
3. Every change ships with tests; optional-dependency tests must skip cleanly
   when the extra is absent.
4. Before opening a PR: `ruff format`, `ruff check`, `mypy`, `lint-imports`,
   and `pytest` must pass. `just check` runs them all, with the docs build and
   CI's other quick checks. `pre-commit install` runs ruff on every commit, and
   mypy when files under `src/` change, both at the versions CI uses. The pull
   request template lists the full checklist.
5. Dataset contributions must respect source licences.

Open an issue with one of the forms: a bug report (with the output of
`tulip --version` and `tulip doctor`), a feature request, or a dataset request.

Never report a security vulnerability in a public issue. Follow the
[security policy](.github/SECURITY.md) instead.
