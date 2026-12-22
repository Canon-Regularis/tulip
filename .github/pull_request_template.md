## Summary

<!-- What this changes and why. -->

Closes #

## How it was tested

<!-- Commands you ran, and anything checked by hand. -->

## Checklist

`just check` runs the formatting, lint, type, lock and test checks in CI's
order. `lint-imports` and the docs build run separately.

- [ ] `ruff format --check src tests .github/scripts` and
      `ruff check src tests .github/scripts` pass
- [ ] `mypy` passes
- [ ] `lint-imports` passes
- [ ] `pytest -q -m "not slow"` passes, and the change comes with tests
- [ ] Docs changed: `mkdocs build --strict` passes
- [ ] Dependencies changed: `uv lock --check` passes
- [ ] numpy, pandas, scikit-learn or scipy moved: the committed boards are
      regenerated (see "Dependencies" in docs/development.md)
- [ ] A user-visible change has an entry under `[Unreleased]` in CHANGELOG.md
