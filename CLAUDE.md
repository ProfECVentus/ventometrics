# CLAUDE.md

Public package `ventometrics`: statistics for wind time series. This repository is **public**.

## Working rules
- Explain first, wait for OK. Explanations in German, code, docstrings and commits in English.
- The developer is learning: give hints first on learning tasks.

## Scope
- Functions on pandas Series, DataFrames and numpy arrays only. No own data container,
  no file readers, no metadata classes.
- No client data, project names, coordinates or API keys anywhere (code, tests, docs, commits).
  Tests use `ventometrics.synthetic` only.
- Dependencies: numpy and pandas only. Anything else needs a good reason. scipy is allowed in the
  tests (dev extra) as an independent reference, never in `src/`.

## Conventions
- Units: m/s, degrees (from, clockwise), °C, hPa, %. NaN is ignored, never filled silently.
- Inputs keep their type (Series in, Series or float out, DataFrame in, one result per column).
- Every public function: docstring with units and, where it applies, the standard (IEC 61400-12-1, 61400-1).
- pandas 3: no chained assignment, month end is `"ME"`.

## Tests
- Four layers: reference (independent calculation or published value), property (hypothesis),
  input types and edge cases, doctests. A new public function needs at least one reference test
  and, where a general rule exists, a property test.
- Warnings are errors, coverage must stay >= 95 %.

## Documentation
- MkDocs with mkdocstrings: `docs/guide/*.md` (hand written, with runnable examples) and
  `docs/reference/*.md` (generated from the docstrings). Docstrings in Google style.
- A new public function: docstring with units and standard clause, and an example in the guide
  of its topic. `tests/test_docs.py` runs every example.
- Build check: `uv run mkdocs build --strict`.

## Checks before a commit
`uv run ruff check . && uv run ruff format --check . && uv run pytest -q`
Before a release also: `HYPOTHESIS_PROFILE=thorough uv run pytest -q`

## Releases
Bump `version` in pyproject.toml, update CHANGELOG.md, tag `vX.Y.Z`, publish a GitHub release.
The Publish workflow uploads to PyPI. Never reuse a version number.
