# Working on the library

## Setup

From a clone of the repository:

```bash
pip install -e ".[dev,docs]"
```

`-e` installs the package in editable mode, so changes under `src/` take effect
without reinstalling.

## The checks

Continuous integration (GitHub Actions) runs these on every push and pull
request; run them locally before committing.

```bash
ruff check .                                   # errors only: undefined names, unused imports
PYTHONHASHSEED=0 python -m pytest -m "not slow"  # about 5 minutes
mkdocs build --strict                          # documentation, fails on broken links
```

- `PYTHONHASHSEED=0` makes DMPV deterministic; several tests compare exact
  interaction counts.
- `-m "not slow"` skips the tests that take several minutes (one example).
  CI runs them weekly and on demand; run them with `python -m pytest`.
- The tests in `experiments/aaai27/tests` check the paper's figures and numbers
  against the shipped logs.
- Lint checks errors only. The algorithm cores, baselines and paper scripts
  keep the AAAI-27 code style.

## Changing an algorithm

The AAAI-27 numbers are the safety net. After a change to `algorithms/`,
rerun the regression sample (121 tasks, about 30 minutes) and compare it with
the paper, as described in the [regression checks](regression.md). DMPV must
match exactly; DH-A\* in outcome, stop reason and optimal cost.

## Releasing

1. Update the version in `pyproject.toml` and `src/ascal_guided_planning/__init__.py`,
   and in `CITATION.cff`.
2. In `CHANGELOG.md`, replace `unreleased` with the date.
3. Commit, then tag the commit (`git tag v2.0.0`) and push the tag
   (`git push origin v2.0.0`).
4. Build the packages: `python -m build` (or `uv build`), giving a `.tar.gz`
   and a `.whl` in `dist/`. Uploading them to PyPI (`twine upload dist/*`) is
   optional.
