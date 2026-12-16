# Changelog

All notable changes to this project are listed here. Versions follow
[semantic versioning](https://semver.org): after 2.0.0, a release that changes
existing behaviour or removes something increases the first number.

## [2.0.0] - 2026-12-16

The AAAI-27 code becomes an installable library, `ascal_guided_planning`.
With the paper presets it reproduces every coverage and cost value of the
paper (see the [regression reports](https://pablocopete.github.io/ascal-guided-planning/development/regression/)).

### Added

- Python package `ascal-guided-planning` (`pip install .`), Python 3.11-3.13.
- `DMPV` and `DHAStar` classes with `satisficing()` and `optimal()` presets
  (the paper's configurations) and documented configuration objects.
- Learning on any system, not only PDDL: implement `Environment` (initial
  state, goal test, `apply`). `PDDLEnvironment` simulates a PDDL task.
- `ASCALLearner`: the learner as an object, with the sound, upper-border and
  complete models. `for_task` reuses what was learned on another problem of the
  same domain; both algorithms accept a `learner`.
- `Result`: plan, guarantees (`solved`, `optimal`, `proved_unsolvable`),
  interactions, `summary()`, `to_dict()`, `save_plan()`, `save_model()`.
- `solve(domain, problem, ...)` for PDDL files, and the command-line tool
  `ascal-guided-planning` (`solve`, `options`).
- Custom heuristics for DH-A\* (`heuristics.Heuristic`) and other Unified
  Planning engines for DMPV (`planner_engine`).
- Option `post_run_checks` (both algorithms, on by default as in the paper):
  switch off the extra actions of the final checks on systems where actions
  are expensive.
- Documentation website, five runnable examples, test suite, continuous
  integration (tests on three Python versions, linting, documentation build).

### Changed

- The paper's experiments live in `experiments/aaai27/` and run on the library;
  figures and tables regenerate identically from the shipped logs.
- DMPV-opt that stops before certifying returns the plan found while exploring
  (`solved=True`, `optimal=False`). The paper's DMPV-opt coverage counts
  certified runs only (`optimal=True`).
- Options never used in a paper run are not exposed (for example DMPV's
  `relaxed-optimal` mode and `certify_planner`). DMPV's development options
  (`carry_state`, `ms_suffix`, `parallel`) are grouped under `experimental`.

### Fixed

- `environment.yml` of 1.0.0 lacks `up-pyperplan`, so DH-A\* fails at import in
  an environment built from it. Here it is listed in `environment.yml` and in
  the package dependencies.
- DH-A\*: a rare failure of the background sound-model planner (a Unified
  Planning name-lookup error, seen once) stopped the run; it is now recorded
  and the search continues.

### Known behaviour

- DH-A\* plans in the sound model in parallel with its search, so interaction
  counts vary slightly between runs, and with the satisficing preset so can
  the plan cost. Outcomes and optimal costs are stable. DMPV is deterministic
  with `PYTHONHASHSEED=0`.

## [1.0.0] - AAAI-27 release

The code, logs and figures of the AAAI-27 paper, as used for its results
(git tag `aaai27`).

## KEPS 2026

The workshop version (git tag `KEPS2026`).
