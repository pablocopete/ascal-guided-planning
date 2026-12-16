# Phase 5: usable library and documentation

Phase 5 turned the moved algorithms into a library that newcomers can use:
documentation, examples, a command line, and the API additions those needed.
The defaults of every option are unchanged, so the paper presets behave as in
Phase 4 (checked below).

## What was added

- **`solve(domain, problem, algorithm, preset, ...)`** and `make_algorithm`: one
  call for PDDL tasks.
- **Command line** `ascal-guided-planning` (`solve`, `options`).
- **Learner reuse**: `ASCALLearner.for_task(task)` copies what was learned to
  another problem of the same domain; both algorithms accept a `learner`
  argument (DMPV did not before) and copy a learner built for another problem
  automatically.
- **`Result` helpers**: `summary()`, `to_dict()`, `save_plan()`,
  `save_model()`; `repr` no longer prints the run's statistics and log.
- **`ascal_guided_planning.io`**: plan files (PDDL plan format) and learned
  models as PDDL domains.
- **`TaskSignature.from_pddl_text`**: a task from PDDL strings.
- **Custom heuristics** for DH-A\* (`heuristics.Heuristic`), with
  admissibility declared by the heuristic and used for pruning and optimality
  claims.
- **Other planners** for DMPV (`planner_engine`, any installed Unified Planning
  engine), checked before the run against the features learned models use.
- **Packaging**: the dependencies DH-A\* imports (`pyperplan`, `up-pyperplan`)
  are now declared; planning dependencies pinned to the versions behind the
  paper; `matplotlib` moved to the `[experiments]` extra; current license
  metadata format.
- **Documentation site** (MkDocs), five runnable **examples**, new README.

## Bugs found and fixed

| Problem | Fix |
|---|---|
| `ASCALLearner.converged()` and `version_space_size()` raised `TypeError` (ascal exposes them as properties) | read the properties |
| DMPV reported `proved_unsolvable=True` when the *last configured tier* had no plan, even if that tier was not `complete` | claimed only when the last tier is `complete` |
| `DHAStarConfig.sound_planner` accepted any engine, but the suffix searches pass Fast Downward search strings, so other engines failed silently on every attempt | only `"fast-downward"` accepted |
| `pip install` would not install `pyperplan`/`up-pyperplan`, so DH-A\* failed at import | declared in `pyproject.toml` (and `up-pyperplan` added to `environment.yml`) |
| docstrings: DH-A\* heuristic list incomplete (`landmark` missing), `plan_source` values for DH-A\* wrong | corrected |

## Checks

| Check | Result |
|---|---|
| Test suite (`PYTHONHASHSEED=0 python -m pytest`) | all pass, including every example, the CLI, and doc/code consistency tests |
| Clean install: `pip install .` in a fresh virtual environment, then the CLI and examples 01, 02, 03, 05 | same results as in the development environment |
| Documentation: `mkdocs build --strict` | no warnings |
| Paper presets on the 121-task regression sample (run3, [`compare_rows.py`](../regression/phase4_aaai27.md)) | every coverage and cost value of the paper reproduced; DMPV identical to run1 on all 57 tasks, interactions included; DH-A\* identical in outcome and stop reason on 64 of 64 |
| DMPV only acts on the current state or resets to the initial state ([`dmpv_reset_check.py`](../regression/phase4_aaai27.md)) | 16 runs, 8 domains, both presets: no other state; also a unit test |
| PDDL simulator and a hand-written Python environment for the same task | identical plans and interaction counts (unit test) |

Two observations made during these checks are documented for users:

- `Result.interactions` counts actions *attempted* (the paper's measure). DMPV
  reuses the answer when an attempt exactly repeats the previous one, so a
  user environment can be called slightly fewer times (once in 16 runs: 4
  calls for 5 interactions). DH-A\* calls the environment for every counted
  interaction.
- With `DHAStar.satisficing()`, the plan cost can depend on when the parallel
  sound-model plans arrive. In run3, blocks `problem-16` returned cost 30
  (two sound-model plans arrived before the search reached the goal); the
  paper and run1/run2 returned 32. The search itself was identical (9,400
  interactions, same stop). Optimal costs are not affected.
