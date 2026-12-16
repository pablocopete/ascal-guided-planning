# Phase 3 regression: DMPV library vs AAAI-27 archive

Date: 2026-12-12. Sample: 57 instances (28 DMPV-opt, 29 DMPV-sat): 4 per domain
and preset among the runs the paper solved in under 300 s, spread over run
times, chosen by `pick_sample.py` from the archive logs. gold-miner has only 1
such run (DMPV-sat) and none for DMPV-opt; see the extra checks below. Each run: `PYTHONHASHSEED=0`, 8 GiB
`RLIMIT_AS`, 900 s limit, 4 parallel jobs, `--track-version-space` (as in the
paper), and `--certify-search-time-limit 900` exactly where the paper log has it.

- `paper` = the archived AAAI-27 logs (then `experiments/DMVP/results/dmpv_{opt,sat}`,
  now `experiments/aaai27/results/dmpv_{opt,sat}`).
- `archiveN` = the archive CLI (`experiments/DMVP/scripts/loop_ascal_cascade.py` of the
  AAAI-27 release)
  rerun with each log's own `# argv`.
- `libN` = the library (`DMPV.optimal()` / `DMPV.satisficing()`), writing an
  AAAI-27-format log. `lib1`, `lib2` ran the code before the Phase 3 clean-up
  below, `lib3` the final code.

Fields that must match ("hard"): stop reason, goal reached, plan valid on replay,
and plan length for DMPV-opt (optimal cost). Also compared: plan length (sat),
plan source (tier), outer iterations, interactions (`gt_action_attempts`).

## Result

**The library is identical to the archive on every field for 57/57 instances,
including interaction counts and iterations** (`archive1 vs lib1`,
`archive2 vs lib2`, `archive1 vs lib3`). The archive and the library are both
deterministic on this sample (`archive1 vs archive2`, `lib1 vs lib2`,
`lib2 vs lib3`: 57/57 on every field).

Against the paper logs, all hard fields match 57/57. Interactions match on 52/57
and iterations on 55/57; the archive rerun shows exactly the same 5 differences,
so they are not caused by the library:

| instance (DMPV-opt) | interactions paper → today | iterations paper → today | plan length |
|---|---|---|---|
| floortile instance-2 | 112 → 126 | 63 → 69 | 4 = 4 |
| floortile instance-3 | 178 → 153 | 79 → 74 | 6 = 6 |
| floortile instance-4 | 244 → 238 | 81 = 81 | 8 = 8 |
| satellite problem-03 | 320 → 324 | 86 = 86 | 12 = 12 |
| satellite problem-17 | 237 → 235 | 100 = 100 | 12 = 12 |

Cause: all five are among the 143 DMPV-opt paper runs made on 2026-07-26, before
the certification stage was changed (2026-07-27) from the `fast-downward-opt`
engine to A\* + LM-cut through the `fast-downward` engine with an h^max fallback
(the released code; the paper logs without `certify_search_chain` in
`[planner_config_certify]` are the earlier ones). Both are optimal A\* with LM-cut,
so plan costs are identical, but they can return a different optimal plan among
ties, which changes what is learned afterwards. 19 of the 24 sampled runs from
that period still match exactly; all 29 DMPV-sat runs and all 4 later DMPV-opt
runs match exactly. The archive README describes this as "interaction counts vary
by about ±10%; coverage and plan length are stable"; the observed differences are
-14% to +12.5%.

Wall time: library/archive median 0.98-0.99. Today's runs are about 7-9% slower
than the paper logs at the median (machine load).

## Changes made in Phase 3 (after `lib1`/`lib2`; `lib3` confirms them)

- `Result.interactions` is now the count printed in `[interactions]` (the paper's
  number). It used to include the actions executed by the post-run diagnostic.
- New option `post_run_checks` (DMPV and DH-A\*, default on as in the paper): the
  final plan replay and DMPV's final sound-model run execute extra actions in the
  environment; they can be switched off for systems where actions are expensive.
  Tests check that, with it off, `Result.interactions` equals the number of
  `Environment.apply` calls exactly (both algorithms).
  *Correction (Phase 5):* this holds on the tested tasks, but not always for
  DMPV: when an attempt exactly repeats the previous one, DMPV reuses the
  answer, so `apply` can be called fewer times than `interactions` (once in 16
  checked runs). See the FAQ.
- Removed `certify_planner`: the archive only logs `--fd-mode-certify`;
  certification always uses LM-cut, then h^max. `relaxed-optimal` (never used in
  a paper run) is not exposed.
- DMPV-opt that stops before certifying now returns the plan found while
  exploring (`solved=True, optimal=False`). The paper's DMPV-opt coverage counts
  only certified runs, i.e. `optimal=True` (see [DMPV](../algorithms/dmpv.md)).
- Configuration values are validated when the configuration is created.

## Extra checks outside the sample (paths the sample does not reach)

The sample contains only runs the paper solved in under 300 s. Two more checks,
archive CLI vs library, DMPV-opt, `PYTHONHASHSEED=0`:

- **Time limit before any plan** (gold-miner instance-1 and instance-2, every
  paper DMPV-opt gold-miner run timed out; 120 s limit): both stop with
  `timeout, goal_reached=False`; instance-2 gives 74 interactions in both
  (iteration counts near a time limit depend on speed: 60/60 and 56 vs 55).
- **Time limit during certification** (floortile instance-6, which in the paper
  reached the goal while exploring at about 29 s and then timed out certifying;
  60 s limit; both runs end after about 250 s, because the limit is checked
  between iterations and one certification call takes over 200 s): archive and library both switch to
  certification at iteration 58, stop with `timeout` after 60 iterations and 170
  interactions (the paper log also shows 170 at iteration 60). The archive logs
  a valid 12-step `[feasible_validation]` plan from the border tier; the library
  returns `solved=True, optimal=False, plan_source="border"`, cost 12, and the
  plan reaches the goal when replayed in the environment.

## Comparison output

```
paper vs archive1: 57 compared, missing 0 []
  same stop     57/57
  same goal     57/57
  same valid    57/57
  same length   57/57
  same source   57/57
  same iters    55/57
  same probes   52/57
  wall ratio archive1/paper: median 1.09  p10 0.98  p90 1.43
  interactions ratio archive1/paper: median 1.00  p10 1.00  p90 1.00
```
```
archive1 vs archive2: 57 compared, missing 0 []
  same stop     57/57
  same goal     57/57
  same valid    57/57
  same length   57/57
  same source   57/57
  same iters    57/57
  same probes   57/57
  wall ratio archive2/archive1: median 1.00  p10 0.95  p90 1.02
  interactions ratio archive2/archive1: median 1.00  p10 1.00  p90 1.00
```
```
archive1 vs lib1: 57 compared, missing 0 []
  same stop     57/57
  same goal     57/57
  same valid    57/57
  same length   57/57
  same source   57/57
  same iters    57/57
  same probes   57/57
  wall ratio lib1/archive1: median 0.97  p10 0.69  p90 0.99
  interactions ratio lib1/archive1: median 1.00  p10 1.00  p90 1.00
```
```
archive2 vs lib2: 57 compared, missing 0 []
  same stop     57/57
  same goal     57/57
  same valid    57/57
  same length   57/57
  same source   57/57
  same iters    57/57
  same probes   57/57
  wall ratio lib2/archive2: median 0.98  p10 0.71  p90 1.00
  interactions ratio lib2/archive2: median 1.00  p10 1.00  p90 1.00
```
```
lib1 vs lib2: 57 compared, missing 0 []
  same stop     57/57
  same goal     57/57
  same valid    57/57
  same length   57/57
  same source   57/57
  same iters    57/57
  same probes   57/57
  wall ratio lib2/lib1: median 1.02  p10 1.01  p90 1.03
  interactions ratio lib2/lib1: median 1.00  p10 1.00  p90 1.00
```
```
archive1 vs lib3: 57 compared, missing 0 []
  same stop     57/57
  same goal     57/57
  same valid    57/57
  same length   57/57
  same source   57/57
  same iters    57/57
  same probes   57/57
  wall ratio lib3/archive1: median 0.98  p10 0.70  p90 1.02
  interactions ratio lib3/archive1: median 1.00  p10 1.00  p90 1.00
```
```
paper vs lib3: 57 compared, missing 0 []
  same stop     57/57
  same goal     57/57
  same valid    57/57
  same length   57/57
  same source   57/57
  same iters    55/57
  same probes   52/57
  wall ratio lib3/paper: median 1.07  p10 0.88  p90 1.10
  interactions ratio lib3/paper: median 1.00  p10 1.00  p90 1.00
```

## Rerunning

From any empty folder (the pass folders are written to the current directory, or
to `$REGRESSION_OUT`). Archive mode runs the original AAAI-27 scripts, which are
not part of the library: set `ARCHIVE_ROOT` to a copy of the AAAI-27 release
(for example a checkout of its git tag).

```
export ARCHIVE_ROOT=/path/to/ascal-guided-planning-aaai27
python <repo>/docs/regression/phase3_scripts/drive.py archive archive1
python <repo>/docs/regression/phase3_scripts/drive.py lib lib1
python <repo>/docs/regression/phase3_scripts/compare.py paper archive1
python <repo>/docs/regression/phase3_scripts/compare.py archive1 lib1
```

`paper` reads the published logs in `experiments/aaai27/results/`.
`pick_sample.py` regenerates `sample.json` from them (byte-identical).
`SAMPLE=<file.json>` runs `drive.py` on a subset. Each pass takes 10-20 minutes.
