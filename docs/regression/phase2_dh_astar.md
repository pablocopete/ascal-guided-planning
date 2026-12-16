# Phase 2 regression: DH-A* library vs AAAI-27 archive

Date: 2026-12-12. Sample: 64 instances (4 per domain x 2 presets, spread over archive run times < 300 s), chosen by `pick_sample.py` from the archive logs. Each run: `PYTHONHASHSEED=0`, 8 GiB `RLIMIT_AS`, 900 s limit, 4 parallel jobs. `paper` = the archived AAAI-27 logs (now `experiments/aaai27/results/dh_astar_{opt,sat}`); `archiveN` = the archive code rerun; `libN` = the library (`DHAStar.optimal()` / `.satisficing()`).

Fields that must match: outcome, stop (guarantees), cost, replay_ok (plan valid in the environment). Interactions (`probes`), expansions, plan and plan source vary run to run because the sound-model planner runs in parallel with the search; the archive varies the same way against itself.

```
paper vs archive1: 64 compared, missing 0 []
  same outcome         64/64
  same stop            64/64
  same cost            64/64
  same plan            58/64
  same probes          53/64
  same exp             53/64
  same sources         55/64
  same first_inc_cost  59/64
  same replay_ok       64/64
  wall ratio archive1/paper: median 1.06  min 0.68  max 3.91
```
```
archive1 vs archive2: 64 compared, missing 0 []
  same outcome         64/64
  same stop            64/64
  same cost            64/64
  same plan            59/64
  same probes          56/64
  same exp             56/64
  same sources         57/64
  same first_inc_cost  62/64
  same replay_ok       64/64
  wall ratio archive2/archive1: median 0.99  min 0.68  max 1.24
```
```
archive1 vs lib1: 63 compared, missing 1 ['sat/satellite/problem-00']
  same outcome         63/63
  same stop            63/63
  same cost            63/63
  same plan            57/63
  same probes          56/63
  same exp             56/63
  same sources         54/63
  same first_inc_cost  60/63
  same replay_ok       63/63
  wall ratio lib1/archive1: median 0.99  min 0.69  max 2.70
```
```
archive2 vs lib2: 64 compared, missing 0 []
  same outcome         64/64
  same stop            64/64
  same cost            64/64
  same plan            60/64
  same probes          57/64
  same exp             57/64
  same sources         56/64
  same first_inc_cost  60/64
  same replay_ok       64/64
  wall ratio lib2/archive2: median 0.99  min 0.71  max 2.76
```
```
lib1 vs lib2: 63 compared, missing 1 ['sat/satellite/problem-00']
  same outcome         63/63
  same stop            63/63
  same cost            63/63
  same plan            60/63
  same probes          55/63
  same exp             55/63
  same sources         59/63
  same first_inc_cost  62/63
  same replay_ok       63/63
  wall ratio lib2/lib1: median 0.99  min 0.57  max 1.28
```
```
paper vs lib2: 64 compared, missing 0 []
  same outcome         64/64
  same stop            64/64
  same cost            64/64
  same plan            61/64
  same probes          53/64
  same exp             53/64
  same sources         59/64
  same first_inc_cost  61/64
  same replay_ok       64/64
  wall ratio lib2/paper: median 1.02  min 0.67  max 4.03
```

Notes:
- lib1 sat/satellite/problem-00 crashed once: a Unified Planning name-mapping race inside the background sound-model planner thread (`UPException: The name star2 does not correspond to any item`). The same code path exists in the archive; 5 more runs of the archive and 5 of the library on this instance all completed. Library fix: a failed background planner call is now recorded as an `error` attempt and the search continues (sound-model plans are optional incumbents). 0 such errors in lib2.
- floortile reruns (archive and library alike) are 3-4x slower than the paper logs with identical interactions and expansions: machine load, not code.
- Small instances can take a few extra seconds when a background sound-model planner call is still running at the goal (shutdown waits for it). Same behaviour in the archive (in-process archive run: 3.9 s once, 1.4 s once on sat blocks problem-00). Possible later improvement: stop that optional call at the goal.

## Rerunning

From any empty folder (the pass folders are written to the current directory, or
to `$REGRESSION_OUT`). Archive mode runs the original AAAI-27 scripts, which are
not part of the library: set `ARCHIVE_ROOT` to a copy of the AAAI-27 release
(for example a checkout of its git tag).

```
export ARCHIVE_ROOT=/path/to/ascal-guided-planning-aaai27
python <repo>/docs/regression/phase2_scripts/drive.py archive archive1
python <repo>/docs/regression/phase2_scripts/drive.py lib lib1
python <repo>/docs/regression/phase2_scripts/compare.py paper archive1
python <repo>/docs/regression/phase2_scripts/compare.py archive1 lib1
```

`paper` reads the published logs in `experiments/aaai27/results/`.
`pick_sample.py` regenerates `sample.json` from them (byte-identical).
`SAMPLE=<file.json>` runs `drive.py` on a subset. Each pass takes 15-30 minutes.
