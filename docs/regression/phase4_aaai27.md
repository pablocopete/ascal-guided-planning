# Phase 4 regression: `experiments/aaai27/` on top of the library

Date: 2026-12-13. Phase 4 moved the paper experiments to `experiments/aaai27/`
and replaced the archive CLIs with one runner, `experiments/aaai27/run.py`, that
calls the library (`DHAStar.optimal()` / `.satisficing()`,
`DMPV.optimal()` / `.satisficing()`) and writes logs in the AAAI-27 format.
This check asks whether the paper's figures and tables would come out the same
if the paper's logs were replaced by `run.py` logs.

## What was checked

1. **Shipped results are unchanged by the move.** The 2346 moved log/result
   files are byte-identical (sha256) to before. `make_figures.py` (with
   `SOURCE_DATE_EPOCH=0`) produces 20 files byte-identical to the pre-move
   figures, and the shipped PNGs are byte-identical; `paper_numbers.py` prints
   the same output.
2. **`run.py` reproduces the paper.** The Phase 2 (64 DH-A\*) and Phase 3
   (57 DMPV) samples were rerun with `run.py` (`PYTHONHASHSEED=0`, 8 GiB, 900 s,
   4 jobs; `drive.py`). Both the paper logs and the `run.py` logs were then
   parsed with `make_figures.py`'s own loaders (`parse_dh_log`,
   `load_dmvp_logs`), so the comparison is on exactly the rows the figures and
   table are built from (`compare_rows.py`). `run1` ran before the learner-API
   change below, `run2` after it.
3. **Sidecar files.** In `run2`, every DH-A\* log has its `.plan.json` and an
   `# end_utc` line (64/64), every DMPV log has `.plan` and `.vshist.jsonl`
   (57/57), and every DMPV plan replays valid in the environment (57/57).

## Result (paper vs `run.py`, as read by `make_figures.py`)

| Arm | n | solved | plan cost | first cost | interactions |
|---|---|---|---|---|---|
| DH-A\*-opt | 32 | 32/32 | 32/32 | 29/32 (run1 28) | 24/32 |
| DH-A\*-sat | 32 | 32/32 | 32/32 | 31/32 (run1 30) | 29/32 |
| DMPV-opt | 28 | 28/28 | 28/28 | 28/28 | 23/28 |
| DMPV-sat | 29 | 29/29 | 29/29 | 29/29 | 29/29 |

Every coverage and cost value used by the paper matches in both runs.

- **DMPV** interaction differences are the same 5 instances as in Phase 3
  (floortile instance-2/3/4, satellite problem-03/17, DMPV-opt): those paper
  logs were produced with the earlier certify engine; the archive code at the
  release and the library agree with each other on them
  (`phase3_dmpv.md`). `run1` and `run2` are identical on every DMPV instance.
- **DH-A\*** interactions and first-incumbent cost vary from run to run because
  the sound-model suffix planner runs in parallel with the search (see
  `phase2_dh_astar.md`; the archive varies the same way against itself).
  `run1` vs `run2`: outcome, stop reason and cost identical on 64/64, interactions
  identical on 56/64. The largest difference against the paper is satellite
  problem-04 DH-A\*-opt (71 728 paper, 88 088 / 88 008 run1 / run2), same
  outcome and cost.

## Changes made in Phase 4 (besides the move)

- `run.py` (new) and `run_arm.sh` (now calls `run.py` for the DH-A\* and DMPV
  arms; the memory limit is set by `run.py` with `RLIMIT_AS`).
- The library's DH-A\* and DMPV write the AAAI-27 log format themselves
  (`DHAStar.solve(log_file=...)`, DMPV's core writes its log and sidecars).
- `post_run_checks` option on both algorithms (default on, as in the paper):
  turns off the post-run replay/soundness checks, so that `interactions` counts
  only the learning-and-planning loop.
- Learner API (between `run1` and `run2`):
  `ASCALLearner.complete_model()` is now ascal's full version space
  (transition-complete), and the compact model DH-A\* plans with is
  `ASCALLearner.upper_border()` (ascal's `upper_border_single`, which the
  AAAI-27 `LearnerModule.complete_model()` returned). DMPV's tiers are
  unchanged (its core already called ascal directly). `Result` now holds the
  final `learner`; `result.sound_model()` / `result.complete_model()` build the
  models on request.
- The AAAI-27 `LearnerModule` the equivalence tests compare against is now
  `tests/aaai27_reference.py` (copied verbatim from the archive), since the
  archive scripts are no longer in the repository.

Tests: 83 pass (`python -m pytest`), including the smoke tests in
`experiments/aaai27/tests`. The frozen archive was checked unchanged afterwards
(sha256, 3591 files).

## Rerunning

From the repository root, with the `ascal_env` environment:

```bash
PYTHONHASHSEED=0 python docs/regression/phase4_scripts/drive.py run1    # ~27 min, 4 jobs
python docs/regression/phase4_scripts/compare_rows.py run1
```

Outputs go to `$REGRESSION_OUT` (default `.regression/phase4/`, git-ignored).
`run1_compare.txt` and `run2_compare.txt` are the outputs of the two runs above.
