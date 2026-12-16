# NOAM baseline

Runs **NOAM** (numeric online action-model learning, SPL-BGU) on the `benchmarks/`
suite from an **unmodified upstream clone**; everything here is wrapper code we own.

## Upstream revision

NOAM is **not vendored** in this artifact. Clone it and point the wrapper at it:

```bash
git clone https://github.com/SPL-BGU/numeric-online-action-model-learning
cd numeric-online-action-model-learning
git checkout 3c32db3          # the revision used for the reported results
export NOAM_ROOT=$PWD
conda env create -f /path/to/artifact/baselines/noam/noam_env.yml && conda activate noam_env
```

Full hash `3c32db37ed748752a8092bada43f4e2c6d64c1a0`, dated 2026-03-22. The clone
used to produce these results was verified byte-clean against that commit — no
local modifications of any kind.
Two protocols, selected with `--protocol`:

| | `cascade-loop` (**default**) | `learn-then-plan` |
|---|---|---|
| Shape | interleaved — outer loop over NOAM's own cascade | one episode, then a post-hoc replan |
| Comparable to | DMPV (Algorithms 1–2; `src/ascal_guided_planning/algorithms/dmpv/`) | `baselines/olam_plus/` |
| `solved` | NOAM reached the GT goal itself | a GT-valid optimal plan on the final safe model |

`cascade-loop` is the protocol behind the reported NOAM numbers; the rationale is
in "Why the outer loop exists" below. Both protocols share the CSV schema, GT
validation, and the single-task / `--max-jobs` batch interface.

## Why the outer loop exists

NOAM's `try_to_solve_problem` is a three-tier cascade: **safe** (sound) model → FD →
execute on GT; else **optimistic** (permissive) model → FD → execute on GT; else
**explore** to refine both. Upstream runs that cascade **once per episode**, and when
it falls through to exploration `_explore_and_terminate_episode` ends the episode
**without re-planning** — the model those thousands of probes just built is never
handed to a planner. That is deliberate: NOAM is written for a **curriculum**, where
episode *N+1* opens its safe-model attempt with everything learned in 1..*N*.

Run per-instance, every task therefore gets NOAM's **episode-1 worst case**, whose safe
model is unsolvable *by construction* (at t=0 `must_be_effects = ∅`, so every action
changes nothing). That is why NOAM self-solved only **26/80** while the old CSV
reported 77/80 — the gap was entirely our post-hoc replan doing the re-plan NOAM
itself never performs.

`cascade-loop` supplies the missing loop: one persistent learner, cascade re-run each
iteration against everything learned so far, until the goal is reached on GT or the
budget is spent. Restart semantics already match DMVP (`--carry-state` is off by
default there; NOAM re-derives the initial state from the PDDL every call), and
NOAM's per-episode failure counter resets per iteration, so looping is safe.

Interactions = **GT action executions** (the locked baseline unit), counted by
wrapping `IPCAgent.observe`, NOAM's single action-execution choke point. NOAM's
*internal* planning also goes through Fast Downward (`up_fd_solver.py`), so **no
Metric-FF / ENHSP** is required.

## Setup

```bash
# 1. Conda env (NOAM deps + UP + Fast Downward; no external solver needed)
conda env create -f ../noam_env.yml
conda activate noam_env

# 2. NOAM source (run-from-source; not a pip package)
git clone https://github.com/SPL-BGU/numeric-online-action-model-learning ~/noam
```

## Run

Batch (local, 4 parallel jobs), default protocol:

```bash
python scripts/run_noam_baseline.py \
    --noam-root ~/noam \
    --domains-root ../../benchmarks --domains blocks driverlog miconic satellite \
    --max-jobs 4 --log-dir noam_results/logs --out-csv noam_cascade_loop_summary.csv
```

Single task (one Slurm array element → one JSON, aggregate later):

```bash
python scripts/run_noam_baseline.py --noam-root ~/noam --domains-root ../../benchmarks \
    --task-domain satellite --task-problem problems/problem-00.pddl \
    --out-json results/satellite/problem-00.json --skip-if-done
```

Old protocol, for the pre-2026-07-21 comparison:

```bash
python scripts/run_noam_baseline.py --noam-root ~/noam --protocol learn-then-plan \
    --domains-root ../../benchmarks --domains blocks driverlog miconic satellite \
    --max-steps 500 --max-jobs 4 --out-csv noam_baseline_summary.csv
```

`--noam-root` may be replaced by the `NOAM_ROOT` env var.

## Key flags

| Flag | Meaning |
|------|---------|
| `--protocol` | `cascade-loop` (default) or `learn-then-plan`. |
| `--episode-steps` | *cascade-loop:* **successful** exploration steps per **outer iteration** (default 100 = NOAM's own per-episode default). |
| `--max-outer` | *cascade-loop:* outer iteration cap (default 500, DMVP parity). |
| `--time-limit` | *cascade-loop:* wall budget (s) for the loop (default 3600, DMVP parity). Checked per iteration **and** enforced at the GT choke point, so it stops mid-episode. |
| `--max-interactions` | Hard cap on GT action attempts. Off by default (DMVP is time-bound only). |
| `--max-failed-steps` | Override NOAM's hardcoded `MAX_FAILED_STEPS_PER_EPISODE = 50000`. Under the loop that cap is **per iteration**, so it multiplies. |
| `--internal-planner-timeout` | Cap NOAM's hardcoded `PROBLEM_SOLVING_TIMEOUT = 300` (OLAM's internal planner runs at 30 s). |
| `--log-dir` | *cascade-loop:* write `<domain>/<problem>.log` in the **same log format the DMVP driver emits**, so one parser reads both systems' logs. |
| `--max-steps` | *learn-then-plan:* the single episode's successful-step budget. |
| `--opt-planner-timeout` | Timeout (s) for the `fast-downward-opt` plan on the learned safe model. |
| `--max-jobs` | Parallel tasks (fresh process each; each spawns Fast Downward — size to cores/RAM). |
| `--instances-per-domain` | Cap instances (smoke tests). |

The upstream-constant overrides (`--max-failed-steps`, `--internal-planner-timeout`)
are applied **process-locally**, in our own wrapper code and solver adapter. The NOAM
clone is never edited.

## Output columns

`domain, problem, protocol, solved, solved_via, stop_reason, outer_iterations,
interactions, interactions_failed, learning_time_sec, planning_time_sec,
total_time_sec, learned_operators, n_operators, all_actions_exercised,
safe_solve_calls, safe_solved, optimistic_solve_calls, optimistic_solved,
plan_length, plan_cost, gt_valid, post_plan_found, post_goal_on_gt, post_plan_cost,
complete, error, noam_goal_reached`.

- **`solved_via`** — `safe` / `optimistic` (a planned model solved it) or `explore`
  (exploration stumbled onto the goal). NOAM's own criterion counts all three; filter
  on this column for a plan-only comparison. In the pilot, `explore` wins were common
  on precondition-light domains (miconic, some driverlog) — the same effect that gave
  miconic 20/20 under the old protocol.
- **`plan_cost` vs `post_plan_cost`** — `plan_cost` is the plan NOAM **executed on GT**
  (satisficing, and `None` when `solved_via=explore`, since there was no plan);
  `post_plan_cost` is the post-loop **optimal** replan's cost. Never mix them in one
  column: they come from different planners under different protocols.
- **`all_actions_exercised`** — renamed from `converged`, which it never meant: it is
  *"every operator executed successfully ≥ 1 time"*, not model convergence. It read
  `True` on 79/80 rows including instances whose safe model provably could not reach
  the goal. OLAM's `converged` column *does* mean convergence; do not join the two.
- **`post_plan_found` / `post_goal_on_gt`** — the post-loop safe-model replan. Under
  `cascade-loop` this is a **diagnostic**, mirroring DMVP's own `[sound model post-loop]`
  line, and is *not* the coverage number. Under `learn-then-plan` it *is* the criterion.

## Notes / caveats

- **FD-stack parity:** `noam_env.yml` pins `up-fast-downward==0.5.2`, the same
  Fast Downward build `environment.yml` pins for the ASCAL arms, so every system is
  scored against one planner binary. An earlier `0.2.3` pin here meant NOAM was
  timed against a different build; all reported NOAM results postdate the fix.
- **Name normalization**: some benchmark files (blocks, miconic) have a mangled
  `(:domain …)` that disagrees with the domain file; `pddl_plus_parser` is strict, so
  the runner rewrites both to a canonical matching name (semantics-preserving) in a
  per-task temp dir. Originals are untouched.
- **Per-instance, not curriculum**: both protocols run each instance independently
  from `s0` (matching OLAM and DMVP). `cascade-loop` recovers within an instance what
  the curriculum would have carried across instances; it does not make the run a
  curriculum.
- **Memory**: the loop calls `EpisodeInfoRecord.clear_trajectory()` each iteration,
  mirroring upstream's own curriculum loop. Without it the recorder's trace
  accumulates across every iteration and dominates memory on exploration-heavy domains.
