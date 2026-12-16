# AAAI-27 experiments

Logs, figure scripts and run scripts for the paper

> Pablo Copete, Diego Aineto, Eva Onaindia, Enrico Scala.
> *Planning while Learning with Anytime Sound and Complete Models.*
> Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27), 2027.

Everything needed to check or regenerate the paper's figures and numbers lives
here. The DH-A\* and DMPV arms now run through the `ascal_guided_planning`
library; the published logs were produced by the original AAAI-27 scripts,
which the library reproduces (see *Relation to the published code* below).

## Quick start

```bash
conda env create -f environment.yml && conda activate ascal_env
python -m pytest experiments/aaai27/tests -q                 # data inventory, < 1 s
python experiments/aaai27/figures/make_figures.py            # every figure, from the logs
python experiments/aaai27/figures/paper_numbers.py           # coverage table, sound-model numbers
bash experiments/aaai27/run_arm.sh --list                    # rerun any arm
```

## Layout

```
experiments/aaai27/
│   run.py                        one arm on one instance, through the library
│   run_arm.sh                    one arm on the whole suite (all 7 arms)
│   results/dh_astar_opt          DH-A*-opt logs (160)
│   results/dh_astar_sat          DH-A*-sat logs (160)
│   results/dmpv_opt              DMPV-opt logs (160)
│   results/dmpv_sat              DMPV-sat (LAMA) logs (160)
│   results/dmpv_sat_hff_submission   DMPV-sat with h_FF (see below)
│   figures/make_figures.py       regenerates every figure from the logs
│   figures/paper_numbers.py      prints the numbers quoted in the text
│   figures/*.pdf, *.png          the figures as produced by make_figures.py
│   tests/test_smoke.py           data inventory and runner settings
baselines/                        blind, OLAM⁺, NOAM: scripts and results (top level)
benchmarks/                       8 domains × 20 instances (top level)
```

`results/dmpv_sat_hff_submission` holds an earlier DMPV-sat run with the h_FF
planner. It is not plotted. It is used only for the sound-model lead times
(paper, *Sound model*): DMPV-opt explores with the same h_FF cascade, so up to
the iteration where `M_S` returns a plan both runs take the same steps, and the
lead can be read off the DMPV-opt log. `paper_numbers.py` computes it.

Instance filenames use two schemes: `problem-00..19` (blocks, driverlog,
miconic, satellite) and `instance-1..20` (floortile, gold-miner, n-puzzle,
sokoban). `run.py` accepts `problems/problem-00.pddl`, `problem-00.pddl` or
`problem-00`.

## Reproducing the results

### Figures and numbers (from the shipped logs, seconds)

The figures are a pure function of the shipped logs and the baseline summary
CSVs, so this step reproduces them exactly (byte-identical PNGs; set
`SOURCE_DATE_EPOCH` for byte-identical PDFs). The figure files in the paper are:

| Paper figure | File |
|---|---|
| Coverage over time, optimal | `fig_coverage_vs_time_optimal.pdf` |
| Interactions, optimal | `fig_interactions_optimal.pdf` |
| Coverage over time, satisficing | `fig_coverage_vs_time_satisficing.pdf` |
| Interactions, satisficing | `fig_interactions_satisficing.pdf` |
| Aggregate coverage over time | `fig_coverage_vs_time_aggregate.pdf` |

Each figure also has a `_wide` (two-column) variant. Satisficing figures time
DH-A\* at its first published plan and every other system at termination.
Interactions count every simulator call, failed ones included.

### Environments of the baselines

The library arms (DH-A\*, DMPV) and blind search run in the library's
environment (`environment.yml`). The two learning baselines need their own:

| | OLAM⁺ | NOAM |
|---|---|---|
| Upstream | `github.com/LamannaLeonardo/OLAM` | `github.com/SPL-BGU/numeric-online-action-model-learning` |
| Revision used | `1090938` (= `pip install olam==1.0.3`) | `3c32db3` (clone; not on PyPI) |
| Environment | `pip install olam==1.0.3` in a fresh Python 3.11 env | `baselines/noam/noam_env.yml`, `NOAM_ROOT=<clone>` |
| Details | `baselines/olam_plus/README.md` | `baselines/noam/README.md` |

Both upstream systems are used unmodified and are not included in this
repository; they keep their own licenses. Every arm pins
`unified-planning==1.3.0` and `up-fast-downward==0.5.2`, so all systems use the
same Fast Downward build.

### Rerunning the planners

One command per arm; arm names are the labels of the paper:

```bash
bash experiments/aaai27/run_arm.sh dh-astar-opt                    # all 8 domains
bash experiments/aaai27/run_arm.sh dmpv-sat miconic satellite      # a subset
DRY_RUN=1 bash experiments/aaai27/run_arm.sh blind                 # print the commands only
PYTHON=/path/to/olam_env/bin/python bash experiments/aaai27/run_arm.sh olam-plus
NOAM_ROOT=/path/to/noam PYTHON=/path/to/noam_env/bin/python bash experiments/aaai27/run_arm.sh noam
```

Overrides: `DOMAINS`, `JOBS` (default 4), `TIME_LIMIT` (3600), `MEM_GB` (8),
`RESULTS_ROOT`, `PYTHON`. Each arm writes to `experiments/aaai27/reruns/<arm>/`
by default. To plot your reruns of the DH-A\* and DMPV arms, point the figure
scripts at them (arms you did not rerun must be present too, e.g. copied from
`results/`):

```bash
RESULTS_DIR=experiments/aaai27/reruns FIG_DIR=/tmp/figs \
    python experiments/aaai27/figures/make_figures.py
```

A single run, for example to inspect one instance:

```bash
python experiments/aaai27/run.py dmpv-opt --domain blocks --problem problem-00 \
    --results-root /tmp/runs --time-limit 600
```

**Hash seed.** Interaction and iteration counts depend on Python's set
iteration order. All published runs used `PYTHONHASHSEED=0`, which `run_arm.sh`
sets; set it yourself before starting Python when you call `run.py` directly.

## Experimental setup

Every arm ran with **3,600 s and 8 GiB per instance**, 4 instances in parallel
(one exception, see *Notes on the logs*), on 8 domains × 20 instances. Memory is
capped as `RLIMIT_AS`. DMPV checks its time limit only between iterations, so
`run_arm.sh` also enforces it externally with `timeout`.

| Arm | Regime | Configuration |
|---|---|---|
| DH-A\*-opt | optimal | `DHAStar.optimal()`: A\* (`weight=1`), `heuristic="lmcut"`, incumbent pruning, sound-model suffix planning (`suffix_fail_backoff=3`) |
| DH-A\*-sat | satisficing | `DHAStar.satisficing()`: greedy best-first (`use_g_cost=False`), `heuristic="hff"`, no pruning, suffix planning (`suffix_fail_backoff=3`) |
| DMPV-opt | optimal | `DMPV.optimal(certify_time_limit="900")`: tiers border, complete; explore with h_FF, then certify with A\* + LM-cut |
| DMPV-sat | satisficing | `DMPV.satisficing()`: tiers sound, border, complete; LAMA (`lama-first`); stop at the first plan that reaches the goal |
| blind | optimal | `--attempt-mode count --max-expansions 0` |
| OLAM⁺ | satisficing | OLAM learning (seed 0, 20,000 steps), LAMA (`lama-first`) on the learned model, ≤ 5 restarts |
| NOAM | satisficing | `--protocol cascade-loop --episode-steps 100 --max-outer 500` |

The settings of `run.py` equal the `# config` (DH-A\*) and `# argv` (DMPV)
headers of all published logs; `tests/test_smoke.py` checks them. No
hyperparameter is tuned per domain or per instance: each arm uses one setting
for all 160 instances, which can be checked from the log headers:

```bash
grep -h '^# config:' experiments/aaai27/results/dh_astar_opt/*/*.log \
  | sed -E 's/"(domain|problem|domains_root|src|instance_layout|run_batch_subdir)": "[^"]*", //g' \
  | sort -u                     # one line for all 160 logs
```

The settings follow from the regime: `w = 1` and an admissible heuristic
(`lmcut`) for optimality; `g = 0` with `h_FF` for the greedy satisficing schema.
The remaining settings are operational bounds held fixed across domains:
`suffix_fail_backoff=3` (DH-A\*), a 900 s bound per certification search
(DMPV-opt), 20,000 steps (OLAM⁺), `--episode-steps 100 --max-outer 500` (NOAM).

### Coverage

Printed by `figures/paper_numbers.py` from the shipped logs:

```
domain         DMPV-sat  DH-A*-sat      OLAM+       NOAM  DH-A*-opt   DMPV-opt      blind
blocks               20         20         20         20         20         20          6
driverlog            20         20         20         20         20         20         20
miconic              20         20         20         20         20         20         20
satellite            20         20         20         20         20         20          0
floortile            20         20         20         20         13          5         13
gold-miner           16         20         20         19         20          0         20
n-puzzle             20         20         20         20         20         20         20
sokoban              13         20         20         20         20         12         20
TOTAL               149        160        160        159        153        117        119
```

A DMPV run counts as solved when its final log line says `goal_reached=True`.
For DMPV-opt this means certified optimal: 21 DMPV-opt runs found a plan while
exploring but did not certify it in time, and count as unsolved here (the
library reports them as `solved=True, optimal=False`; DMPV-opt coverage
corresponds to `Result.optimal`).

## Algorithm → code map

Files are under `src/ascal_guided_planning/`. Functions implementing an
operation of the pseudocode carry a `Paper:` line in their docstring:

```bash
grep -rn "Paper: Algorithm" src
```

### Algorithm 1: ASCAL-guided planning framework

| Pseudocode | Implementation |
|---|---|
| `Initialize ASCAL(F, A)` | `learning/ascal.py`: `ASCALLearner.__init__` (built from a `TaskSignature`, which has no action dynamics) |
| `Initialize Planner(F, A, s_I, G)` | `algorithms/dh_astar/_core.py`: `PlanningModule.__init__`, `init_from` |
| `(M_S, M_C) ← ASCAL.Models()` | `ASCALLearner.sound_model`; DH-A\* uses `ASCALLearner.upper_border` as `M_C` (see below) |
| `I ← Planner.Step(M_S, M_C)` | `PlanningModule.step` |
| `D ← Query(i)` | `_EnvSimulator.run_probes`, `_EnvSimulator.probe` → `Environment.apply` |
| `ASCAL.Update(D)` | `ASCALLearner.update_up` (`update` for atom transitions) |
| `Planner.Feedback(D)` | `PlanningModule.feedback_from_probes` |

The environment (`environment.py`: `Environment`, `PDDLEnvironment`) is the only
component that holds `M*`. The driver loop is `run_model_guided` (DH-A\*) and
`run_dmpv` (DMPV).

### Algorithm 3: DH-A\* (model-guided), `algorithms/dh_astar/_core.py`

| Pseudocode | Implementation |
|---|---|
| `s ← argmin_{s∈Q} g(s) + h_MC(s)` | `pop_best`, `f_score`, `_h_mc` |
| `if s ⊨ G: PublishPlan(π_s)` | `_EnvSimulator.is_goal`, `reconstruct_plan` |
| `π ← Plan(F, A, M_S, s, G)` | `submit_suffix_async`, `collect_suffix_result` |
| `PublishPlan(π_s · π)` | `_publish_incumbent` |
| `return {(s,⟨a⟩) : a ∈ Applicable(M_C, s)}` | `applicable_mc` |
| `g(s') ← g(s)+1; Q ← Q ∪ {s'}` | `relax_g`, called from `feedback_from_probes` |

DH-A\* needs `M_C` only for applicability and for the heuristic; successor
states always come from the environment. It therefore uses the compact upper
border (`ASCALLearner.upper_border`, ascal's `upper_border_single`: one action
per precondition hypothesis, so it is applicable wherever the true action may
be) instead of the full version space.

Both optimizations described under *Efficient Implementation* are present:

- **Lazy frontier reordering:** `_push_open` and `_peek_f_min` implement the
  pop-recompute-reinsert-until-stable loop, exploiting the fact that `h_MC` only
  increases.
- **Maximal model for `h_MC`:** `rebuild_heuristic` and `_build_h_mc_evaluator`
  compute the heuristic from the maximal-hypothesis export rather than the full
  complete model.

### Algorithm 2: DMPV (model-based), `algorithms/dmpv/_core.py`

| Pseudocode | Implementation |
|---|---|
| `π ← Plan(⟨F, A, M_S, s_I, G⟩)` | tier `sound`: `TierExporter`, `learner.sound_model()` |
| `π ← Plan(⟨F, A, M_C, s_I, G⟩)` | tier `complete`: `learner.complete_model()` (ascal's full version space) |
| `Feedback`: "π_c fully validated by D" | `rollout`; `replay_validate_plan` re-checks the final plan |
| `Solved ← true` / terminate | `terminate_on="first-goal"` (satisficing) or `"hybrid-optimal"` (optimal) |

The implementation runs a three-tier cascade, `sound → border → complete`
(`TIERS`). The middle `border` tier is the compact upper border
(`upper_border_single`). It is a speed optimization and is not
transition-complete, so it can miss a plan that exists. The paper's guarantees
are unaffected: every plan from any tier is executed in the environment before
it is published, and unsolvability is only concluded from the `complete` tier,
which is transition-complete. The `complete` tier is exported only when `sound`
and `border` are both unsolvable.

## Benchmark provenance

| Domain | Instances | Origin |
|---|---|---|
| floortile, gold-miner, n-puzzle, sokoban | `instance-1..20` | `problems/generate_instances.py` (deterministic, reproduces the files byte for byte) |
| driverlog | `problem-00..19` | `generate_light_problems.py` (deterministic, reproduces the files byte for byte) |
| blocks, miconic, satellite | `problem-00..19` | derived from the IPC domains of the same name |

The three IPC-derived suites keep their source identifier in the `(problem …)`
header (`bw_rand_8`, `mixed_f8_p4_u0_v0_…`, `strips_sat_x_1`). Within a domain
the 20 instances share one base configuration and vary in initial state and
goal. All eight domains were round-tripped through `unified_planning`, so the
PDDL is not byte-identical to any IPC file; the `domain.pddl` in each directory
is the ground truth the simulator executes. The four generated suites are
simplified versions of the domains they are named after; each generator's
docstring describes the construction.

## Runs, seeds and reproducibility

Every reported number comes from **one run per (arm, instance)**: 160 runs per
arm, no repetitions, no averaging, no error bars and no significance tests.

| Arm | Seeding | Rerun behaviour |
|---|---|---|
| DH-A\*-opt, DH-A\*-sat | no RNG | bit-reproducible search; the asynchronous `M_S` planner races it, so *which* plan is published first, and the interaction count, can vary, not the cost |
| blind | no RNG | bit-reproducible |
| DMPV-opt, DMPV-sat | `PYTHONHASHSEED=0`, `random.Random(0)` | reruns give identical interactions and iterations, except near a time limit; see below |
| OLAM⁺ | `PYTHONHASHSEED=0`, seed 0 | learning is bit-reproducible (same interactions on rerun) |
| NOAM | none upstream | coverage stable; individual runs vary (read at domain level) |

DMPV: in the 2026-12 regression checks (57 instances, 5 reruns) every rerun
matched every other on every field. Against the published logs, coverage, plan
length and plan source match on all 57, and interactions on 52. The other 5
are DMPV-opt runs made on 2026-07-26 with an earlier certification engine
(`fast-downward-opt`; later runs and this code use A\* + LM-cut through
`fast-downward` with an h^max fallback): the same optimal cost, but a different
choice among equally good plans changes what is learned next (−14% to +12.5%
interactions). The archive README attributed DMPV's variation to planner timing;
these checks did not confirm that. Details: `docs/regression/phase3_dmpv.md`.

## Notes on the logs

- **Paths.** Absolute paths in log headers are written as `<repo>`. The logs
  name the scripts of the AAAI-27 release that produced them (for example
  `experiments/DH_ASTAR/scripts/loop_mono_weighted.py`, or earlier locations such
  as `experiments/ModelBased/`). Those scripts are in the AAAI-27 release, not in
  the library; `run.py` reproduces their settings.
- **Folder names.** The DH-A\* logs were published as `results/h=lmcut__w=1`
  (now `dh_astar_opt`) and `results/h=hff__w=1__g=0` (now `dh_astar_sat`).
- **DMPV-sat flags.** The DMPV-sat logs record `--fd-mode` twice (`hff`, then
  `lama-first`); the last value wins, so these runs used `lama-first`.
- **Parallel jobs.** All runs used 4 parallel jobs except the 20 DMPV-sat runs
  in floortile, which ran while 6 jobs were active on the 24-thread machine.
- **DMPV-opt certification bound.** 17 of the 20 blocks runs were made with
  `--certify-search-time-limit 900`, the other 143 DMPV-opt runs without it.
  Without the bound, LM-cut's refusal of a task (`UNSUPPORTED_PROBLEM`) cannot be
  told apart from an unsolvable one. `run.py` applies the bound to every
  instance.

## Relation to the published code

The logs in `results/` were produced by the scripts of the AAAI-27 release
(git tag of that release). The library contains the same algorithms, moved
into `src/ascal_guided_planning/` with the regression checks in
`docs/regression/`: for 64 DH-A\* and 57 DMPV instances, rerunning the original
scripts and the library gives the same outcomes, guarantees and plan costs (DMPV:
identical on every field, including interactions).

## Computing infrastructure

12th-generation Intel Core i9-12900KF @ 3.20 GHz, Ubuntu 22.04 LTS, CPU only.
Library versions are pinned in `environment.yml` (Python 3.11.15,
`unified-planning==1.3.0`, `up-fast-downward==0.5.2`, `ascal==0.2.0`,
`pyperplan==2.1`) and in `baselines/noam/noam_env.yml`.
