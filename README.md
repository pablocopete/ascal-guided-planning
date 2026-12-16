# Planning while Learning with Anytime Sound and Complete Models

Code, benchmarks and results for the AAAI-27 paper

> Pablo Copete, Diego Aineto, Eva Onaindia, Enrico Scala.
> *Planning while Learning with Anytime Sound and Complete Models.*
> Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27), 2027.

This repository contains both planner instantiations (DH-A\* and DMPV), the benchmark
suite, the baselines (blind search, OLAM⁺, NOAM), the logs behind every reported
number, and the scripts that regenerate every figure and the numbers quoted in the
text. The `KEPS2026` tag holds the earlier workshop version of this code.

The setting is black-box planning: the true action model `M*` is unknown and
reachable only through a simulator. ASCAL ([PyPI](https://pypi.org/project/ascal/))
maintains a **sound** model `M_S` (only transitions guaranteed valid) and a
**complete** model `M_C` (every transition not yet ruled out), so that

```
T(M_S)  ⊆  T(M*)  ⊆  T(M_C)
```

holds at all times. `M_S` supports safe exploitation; `M_C` supports optimistic
exploration, admissible guidance, and unsolvability certificates.

---

## Quick start

```bash
conda env create -f environment.yml && conda activate ascal_env
python -m pytest experiments/tests -q          # environment + data inventory, < 1 s
python figures/make_figures.py                 # every figure of the paper, from the logs
python figures/paper_numbers.py                # coverage table and sound-model numbers
bash experiments/launchers/run_arm.sh --list   # rerun any arm
```

---

## Repository layout

Each system owns one directory holding both its code and its results.

```
benchmarks/                       8 domains × 20 instances
│   <domain>/domain.pddl          ground-truth domain (drives the simulator)
│   <domain>/problems/            instances (two naming schemes, see below)
experiments/
│   DH_ASTAR/                     DH-A* (Algorithm 3, model-guided)
│   │   scripts/                  mono_weighted_core.py + loop_mono_weighted.py
│   │   results/h=lmcut__w=1      DH-A*-opt
│   │   results/h=hff__w=1__g=0   DH-A*-sat
│   DMVP/                         DMPV (Algorithm 2, model-based)
│   │   scripts/                  loop_ascal_core.py + loop_ascal_cascade.py
│   │   results/dmpv_opt          DMPV-opt
│   │   results/dmpv_sat          DMPV-sat (LAMA)
│   │   results/dmpv_sat_hff_submission   DMPV-sat with h_FF (see below)
│   common/                       shared benchmark-path resolution
│   launchers/run_arm.sh          rerun any arm with one command
│   tests/                        pytest smoke tests
baselines/
│   blind/                        blind uniform-cost search: scripts/ + results/
│   olam_plus/                    OLAM⁺: scripts/ + results/ + README
│   noam/                         NOAM: scripts/ + logs/ + summary CSVs + README
figures/
│   make_figures.py               regenerates every figure from the logs
│   paper_numbers.py              prints the numbers quoted in the text
│   *.pdf                         the figures as produced by make_figures.py
environment.yml                   conda environment `ascal_env`
```

`experiments/DMVP/results/dmpv_sat_hff_submission` holds an earlier DMPV-sat run with
`--fd-mode hff`. It is not plotted. It is used only for the sound-model lead times
(paper, *Sound model*): DMPV-opt explores with the same h_FF cascade, so up to the
iteration where `M_S` returns a plan both runs take the same steps, and the lead can
be read off the DMPV-opt log. `figures/paper_numbers.py` computes it.

Instance filenames use two schemes: `problem-00..19` (blocks, driverlog, miconic,
satellite) and `instance-1..20` (floortile, gold-miner, n-puzzle, sokoban). Every
driver resolves `--problem` through `experiments/common/benchmarks.py`, which accepts
`problems/problem-00.pddl`, `problem-00.pddl` or `problem-00`.

---

## Algorithm → code map

Line numbers are those of this release; the function names are the stable
reference. Every function implementing an operation of the pseudocode carries a
`Paper:` line in its docstring:

```bash
grep -rn "Paper: Algorithm" experiments baselines --include="*.py"
```

### Algorithm 1: ASCAL-guided planning framework

The driver loop has one implementation per instantiation:
`mono_weighted_core.py::run_model_guided` (DH-A\*, line 2148) and
`loop_ascal_core.py::main` (DMPV, line 1036).

| Pseudocode | Implementation (`experiments/DH_ASTAR/scripts/mono_weighted_core.py`) |
|---|---|
| `Initialize ASCAL(F, A)` | `LearnerModule.__init__` (72) |
| `Initialize Planner(F, A, s_I, G)` | `PlanningModule.__init__` (660), `init_from` (1045) |
| `(M_S, M_C) ← ASCAL.Models()` | `LearnerModule.sound_model` (193), `complete_model` (183) |
| `I ← Planner.Step(M_S, M_C)` | `PlanningModule.step` (1875) |
| `D ← Query(i)` | `Simulator.run_probes` (1992), `Simulator.probe` (1971) |
| `ASCAL.Update(D)` | `LearnerModule.ingest_probes` (154) |
| `Planner.Feedback(D)` | `PlanningModule.feedback_from_probes` (1466) |

The three framework components are three classes: `LearnerModule` (56) is ASCAL,
`PlanningModule` (316) is the planner, and `Simulator` (1926) is the only component
that holds `M*`.

### Algorithm 3: DH-A\* (model-guided)

`PlanningModule.step` is `Step`; `PlanningModule.feedback_from_probes` is
`Feedback`. Same file as above.

| Pseudocode | Implementation |
|---|---|
| `s ← argmin_{s∈Q} g(s) + h_MC(s)` | `pop_best` (1258), `f_score` (943), `_h_mc` (922) |
| `if s ⊨ G: PublishPlan(π_s)` | `Simulator.is_goal` (1957), `reconstruct_plan` (1481) |
| `π ← Plan(F, A, M_S, s, G)` | `submit_suffix_async` (1541), `collect_suffix_result` (1689) |
| `PublishPlan(π_s · π)` | `_publish_incumbent` (1501) |
| `return {(s,⟨a⟩) : a ∈ Applicable(M_C, s)}` | `applicable_mc` (1419) |
| `g(s') ← g(s)+1; Q ← Q ∪ {s'}` | `relax_g` (1439), called from `feedback_from_probes` (1466) |

Both optimizations described under *Efficient Implementation* are present:

- **Lazy frontier reordering:** `_push_open` (1004) and `_peek_f_min` (970)
  implement the pop-recompute-reinsert-until-stable loop, exploiting the fact that
  `h_MC` only increases.
- **Maximal model for `h_MC`:** `rebuild_heuristic` (1125) and
  `_build_h_mc_evaluator` (590) compute the heuristic from the maximal-hypothesis
  export rather than the full complete model.

### Algorithm 2: DMPV (model-based)

Implemented in `experiments/DMVP/scripts/loop_ascal_core.py`; the entry point is the
thin wrapper `loop_ascal_cascade.py`.

| Pseudocode | Implementation |
|---|---|
| `π ← Plan(⟨F, A, M_S, s_I, G⟩)` | tier `sound`: `TierExporter` (671), `learner.sound_model()` |
| `π ← Plan(⟨F, A, M_C, s_I, G⟩)` | tier `complete`: `learner.complete_model()` |
| `Feedback`: "π_c fully validated by D" | `replay_validate_plan` (293) |
| `Solved ← true` / terminate | `--terminate-on first-goal` (satisficing) or `hybrid-optimal` (optimal) |

The implementation runs a three-tier cascade, `sound → border → complete`
(`TIERS`, line 147). The middle `border` tier is `learner.upper_border_single()`, a
compact maximal-completion export. It is a speed optimization and is not
transition-complete, so it can miss a plan that exists. The paper's guarantees are
unaffected: every plan from any tier is validated on the simulator before it is
published, and unsolvability is only concluded from the `complete` tier, which is
transition-complete. The `complete` tier is exported only when `sound` and `border`
are both UNSAT.

---

## Setup

```bash
conda env create -f environment.yml
conda activate ascal_env
```

ASCAL is installed from PyPI (`ascal==0.2.0`). Fast Downward comes bundled with
`up-fast-downward`; no system-wide install is needed. The two learning baselines
need their own environments:

| | OLAM⁺ | NOAM |
|---|---|---|
| Upstream | `github.com/LamannaLeonardo/OLAM` | `github.com/SPL-BGU/numeric-online-action-model-learning` |
| Revision used | `1090938` (= `pip install olam==1.0.3`) | `3c32db3` (clone; not on PyPI) |
| Environment | `pip install olam==1.0.3` in a fresh Python 3.11 env | `baselines/noam/noam_env.yml`, `NOAM_ROOT=<clone>` |
| Details | `baselines/olam_plus/README.md` | `baselines/noam/README.md` |

Both upstream systems are used unmodified. Every arm pins `unified-planning==1.3.0`
and `up-fast-downward==0.5.2`, so all systems use the same Fast Downward build.

---

## Reproducing the results

### Figures and numbers (from the shipped logs, seconds)

```bash
python figures/make_figures.py      # writes figures/*.pdf and 300 dpi PNGs
python figures/paper_numbers.py
```

The figures are a pure function of the shipped logs and summary CSVs, so this step
reproduces them exactly. The figure files in the paper are:

| Paper figure | File |
|---|---|
| Coverage over time, optimal | `fig_coverage_vs_time_optimal.pdf` |
| Interactions, optimal | `fig_interactions_optimal.pdf` |
| Coverage over time, satisficing | `fig_coverage_vs_time_satisficing.pdf` |
| Interactions, satisficing | `fig_interactions_satisficing.pdf` |
| Aggregate coverage over time | `fig_coverage_vs_time_aggregate.pdf` |

Each figure also has a `_wide` (two-column) variant. Satisficing figures time DH-A\*
at its first published plan and every other system at termination. Interactions
count every simulator call, failed ones included.

### Rerunning the planners

One command per arm; arm names are the labels of the paper:

```bash
bash experiments/launchers/run_arm.sh --list
bash experiments/launchers/run_arm.sh dh-astar-opt                    # all 8 domains
bash experiments/launchers/run_arm.sh dmpv-sat miconic satellite      # a subset
DRY_RUN=1 bash experiments/launchers/run_arm.sh blind                 # print the commands only
PYTHON=/path/to/olam_env/bin/python bash experiments/launchers/run_arm.sh olam-plus
NOAM_ROOT=/path/to/noam PYTHON=/path/to/noam_env/bin/python bash experiments/launchers/run_arm.sh noam
```

Overrides: `DOMAINS`, `JOBS` (default 4), `TIME_LIMIT` (3600), `MEM_GB` (8),
`RESULTS_ROOT`, `PYTHON`. The flags are those recorded in the `# argv:` header of
the shipped logs.

---

## Experimental setup

Every arm ran with **3,600 s and 8 GiB per instance**, 4 instances in parallel (one
exception, see *Notes on the logs*), on
8 domains × 20 instances. Memory is capped as `RLIMIT_AS` (`setrlimit()` in the
Python drivers, `ulimit -v` for DMPV). DMPV checks its time limit only between
iterations, so `run_arm.sh` also enforces it externally with `timeout`.

| Arm | Regime | Configuration |
|---|---|---|
| DH-A\*-opt | optimal | `--heuristic lmcut --weight 1.0 --max-iterations 0 --suffix-fail-backoff 3` |
| DH-A\*-sat | satisficing | `--heuristic hff --weight 1.0 --no-prune --greedy --suffix-fail-backoff 3` |
| DMPV-opt | optimal | `--border-export single --fd-mode hff --fd-mode-certify lmcut --certify-search-time-limit 900 --tiers border,complete --terminate-on hybrid-optimal` |
| DMPV-sat | satisficing | `--border-export single --fd-mode lama-first --tiers sound,border,complete --terminate-on first-goal` |
| blind | optimal | `--attempt-mode count --max-expansions 0` |
| OLAM⁺ | satisficing | OLAM learning (seed 0, 20,000 steps), LAMA (`lama-first`) on the learned model, ≤ 5 restarts |
| NOAM | satisficing | `--protocol cascade-loop --episode-steps 100 --max-outer 500` |

No hyperparameter is tuned per domain or per instance: each arm uses one flag set
for all 160 instances, which can be checked from the `# argv:` headers:

```bash
grep -h '^# argv:' 'experiments/DH_ASTAR/results/h=lmcut__w=1'/*/*.log \
  | sed -E 's#"<repo>/[^"]*"#PATH#g; s/"--domain", "[^"]*"//; s/"--problem", "[^"]*"//' \
  | sort -u                     # one line for all 160 logs
```

The settings follow from the regime: `w = 1` and an admissible heuristic (`lmcut`)
for optimality; `g = 0` with `h_FF` for the greedy satisficing schema. The remaining
flags are operational bounds held fixed across domains: `--suffix-fail-backoff 3`
(DH-A\*), `--certify-search-time-limit 900` (DMPV-opt), 20,000 steps (OLAM⁺),
`--episode-steps 100 --max-outer 500` (NOAM).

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

### Benchmark provenance

| Domain | Instances | Origin |
|---|---|---|
| floortile, gold-miner, n-puzzle, sokoban | `instance-1..20` | `problems/generate_instances.py` (deterministic, reproduces the files byte for byte) |
| driverlog | `problem-00..19` | `generate_light_problems.py` (deterministic, reproduces the files byte for byte) |
| blocks, miconic, satellite | `problem-00..19` | derived from the IPC domains of the same name |

The three IPC-derived suites keep their source identifier in the `(problem …)`
header (`bw_rand_8`, `mixed_f8_p4_u0_v0_…`, `strips_sat_x_1`). Within a domain the
20 instances share one base configuration and vary in initial state and goal. All
eight domains were round-tripped through `unified_planning`, so the PDDL is not
byte-identical to any IPC file; the `domain.pddl` in each directory is the ground
truth the simulator executes. The four generated suites are simplified versions of
the domains they are named after; each generator's docstring describes the
construction.

### Runs, seeds and reproducibility

Every reported number comes from **one run per (arm, instance)**: 160 runs per arm,
no repetitions, no averaging, no error bars and no significance tests.

| Arm | Seeding | Rerun behaviour |
|---|---|---|
| DH-A\*-opt, DH-A\*-sat | no RNG | bit-reproducible search; the asynchronous `M_S` planner races it, so *which* plan is published first can vary, not its cost |
| blind | no RNG | bit-reproducible |
| DMPV-opt, DMPV-sat | `PYTHONHASHSEED=0`, `random.Random(0)` | per-iteration decisions depend on planner wall-clock time, so interaction counts vary by about ±10%; coverage and plan length are stable |
| OLAM⁺ | `PYTHONHASHSEED=0`, seed 0 | learning is bit-reproducible (same interactions on rerun) |
| NOAM | none upstream | coverage stable; individual runs vary (read at domain level) |

`run_arm.sh` exports `PYTHONHASHSEED=0` for every arm.

### Notes on the logs

- **Paths.** Absolute paths in log headers are written as `<repo>`. Logs written
  before the code was reorganized name earlier script locations (for example
  `experiments/ModelGuided/`); the flags after the path are what matters, and
  `run_arm.sh` reissues them against the current layout.
- **DMPV-sat flags.** The DMPV-sat logs record `--fd-mode` twice
  (`hff`, then `lama-first`); the last value wins, so these runs used `lama-first`.
- **Parallel jobs.** All runs used 4 parallel jobs except the 20 DMPV-sat runs in
  floortile, which ran while 6 jobs were active on the 24-thread machine.
- **DMPV-opt in blocks.** 17 of the 20 blocks runs were made with
  `--certify-search-time-limit 900`, the other 143 DMPV-opt runs without it. Without
  the bound, LM-cut's refusal of a task (`UNSUPPORTED_PROBLEM`) cannot be told apart
  from an unsolvable one. `run_arm.sh` applies the bound to every instance.

### Computing infrastructure

12th-generation Intel Core i9-12900KF @ 3.20 GHz, Ubuntu 22.04 LTS, CPU only.
Library versions are pinned in `environment.yml` (Python 3.11.15,
`unified-planning==1.3.0`, `up-fast-downward==0.5.2`, `ascal==0.2.0`,
`pyperplan==2.1`) and in `baselines/noam/noam_env.yml`.

---

## License and citation

GPL-3.0-or-later (see `LICENSE`). OLAM and NOAM are not included; they keep their
own licenses. If you use this code, please cite the paper (see `CITATION.cff`).
