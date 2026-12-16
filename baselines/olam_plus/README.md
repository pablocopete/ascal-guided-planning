# OLAM⁺ baseline

OLAM⁺ is OLAM (Lamanna et al., 2021) with two additions, implemented in
`scripts/olam_plus.py`. Nothing inside OLAM is modified.

1. **Final planning with LAMA.** When a learning segment ends, the task is solved on
   the learned model with Fast Downward's `lama-first` and the plan is validated on
   the ground-truth domain. As in OLAM's own planning calls
   (`olam/util/util.py:140-145`), operators with no learned effect get a dummy
   effect, which Fast Downward needs to accept the task.
2. **Restarts.** If a segment ends without a valid plan, the simulator is reset to
   the initial state and learning resumes on the same OLAM object, which keeps the
   learned model (`OLAM.reset`). There are at most 5 restarts, and all segments share
   the 3,600 s budget.

Learning itself is OLAM's: its own planner, seed 0, `max_steps = 20000`,
`planning_timeout = 30`. Every simulator step counts as one interaction, failures
included. `scripts/run_olam_baseline.py` is our OLAM wrapper; `olam_plus.py` uses it
for the simulator interface, the step counter and plan validation.

## Setup

OLAM needs its own environment; it does not run inside `ascal_env`.

```bash
conda create -n olam_env python=3.11 && conda activate olam_env
pip install olam==1.0.3
```

`olam==1.0.3` on PyPI corresponds to upstream commit `1090938`
(github.com/LamannaLeonardo/OLAM), the revision used for the reported results.
Its requirements pin `unified-planning==1.3.0` and `up-fast-downward==0.5.2`, the
same versions as the other arms. OLAM is MIT-licensed.

## Running

```bash
PYTHON=/path/to/olam_env/bin/python bash experiments/aaai27/run_arm.sh olam-plus
# or directly, from this directory:
PYTHONHASHSEED=0 python scripts/olam_plus.py --out results --jobs 4            # all 8 domains
PYTHONHASHSEED=0 python scripts/olam_plus.py --out results floortile/instance-3
```

## Results

`results/` holds the reported run (160 instances, 4 parallel jobs):

| File | Content |
|---|---|
| `olam_plus_summary.csv` | one row per instance; read by `experiments/aaai27/figures/make_figures.py` |
| `<domain>/<instance>.json` | per-segment record: interactions, stop reason, planner status, plan validity |
| `<domain>/<instance>.learned.pddl` | learned model at the end of the run |
| `<domain>/<instance>.plan.json` | validated plan, if solved |
| `run.log` | console output of the run |

In the reported runs a restart was needed only in floortile, and every failed
segment ended with no plan found on the learned model; no plan ever failed
validation.
