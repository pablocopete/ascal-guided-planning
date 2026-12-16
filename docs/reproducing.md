# Reproducing AAAI-27

Two ways, depending on what you need:

1. **The exact code of the paper**: the AAAI-27 release of this repository
   (git tag `aaai27`) contains the original scripts that produced every
   reported number.
2. **The paper's experiments with this library**: `experiments/aaai27/` reruns
   every arm with the library and regenerates every figure and table. Its
   [README](https://github.com/pablocopete/ascal-guided-planning/tree/main/experiments/aaai27)
   has the details.

```bash
pip install -e ".[experiments]"
python experiments/aaai27/figures/make_figures.py    # every figure, from the shipped logs
python experiments/aaai27/figures/paper_numbers.py   # coverage table and quoted numbers
bash experiments/aaai27/run_arm.sh --list            # rerun any arm
```

The shipped logs are those of the paper. The figures are a pure function of
them, so the first two commands reproduce the figures exactly.

## How the library was checked against the paper

The algorithms were moved into the library one at a time, each with a
regression check against the original code (see
[Regression checks](development/regression.md)):

- the library's presets are the paper's configurations;
- on a sample of 121 runs, the library reproduces every coverage and cost
  value of the paper, read with the paper's own figure scripts;
- DMPV is deterministic and identical to the original code, interaction for
  interaction, on 57 of 57 sampled runs.

## Reproducibility notes

- Run with **`PYTHONHASHSEED=0`**: DMPV's results depend on Python's hash seed
  (see the [FAQ](faq.md#why-do-results-change-between-runs)).
- DH-A\*'s interaction counts vary slightly between runs (parallel suffix
  planning); outcomes and optimal costs do not (see the
  [FAQ](faq.md#why-do-results-change-between-runs) for satisficing costs).
- The paper's DMPV-opt coverage counts certified runs only (`Result.optimal`).
