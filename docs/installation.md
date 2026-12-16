# Installation

Requires **Python 3.11 or newer**; tested with Python 3.11, 3.12 and 3.13 on
Linux. macOS and Windows are not tested.

## With pip

From a clone of the repository:

```bash
git clone https://github.com/pablocopete/ascal-guided-planning
cd ascal-guided-planning
pip install .                 # or: pip install -e ".[dev]" to develop
```

or directly from GitHub:

```bash
pip install "git+https://github.com/pablocopete/ascal-guided-planning"
```

This installs everything needed, including the planners: Fast Downward comes
bundled with `up-fast-downward`, and pyperplan provides DH-A\*'s heuristics.
No system-wide planner installation is required.

Optional extras:

| Extra | For |
|---|---|
| `[dev]` | running the tests (`pytest`) |
| `[docs]` | building this documentation (`mkdocs serve`) |
| `[experiments]` | the AAAI-27 figures and tables (`matplotlib`, `numpy`) |

## With conda

`environment.yml` reproduces the exact environment of the AAAI-27 experiments:

```bash
conda env create -f environment.yml
conda activate ascal_env
pip install -e . --no-deps
```

## Check the installation

```bash
ascal-guided-planning --version
python examples/01_quickstart.py        # from the repository root, a few seconds
```

!!! note "Pinned versions"
    The planning dependencies are pinned to the exact versions behind the
    published results (`ascal==0.2.0`, `unified-planning==1.3.0`,
    `up-fast-downward==0.5.2`, `pyperplan==2.1`). A different `ascal` release
    learns differently, and DMPV's planner presets are aliases of this Fast
    Downward release. Install the library in its own virtual environment if
    another project needs other versions.
