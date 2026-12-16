# ascal-guided-planning

[![Tests](https://github.com/pablocopete/ascal-guided-planning/actions/workflows/tests.yml/badge.svg)](https://github.com/pablocopete/ascal-guided-planning/actions/workflows/tests.yml)
[![Docs](https://github.com/pablocopete/ascal-guided-planning/actions/workflows/docs.yml/badge.svg)](https://pablocopete.github.io/ascal-guided-planning/)
![Python 3.11-3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)

**Plan while learning.** Solve tasks in a system whose action model you do not
have: the library learns what the actions do by trying them, and plans with what
it has learned so far, long before the model is fully known.

```python
from ascal_guided_planning import solve

result = solve("benchmarks/miconic/domain.pddl",
               "benchmarks/miconic/problems/problem-00.pddl",
               algorithm="dh-astar", preset="optimal")
print(result.summary())
# solved, cost 13 (optimal); 1060 interactions (185 failed); 1.0 s; stop: goal
```

The learner, [ASCAL](https://pypi.org/project/ascal/), keeps two models that
bracket the unknown true model `M*` at all times:

```text
T(M_S)  ⊆  T(M*)  ⊆  T(M_C)
```

A plan in the **sound** model `M_S` is guaranteed to work; if the **complete**
model `M_C` has no plan, the task is unsolvable; a heuristic admissible in `M_C`
is admissible in the real system. Two algorithms build on this:

| | DMPV | DH-A\* |
|---|---|---|
| Idea | plan in the learned models, execute, learn, repeat | A\* over states actually reached, guided by `M_C` |
| Interactions per solved task (median, paper benchmarks) | about 100 | about 800 (satisficing) to 1,500 (optimal) |
| Optimal plans | `DMPV.optimal()` | `DHAStar.optimal()` |

## Install

```bash
git clone https://github.com/pablocopete/ascal-guided-planning
cd ascal-guided-planning
pip install .            # Python ≥ 3.11; Fast Downward and pyperplan included
```

## Use

**A PDDL task**, from Python (above) or the command line:

```bash
ascal-guided-planning solve domain.pddl problem.pddl -a dmpv -p satisficing --plan-out plan.txt
```

**Your own system**: describe what exists (objects, predicates, action names and
parameters, without preconditions or effects) and implement the method that
executes an action:

```python
from ascal_guided_planning import DMPV, Environment, TaskSignature

class MySystem(Environment):
    def initial_state(self): ...
    def is_goal(self, state): ...
    def apply(self, state, action):   # the next state, or None if the action fails
        ...

task = TaskSignature.from_pddl("my_actions.pddl", "my_task.pddl")
result = DMPV.satisficing().solve(task, MySystem(), time_limit=600)
```

| Example | Shows |
|---|---|
| [`01_quickstart.py`](https://github.com/pablocopete/ascal-guided-planning/blob/main/examples/01_quickstart.py) | a PDDL benchmark with both algorithms |
| [`02_python_simulator.py`](https://github.com/pablocopete/ascal-guided-planning/blob/main/examples/02_python_simulator.py) | your own system, simulated in Python |
| [`03_external_program.py`](https://github.com/pablocopete/ascal-guided-planning/blob/main/examples/03_external_program.py) | a system running in another process |
| [`04_reuse_learning.py`](https://github.com/pablocopete/ascal-guided-planning/blob/main/examples/04_reuse_learning.py) | reusing what was learned on new problems |
| [`05_custom_heuristic.py`](https://github.com/pablocopete/ascal-guided-planning/blob/main/examples/05_custom_heuristic.py) | your own heuristic in DH-A\* |

## Documentation

The documentation in `docs/` covers the concepts, guides for PDDL tasks and your
own systems, both algorithms with every option, the command line, the Python
API, and how to extend the library. Browse it locally with
`pip install -e ".[docs]" && mkdocs serve`.

## Repository

```text
src/ascal_guided_planning/   the library
examples/                    runnable examples
docs/                        documentation
tests/                       tests (PYTHONHASHSEED=0 python -m pytest)
benchmarks/                  8 PDDL domains × 20 problems
experiments/aaai27/          the paper's experiments: runner, logs, figures
baselines/                   blind search, OLAM+, NOAM (the paper's baselines)
```

## Reproducing the paper

`experiments/aaai27/` regenerates every figure and number of the paper from the
shipped logs and reruns every arm with the library; see its
[README](https://github.com/pablocopete/ascal-guided-planning/blob/main/experiments/aaai27/README.md). The original AAAI-27 code is the git tag
`aaai27`; the earlier workshop version is the tag `KEPS2026`.

## Citing

> Pablo Copete, Diego Aineto, Eva Onaindia, Enrico Scala.
> *Planning while Learning with Anytime Sound and Complete Models.*
> Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27), 2027.

See [`CITATION.cff`](https://github.com/pablocopete/ascal-guided-planning/blob/main/CITATION.cff) or the documentation for BibTeX.

## License

GPL-3.0-or-later (see `LICENSE`). OLAM and NOAM, used as baselines, are not
included; they keep their own licenses.
