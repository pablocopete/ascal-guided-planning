# Extending

The library is built from four replaceable parts: the **environment** (your
system), the **learner**, the **algorithm** and, inside the algorithms, the
**planner** and the **heuristic**.

| To add | Do this | Status |
|---|---|---|
| A system to plan in | subclass `Environment` | [guide](guides/your-system.md) |
| A heuristic for DH-A\* | subclass `heuristics.Heuristic` | below |
| A planner for DMPV | any Unified Planning engine via `planner_engine` | below |
| A learner (e.g. numeric) | implement the `Learner` interface | planned |
| An algorithm | follow the `solve(task, env, learner) -> Result` convention | below |

## A heuristic for DH-A\*

A heuristic is rebuilt every time the learned model `M_C` changes. `build`
receives the task with `M_C`'s actions (a Unified Planning problem) and returns
a function from a state to a number:

```python
from ascal_guided_planning import DHAStar
from ascal_guided_planning.heuristics import Heuristic, goal_atoms

class GoalCount(Heuristic):
    """Number of goal atoms not yet true."""
    admissible = False       # True only if it never overestimates in M_C

    def build(self, model):
        goal = goal_atoms(model)
        return lambda state: len(goal - state)

result = DHAStar.satisficing(heuristic=GoalCount()).solve(task, env)
```

- `admissible = True` enables pruning and optimality claims. Declare it only if
  `h` never overestimates the cost to the goal in `model`; by the paper's
  Proposition 3 it then never overestimates in the real system either.
- `monotone = True` (values never decrease as `M_C` is refined) enables a
  faster frontier update; leave it `False` if unsure.
- Return `math.inf` only for states from which the goal is certainly
  unreachable in `model`.

`examples/05_custom_heuristic.py` compares this heuristic with the built-in
ones.

## A planner for DMPV

DMPV calls its planner through [Unified Planning](https://github.com/aiplan4eu/unified-planning),
so any installed Unified Planning engine can replace the Fast Downward presets:

```python
DMPV.satisficing(planner_engine="fast-downward-opt")
DMPV.satisficing(planner_engine="my-engine", planner_engine_params={"timeout": 30})
```

The engine must support negative and equality preconditions, which learned
models use; DMPV checks this before the run and names any missing feature. The
certification stage of `DMPV.optimal()` keeps using Fast Downward with LM-cut.

## A learner

`ascal_guided_planning.Learner` is the interface a learner provides:
`update(transitions)`, `sound_model()`, `complete_model()`, `upper_border()` and
`converged()`, with models returned as Unified Planning problems. The algorithms
currently require `ASCALLearner` (they use its internals for speed). A learner
for numeric planning (NASCAL), together with a numeric planner backend, is the
planned next extension; the interfaces return Unified Planning problems so that
numeric models fit without changes.

## An algorithm

An algorithm is a class with a configuration dataclass, named presets, and

```python
def solve(self, task: TaskSignature, env: Environment, learner=None, *,
          time_limit=None, ...) -> Result
```

`ascal_guided_planning.environment.as_up_environment(env, task)` gives the
algorithm a fast Unified Planning view of any environment; `learner_for(task,
learner)` in `ascal_guided_planning.learning.ascal` handles learner reuse. The
two existing algorithms in `ascal_guided_planning/algorithms/` follow this
pattern.

## Testing your changes

```bash
pip install -e ".[dev]"
PYTHONHASHSEED=0 python -m pytest              # all tests (several minutes)
PYTHONHASHSEED=0 python -m pytest -m "not slow"
```

Changes to the algorithms should also pass the regression checks against the
AAAI-27 results: see [Regression checks](development/regression.md).
