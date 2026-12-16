# ascal-guided-planning

**Plan while learning.** Solve tasks in a system whose action model you do not
have: the library learns what the actions do by trying them, and uses what it
has learned so far to find a plan, long before the model is fully known.

```python
from ascal_guided_planning import solve

result = solve("domain.pddl", "problem.pddl", algorithm="dh-astar", preset="optimal")
print(result.summary())   # solved, cost 13 (optimal); 1060 interactions (185 failed); ...
```

## Why

Planners need an action model: for every action, when it can be used and what it
changes. Writing one by hand is slow and error-prone, and learning one first and
planning afterwards wastes effort on parts of the model the task never needs.

This library plans *during* learning. Its learner, ASCAL, keeps two models that
bracket the unknown true model `M*` at all times:

- the **sound model** `M_S` allows only what has been confirmed, so a plan found
  in it is guaranteed to work;
- the **complete model** `M_C` allows everything not yet ruled out, so if the
  task can be solved at all, it can be solved in `M_C`.

```text
T(M_S)  ⊆  T(M*)  ⊆  T(M_C)        (T = the transitions a model allows)
```

Two algorithms build on this:

| Algorithm | In one sentence | Best when |
|---|---|---|
| [DMPV](algorithms/dmpv.md) | Plan in the learned models, try the plan, learn from what happens, repeat. | Interactions with the system are expensive. |
| [DH-A\*](algorithms/dh-astar.md) | A\* search over states actually reached, guided by a heuristic from the learned model. | You need a proved-optimal plan, or the system is cheap to query. |

## How it works

```mermaid
flowchart LR
    E[Your system<br/>Environment] -- "what happened" --> L[Learner<br/>ASCAL: M_S, M_C]
    L -- "current models" --> A[Algorithm<br/>DMPV or DH-A*]
    A -- "actions to try" --> E
    A -- "plan" --> R[Result]
```

The algorithm never sees the true dynamics: only names (objects, predicates,
actions with their parameters), the initial state and the goal. Everything else
comes from executing actions in your [environment](guides/your-system.md): a
PDDL simulator, a Python model of your system, or a wrapper around external
software.

## Guarantees

- Every returned plan has been validated in the environment (or comes from the
  sound model, which cannot fail).
- The optimal presets return **proved-optimal** plans.
- When the complete model has no plan, the task is **proved unsolvable**.

See [Concepts](concepts.md) for the details.

## Where to go next

- [Install](installation.md) and run the [quickstart](quickstart.md).
- Connect [your own system](guides/your-system.md).
- [Choose an algorithm](guides/choosing.md) and look up its
  [options](reference/configuration.md).

This library implements the AAAI-27 paper *Planning while Learning with Anytime
Sound and Complete Models*; please [cite it](citing.md) if you use it.
