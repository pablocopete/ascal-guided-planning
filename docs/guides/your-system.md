# Your own system

To plan in your own system you provide two things:

1. a **task signature**: what exists (objects, predicates, action names and
   parameters), the initial state and the goal, without any preconditions or
   effects;
2. an **environment**: a class that executes an action and reports the result.

Complete, runnable versions of this page are `examples/02_python_simulator.py`
(a simulator in Python) and `examples/03_external_program.py` (a system running
in another process).

## 1. The task signature

Write the vocabulary as a PDDL domain *header*: types, predicates and actions
with parameters only. Then a PDDL problem with the objects, initial state and
goal:

```python
from ascal_guided_planning import TaskSignature

ACTIONS = """
(define (domain delivery)
  (:types room package robot)
  (:predicates (at ?r - robot ?x - room) (in ?p - package ?x - room)
               (holding ?r - robot ?p - package) (free ?r - robot)
               (door ?x - room ?y - room))
  (:action move :parameters (?r - robot ?from - room ?to - room))
  (:action pick :parameters (?r - robot ?p - package ?x - room))
  (:action drop :parameters (?r - robot ?p - package ?x - room)))
"""
TASK = """
(define (problem deliver) (:domain delivery)
  (:objects hall kitchen office - room  parcel - package  bot - robot)
  (:init (at bot hall) (free bot) (in parcel kitchen)
         (door hall kitchen) (door kitchen hall) (door hall office) (door office hall))
  (:goal (and (in parcel office))))
"""
task = TaskSignature.from_pddl_text(ACTIONS, TASK, static_fluents=["door"])
```

`TaskSignature.from_pddl(domain_file, problem_file, static_fluents=...)` does
the same from files.

- **`static_fluents`**: predicates no action ever changes (here, the doors).
  Declaring them helps the learner; leave them out if unsure.
- A predicate and an action cannot have the same name (Unified Planning
  rejects it): use e.g. a predicate `is-cut` for an action `cut`.

## 2. The environment

Subclass `Environment` and implement three methods. States are `frozenset`s of
`Atom`s (the facts that are true); actions are `GroundAction`s.

```python
from ascal_guided_planning import Atom, Environment

class DeliveryRobot(Environment):
    def __init__(self, task):
        self.task = task

    def initial_state(self):
        return self.task.initial_state

    def is_goal(self, state):
        return Atom("in", ("parcel", "office")) in state

    def apply(self, state, action):
        """Execute `action` in `state`: return the next state, or None if it fails."""
        if action.name == "move":
            robot, src, dst = action.args
            if Atom("at", (robot, src)) in state and Atom("door", (src, dst)) in state:
                return state - {Atom("at", (robot, src))} | {Atom("at", (robot, dst))}
        ...
        return None
```

Then:

```python
from ascal_guided_planning import DMPV

result = DMPV.satisficing().solve(task, DeliveryRobot(task), time_limit=600)
print(result.summary())
```

Return `None` from `apply` when the action cannot be executed: failures are
information too, and the learner uses them.

## What the environment must be able to do

`apply(state, action)` receives the state to act in. The algorithms use it as
follows:

- **DMPV** executes each candidate plan from the **initial state**, one action
  after another. A system that can be **reset** to its initial state is enough:
  `apply` is always called either on the state the system is in after the
  previous call (unchanged if that action failed) or on the initial state.
  (Checked on 16 runs over the 8 benchmark domains, both presets.)
- **DH-A\*** tries actions in **any state it reached before**. This needs a
  simulator (or a system whose state can be set), as in the examples.

For a system that can be neither reset nor set, DMPV has an experimental option
`DMPVExperimental(carry_state=True)` that continues from wherever the last plan
ended. It was not part of the paper's evaluation.

## When actions are expensive

- Prefer **DMPV**: it needs far fewer interactions (see
  [Choosing an algorithm](choosing.md)).
- Pass `post_run_checks=False`: by default the final plan is replayed once after
  the run as a double check, which costs extra actions.
- `result.interactions` counts the actions the run attempted; with
  `post_run_checks=False` your `apply` is called at most that many times (see
  the [FAQ](../faq.md#why-does-interactions-differ-from-the-number-of-times-my-apply-was-called)).
- Reuse what was learned on later tasks: see
  [Learned models and reuse](models.md).

## Systems outside Python

`apply` can call anything: a subprocess, a REST API, a robot controller.
`examples/03_external_program.py` talks to a simulator in another process
through JSON lines:

```python
def apply(self, state, action):
    request = {"state": [[a.predicate, *a.args] for a in state],
               "action": [action.name, *action.args]}
    self.process.stdin.write(json.dumps(request) + "\n")
    self.process.stdin.flush()
    reply = json.loads(self.process.stdout.readline())
    if not reply["ok"]:
        return None
    return frozenset(Atom(f[0], tuple(f[1:])) for f in reply["state"])
```
