# Concepts

## The setting

You have a system (a simulator, a robot, a piece of software) and a task: reach
a goal from a starting state. You know the **vocabulary**: the objects, the
facts that can be true (predicates such as `at(robot, room)`), and the actions
with their parameters (`move(robot, from, to)`). You do **not** know the action
model: when each action can be executed and what it changes.

The library learns the model by **interacting** with the system (executing an
action in a state and observing the result) and plans with what it has learned
so far.

| Term | Meaning | In the library |
|---|---|---|
| Task signature | Vocabulary, initial state and goal; no action dynamics | `TaskSignature` |
| Environment | The system; the only component that knows the true dynamics | `Environment`, `PDDLEnvironment` |
| State | The set of facts that are true (every other fact is false) | `frozenset` of `Atom` |
| Interaction | One action executed in the environment, successful or not | counted in `Result.interactions` |
| Transition | What one interaction showed: state, action, next state (or failure) | `Transition` |
| Learner | Turns transitions into models | `ASCALLearner` |

## Sound and complete models

The learner, **ASCAL**, does not commit to one guess of the model. It keeps the
whole set of models consistent with everything observed (the *version space*)
and exposes its two extremes:

- **Sound model `M_S`**: an action is allowed only where it is certainly
  applicable, with only the effects it certainly has. Everything `M_S` allows,
  the true model allows too.
- **Complete model `M_C`**: an action is allowed wherever it might be
  applicable, with every effect it might have. Everything the true model
  allows, `M_C` allows too.

```text
T(M_S)  ⊆  T(M*)  ⊆  T(M_C)
```

Every observation narrows the gap; when it closes, the model is learned
(`learner.converged()`). The relation holds at *every* moment, which gives
three guarantees that the algorithms build on (AAAI-27, Propositions 1-3):

1. **Safe execution.** A plan in `M_S` works in the real system.
2. **Optimistic completeness.** If the task has a solution, `M_C` has it too.
   So if `M_C` has no plan, the task is unsolvable.
3. **Admissible guidance.** A heuristic that never overestimates in `M_C`
   never overestimates in the real system, so A\* with it finds optimal plans.

The full `M_C` can be very large (one action version for every combination of
still-undecided effects). For planning, the algorithms mostly use a compact
model, the **upper border** (`learner.upper_border()`): every action wherever
it might be applicable, with one optimistic guess of its effects. See
[Learned models](guides/models.md).

## The two algorithms

Both follow the same loop: get the current models, decide which actions to try,
execute them, learn from the outcome.

- **[DMPV](algorithms/dmpv.md)** (model-based): plans in `M_S`; if that fails,
  plans optimistically in `M_C` and executes the plan. Either the plan works,
  or its execution shows where the model was wrong, and the next plan is
  different.
- **[DH-A\*](algorithms/dh-astar.md)** (model-guided): A\* search over states
  actually reached in the environment. `M_C` says which actions are worth
  trying and gives the heuristic; `M_S` is used in parallel to finish early
  with a plan that is certain to work.

## What a result guarantees

| | `solved` | `optimal` | `proved_unsolvable` |
|---|---|---|---|
| Meaning | A plan that works in the environment was found | The plan is proved to be the cheapest | No plan exists |
| DMPV, satisficing | yes | never | when `M_C` has no plan |
| DMPV, optimal | yes | when the plan was certified (see [DMPV](algorithms/dmpv.md)) | when `M_C` has no plan |
| DH-A\*, satisficing | yes | never | when the frontier runs out |
| DH-A\*, optimal | yes | when the search finished (not stopped by a limit) | when the frontier runs out |

A run stopped by its time limit can still be `solved` if it found a plan before
the limit (`stop_reason="timeout"`). Plan cost is the number of actions.

## Interactions

`Result.interactions` counts every action the algorithm attempted in the
environment during the run, including failed ones
(`Result.failed_interactions`). This is the cost
measure of the AAAI-27 paper. By default each algorithm also replays the final
plan once after the run as a check; those actions are not counted. Turn the check
off with `post_run_checks=False` when executing actions is expensive.
