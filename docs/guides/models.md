# Learned models and reuse

Every result carries the learner at the end of the run: `result.learner`, an
`ASCALLearner`.

## The models

| Method | Model | Size | Use |
|---|---|---|---|
| `learner.sound_model()` | `M_S`: only what has been confirmed | compact | plans that are certain to work; documentation of what is known |
| `learner.upper_border()` | every action wherever it might be applicable, one optimistic guess of its effects | compact | DH-A\* plans and computes heuristics with it |
| `learner.complete_model()` | `M_C`: every model still possible | can be **exponential** | DMPV's last-resort tier; proofs of unsolvability and optimality |

All three are Unified Planning problems over the task's vocabulary. Write one
as a PDDL domain:

```python
result.save_model("learned.pddl")                          # sound model
result.save_model("border.pddl", which="upper_border")
```

or use Unified Planning directly (`unified_planning.io.PDDLWriter`).

!!! warning "The complete model can be huge"
    `complete_model()` has one action version for every combination of
    effects that is still undecided. Early in learning that can be millions:
    on the paper's benchmarks it does not finish within a minute before any
    observation. It becomes small as learning progresses. The algorithms build
    it only when they need it.

## How much is known

```python
learner.converged()              # True once M_S = M_C: the model is learned
learner.version_space_size()     # per action: models still possible, converged or not
```

`version_space_size()[action]["total"]` is the number of models of that action
still consistent with the observations (1 = learned).

## Learning from your own data

You can feed the learner transitions you already have (logs, demonstrations)
before planning:

```python
from ascal_guided_planning import ASCALLearner, GroundAction, Transition

learner = ASCALLearner(task)
learner.update([
    Transition(pre=state, action=GroundAction("move", ("bot", "hall", "kitchen")),
               post=next_state),          # post=None: the action failed in `pre`
])
result = DMPV.satisficing().solve(task, env, learner)
```

## Reusing what was learned

What ASCAL learns is about action **schemas** (`move ?r ?from ?to`), not about
particular objects, so it is valid for every problem of the same domain. Pass a
previous result's learner to the next run:

```python
learner = None
for problem in problems:
    env = PDDLEnvironment(domain, problem)
    result = DMPV.satisficing().solve(env.signature(), env, learner)
    learner = result.learner
```

A learner built for another problem is copied for the new one
(`learner.for_task(task)`); the original is left unchanged. If the domains
differ (other actions, parameters or predicates), `for_task` raises
`ValueError`.

`examples/04_reuse_learning.py` shows the effect on three blocks problems: after
the first, DMPV needs 42 and 48 interactions instead of 99 and 110, with no
failed actions, because it can plan in the sound model directly. Sound-model
plans contain only confirmed behaviour and can be longer than optimal (cost 42
and 48 instead of 22 and 18): use an optimal preset when plan cost matters.
