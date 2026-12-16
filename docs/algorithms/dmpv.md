# DMPV

*Model-based planning*: plan in the learned models with an off-the-shelf planner,
execute the plan, learn from what happens, repeat. (AAAI-27, Algorithm 2.)

```python
from ascal_guided_planning import DMPV

result = DMPV.satisficing().solve(task, env, time_limit=600)
result = DMPV.optimal().solve(task, env, time_limit=600)
```

## The idea

```text
repeat:
    if the sound model M_S has a plan π:
        return π                                  (it works: M_S only allows confirmed behaviour)
    if the complete model M_C has no plan:
        return "unsolvable"                        (M_C allows everything that is possible)
    π ← a plan in M_C                              (optimistic)
    execute π from the initial state; learn from every step
    if π reached the goal: return π
```

Either the optimistic plan works, or executing it shows where the model was
wrong, and the next plan is different.

## Tiers

The implementation plans in a cascade of models, cheapest first, and takes the
first plan found:

| Tier | Model | A plan from it is |
|---|---|---|
| `sound` | `M_S` | certain to work |
| `border` | the upper border: every action wherever it might be applicable, one optimistic guess of its effects | optimistic (compact, fast to plan in) |
| `complete` | `M_C`, the full version space | optimistic; *no plan* here proves the task unsolvable |

The `border` tier is a speed optimization. It is not complete (it can miss a
plan that exists), so the task is declared unsolvable only by the `complete`
tier, and the `complete` model is built only when the earlier tiers have no plan.
Every plan is executed in the environment before it is returned.

## Satisficing and optimal

- **`DMPV.satisficing()`**: tiers `sound → border → complete`, Fast Downward
  `lama-first`, stops at the first plan that reaches the goal.
- **`DMPV.optimal()`** (`terminate_on="hybrid-optimal"`): tiers
  `border → complete`. It first explores with a fast planner (h_FF) until a plan
  reaches the goal once, then switches to an optimal planner (A\* with LM-cut,
  falling back to h^max if LM-cut cannot handle the model) on the complete
  model. A plan from that stage that works is **optimal**: a cheaper true plan
  would also be a plan of `M_C`, contradicting the planner's optimality.

If the time runs out after the first plan was found but before certification,
the plan is returned with `solved=True, optimal=False`. (The paper's DMPV-opt
coverage counts only certified runs, i.e. `optimal=True`.)

## Guarantees

| `stop_reason` | Meaning | `Result` |
|---|---|---|
| `goal` | a plan reached the goal | `solved=True`; `optimal=True` for `hybrid-optimal` |
| `no_plan_complete` | the last tier has no plan | `proved_unsolvable=True` if that tier is `complete` |
| `timeout`, `max_iterations` | limit reached | `solved` if a plan was found before (optimal mode) |
| `no_plan_unavailable` | the planner gave up without an answer (e.g. its own time limit) | not solved |

## Options

| Option | Default (sat / opt) | Meaning |
|---|---|---|
| `tiers` | `("sound","border","complete")` / `("border","complete")` | models to plan in, in order |
| `terminate_on` | `"first-goal"` / `"hybrid-optimal"` | stop at the first plan, or certify optimality |
| `planner` | `"lama-first"` / `"hff"` | Fast Downward preset for the tiers |
| `planner_alias`, `planner_search` | `None` | raw Fast Downward alias or search string (advanced) |
| `planner_time_limit` | `None` | per-call limit, e.g. `"30s"` |
| `planner_engine`, `planner_engine_params` | `None` | another Unified Planning engine for the tiers |
| `certify_time_limit` | `None` | per-call limit of the certification stage (paper: `"900"`) |
| `border_export`, `border_cap` | `"single"`, `None` | how the border tier is built (`"split"`: larger, see reference) |
| `max_iterations` | `500` | plan–execute–learn iterations |
| `track_version_space` | `False` | record how the version space shrinks (analysis) |
| `post_run_checks` | `True` | replay the plan after the run (extra, uncounted actions) |
| `experimental` | off | see below |

Full descriptions: [Configuration](../reference/configuration.md).

!!! note "The time limit is checked between iterations"
    One long planner call can overrun `time_limit`. Bound each call with
    `planner_time_limit` and `certify_time_limit` if that matters.

## Experimental options

Not used in the paper and not covered by its evaluation; enabling one prints a
warning.

```python
from ascal_guided_planning import DMPV, DMPVExperimental

DMPV.satisficing(experimental=DMPVExperimental(carry_state=True))
```

| Option | What it does |
|---|---|
| `carry_state` | continue each iteration from the last state reached instead of restarting (systems that cannot be reset); the returned plan is only the last segment |
| `ms_suffix` | after each optimistic execution, try to finish with a sound-model plan from the state reached |
| `parallel` | plan in the sound and border tiers at the same time and execute every plan found |
