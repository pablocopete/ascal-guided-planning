# DH-A\*

*Dynamic-Heuristic A\**, the model-guided planner: A\* search over states actually
reached in the environment, with a heuristic computed on the learned complete
model, which changes as the model is learned. (AAAI-27, Algorithm 3.)

```python
from ascal_guided_planning import DHAStar

result = DHAStar.optimal().solve(task, env, time_limit=600)
result = DHAStar.satisficing().solve(task, env, time_limit=600)
```

## The idea

```text
frontier Q = {initial state}, g(initial) = 0
repeat:
    s ← the state in Q with the smallest g(s) + h(s)     (h computed on M_C)
    if s is a goal: return the path to s
    if the sound model M_S has a plan π from s:
        publish path-to-s · π                              (it works: M_S is sound)
    for every action a that M_C allows in s:
        execute a in s; learn from the outcome
        if it worked: add the new state to Q (with g = g(s) + 1)
if Q is empty: the task is unsolvable
```

- Every state in the search was reached in the real environment, so every
  path the search returns works.
- `M_C` allows every action that might be applicable, so the search never
  skips a real successor; failed attempts refine the models.
- With a heuristic that never overestimates in `M_C`, it never overestimates
  in the real system either, so the first goal reached is optimal (A\*).
- The heuristic is **dynamic**: each time `M_C` changes, the heuristic is
  rebuilt and the frontier reordered. With LM-cut, h^max and blind, values
  only grow as `M_C` is refined, which the implementation exploits.
- The sound-model plans (*suffix planning*) run in a background thread and
  publish valid plans early.

## Satisficing and optimal

- **`DHAStar.optimal()`**: A\* (`weight=1`) with the LM-cut heuristic.
  Incumbent plans prune states whose `g + h` cannot beat them; reaching the
  goal, or running out of states while holding a plan, proves the plan
  optimal.
- **`DHAStar.satisficing()`**: greedy best-first search on h_FF
  (`use_g_cost=False`): returns the first plan found, no optimality claim.

## Guarantees

| `stop_reason` | Meaning | `Result` |
|---|---|---|
| `goal` | the search reached a goal | `solved`; `optimal` for A\* with an admissible heuristic |
| `incumbent_optimal` | frontier exhausted under the incumbent's bound | `solved`, `optimal` |
| `frontier_exhausted` | frontier exhausted while holding a plan (inadmissible heuristic) | `solved` |
| `empty_frontier` | frontier exhausted, no plan | `proved_unsolvable` |
| `incumbent` | stopped holding a published plan | `solved` |
| `timeout`, `max_iterations`, `memory_limit` | a limit was reached | `solved` if a plan was published before |

## Heuristics

`heuristic` takes a name, computed by pyperplan on the learned model:

| Name | Admissible | Notes |
|---|---|---|
| `"lmcut"` | yes | optimal preset |
| `"hmax"` | yes | weaker, cheaper |
| `"blind"` | yes | 0 at the goal, 1 elsewhere |
| `"hff"` | no | satisficing preset |
| `"hadd"`, `"hsa"`, `"landmark"` | no | |

or your own `Heuristic` object (see [Extending](../extending.md)). Optimality
and pruning claims follow admissibility: with an inadmissible heuristic DH-A\*
never reports `optimal`.

## Options

| Option | Default (sat / opt) | Meaning |
|---|---|---|
| `heuristic` | `"hff"` / `"lmcut"` | see above |
| `weight` | `1.0` | weighted A\*: `f = g + weight·h` |
| `use_g_cost` | `False` / `True` | `False`: greedy best-first on `h` |
| `prune_by_incumbent` | `None` (= admissible) | prune states that cannot beat the best plan |
| `suffix_planning` | `True` | plan in `M_S` in parallel to publish plans early |
| `sound_planner` | `"fast-downward"` | planner for suffix planning |
| `suffix_fail_backoff` | `3` | after this many failed suffix attempts, wait for `M_S` to change |
| `suffix_satisficing_until_incumbent`, `suffix_satisficing_bound` | `True`, `15` | fast bounded suffix searches until the first plan |
| `monotone_heuristic` | `None` (= known from the heuristic) | `h` only grows as `M_C` is refined |
| `max_iterations` | `0` (no limit) | expansion limit |
| `track_version_space` | `False` | record how the version space shrinks (analysis) |
| `post_run_checks` | `True` | replay the plan after the run (extra, uncounted actions) |

Full descriptions: [Configuration](../reference/configuration.md).

!!! note "Runs vary slightly"
    Suffix planning runs in parallel with the search, so the exact number of
    interactions can differ between runs. Outcome, stop reason and the
    optimal preset's plan cost do not (see the
    [regression checks](../development/regression.md)). With the satisficing
    preset, a sound-model plan that arrives earlier can make the returned plan
    cheaper (see the [FAQ](../faq.md#why-do-results-change-between-runs)).
