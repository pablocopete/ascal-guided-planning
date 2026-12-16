# Choosing an algorithm

| | DMPV | DH-A\* |
|---|---|---|
| Idea | plan in the models, execute the whole plan, learn, repeat | search the real state space, guided by the models |
| Interactions | **few** | many |
| Optimal plans | `DMPV.optimal()`: optimal when certified | `DHAStar.optimal()`: optimal |
| Needs from the environment | execute plans from the initial state | execute an action in any state reached before |
| Time per interaction | high (calls a planner each iteration) | low |
| Paper coverage (160 tasks) | 149 satisficing, 117 optimal | 160 satisficing, 153 optimal |

On the AAAI-27 benchmarks (8 domains × 20 tasks, 1 hour each), the median number
of interactions per solved task was:

| Preset | Solved | Median interactions (25 %–75 %) |
|---|---|---|
| `DMPV.satisficing()` | 149 | 99 (62–152) |
| `DMPV.optimal()` | 117 | 104 (74–162) |
| `DHAStar.satisficing()` | 160 | 815 (332–3,113) |
| `DHAStar.optimal()` | 153 | 1,488 (678–7,369) |

On the 149 tasks both satisficing presets solved, DMPV used fewer interactions on
137, with a median of 6.7 times fewer.

## Rules of thumb

- **Each interaction is costly** (a real device, a slow simulation, an API with
  quotas): use **DMPV**, satisficing first.
- **You need a provably optimal plan**: use `DHAStar.optimal()`. It solved more
  optimal tasks than DMPV in the paper, and proves optimality as soon as it
  reaches the goal.
- **Interactions are cheap and you want a plan fast**: `DHAStar.satisficing()`
  solved every benchmark task.
- **Your system cannot be put back into an earlier state** (only reset to the
  start): DH-A\* needs to try actions in many different states it reached
  before; DMPV only replays plans from the initial state. See
  [Your own system](your-system.md).

## Presets

The four presets are the configurations of the paper:

```python
from ascal_guided_planning import DMPV, DHAStar

DMPV.satisficing()      # tiers sound → border → complete, LAMA, stop at the first plan that works
DMPV.optimal()          # tiers border → complete, h_FF to explore, then certify with A* + LM-cut
DHAStar.satisficing()   # greedy best-first search on h_FF
DHAStar.optimal()       # A* with LM-cut
```

Every preset accepts overrides, e.g. `DHAStar.optimal(heuristic="hmax")`. All
options are listed in [Configuration](../reference/configuration.md).
