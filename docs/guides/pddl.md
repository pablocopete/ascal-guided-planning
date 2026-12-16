# PDDL benchmarks

When the true model of a task is available as PDDL (benchmarks, testing,
research), `PDDLEnvironment` simulates it. The algorithm only receives the task
signature, so it learns exactly as it would on an unknown system.

```python
from ascal_guided_planning import DMPV, PDDLEnvironment

env = PDDLEnvironment("benchmarks/blocks/domain.pddl",
                      "benchmarks/blocks/problems/problem-00.pddl")
task = env.signature()          # vocabulary, initial state, goal; no dynamics
result = DMPV.satisficing().solve(task, env, time_limit=600)
```

or in one call: `solve(domain, problem, algorithm=..., preset=...)`.

`env.signature()` infers the **static predicates** (those no action changes,
such as a road map) from the domain file. They are part of what the learner may
know; with your own system you declare them yourself.

## The benchmark suite

`benchmarks/` holds the 8 domains of the paper, 20 problems each: blocks,
driverlog, miconic, satellite (`problems/problem-00..19.pddl`) and floortile,
gold-miner, n-puzzle, sokoban (`problems/instance-1..20.pddl`). The easiest
problems solve in seconds (`miconic/problem-00`, `driverlog/problem-00`).

## Logs

Pass `log_file="run.log"` to `solve` to write a detailed log of the run (the
format of the AAAI-27 experiments) next to the plan (`.plan` / `.plan.json`).

## Many problems

The learned model is about the *domain*, so it carries over between problems of
the same domain: pass `result.learner` to the next run. See
[Learned models and reuse](models.md).

For batch experiments with time and memory limits per run, see
`experiments/aaai27/run.py` and [Reproducing AAAI-27](../reproducing.md).
