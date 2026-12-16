# Quickstart

## 1. Solve a benchmark (Python)

```python
from ascal_guided_planning import solve

result = solve("benchmarks/miconic/domain.pddl",
               "benchmarks/miconic/problems/problem-00.pddl",
               algorithm="dmpv", preset="satisficing", time_limit=300)

print(result.summary())
# solved, cost 15; 72 interactions (23 failed); 4.1 s; stop: goal
for step in result.plan:
    print(step)
```

The domain file is the *true* model. It is used only to simulate the system;
the algorithm sees the task's vocabulary, initial state and goal, and learns the
actions' preconditions and effects by executing them. `interactions` counts
every action executed in the simulator, including the ones that failed.

Ask for a proved-optimal plan instead:

```python
result = solve(..., algorithm="dh-astar", preset="optimal")
print(result.summary())
# solved, cost 13 (optimal); 1060 interactions (185 failed); 1.0 s; stop: goal
```

DMPV used far fewer interactions; DH-A\* used more but proved its plan optimal.
[Choosing an algorithm](guides/choosing.md) explains the trade-off.

## 2. The same from the command line

```bash
ascal-guided-planning solve benchmarks/miconic/domain.pddl \
    benchmarks/miconic/problems/problem-00.pddl -a dh-astar -p optimal \
    --plan-out plan.txt --model-out learned.pddl
```

See [Command line](reference/cli.md).

## 3. Look at what was learned

```python
result.save_model("learned_sound.pddl")          # only what is certain
learner = result.learner
print(learner.converged())                        # is the true model fully known?
print(learner.version_space_size())               # models still possible, per action
```

See [Learned models and reuse](guides/models.md).

## 4. Next

- Connect [your own system](guides/your-system.md): a Python simulator, an
  external program, or a service.
- Run the [examples](https://github.com/pablocopete/ascal-guided-planning/tree/main/examples):

| Example | Shows |
|---|---|
| `01_quickstart.py` | a PDDL benchmark with both algorithms |
| `02_python_simulator.py` | your own system, simulated in Python |
| `03_external_program.py` | a system running in another process |
| `04_reuse_learning.py` | reusing what was learned on new problems |
| `05_custom_heuristic.py` | your own heuristic in DH-A\* |
