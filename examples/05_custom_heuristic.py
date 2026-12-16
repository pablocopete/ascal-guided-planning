"""Plug your own heuristic into DH-A*.

DH-A* searches over states it has reached in the environment, ordered by a
heuristic computed on the learned complete model. Built-in heuristics are
chosen by name (``"lmcut"``, ``"hff"``, ...). Your own heuristic gets the
current model each time it changes and returns a function of the state.

Run from the repository root:  python examples/05_custom_heuristic.py
"""

from pathlib import Path

from ascal_guided_planning import DHAStar, PDDLEnvironment
from ascal_guided_planning.heuristics import Heuristic, goal_atoms


class GoalCount(Heuristic):
    """Number of goal atoms not yet true. Cheap, but not admissible."""

    admissible = False  # DH-A* then makes no optimality claim

    def build(self, model):
        goal = goal_atoms(model)  # model: the task with the learned actions
        return lambda state: len(goal - state)


BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "miconic"
env = PDDLEnvironment(BENCH / "domain.pddl", BENCH / "problems" / "problem-00.pddl")
task = env.signature()

for name, algorithm in [
    ("hff (built in)", DHAStar.satisficing()),
    ("goal count (custom)", DHAStar.satisficing(heuristic=GoalCount())),
    ("lmcut, optimal (built in)", DHAStar.optimal()),
]:
    result = algorithm.solve(task, env, time_limit=300)
    print(f"{name:26}: {result.summary()}")
