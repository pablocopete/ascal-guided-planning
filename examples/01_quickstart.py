"""Quickstart: learn and plan on a PDDL benchmark.

The algorithm never reads the domain's preconditions and effects. It sees the
task's vocabulary, initial state and goal, and learns what the actions do by
executing them in a simulator built from the domain file.

Run from the repository root:  python examples/01_quickstart.py
"""

from pathlib import Path

from ascal_guided_planning import solve

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "miconic"
domain, problem = BENCH / "domain.pddl", BENCH / "problems" / "problem-00.pddl"

# DMPV: few interactions with the environment; the plan is not necessarily optimal.
result = solve(domain, problem, algorithm="dmpv", preset="satisficing", time_limit=300)
print("DMPV   :", result.summary())

# DH-A*: more interactions, but the plan is proved optimal.
result = solve(domain, problem, algorithm="dh-astar", preset="optimal", time_limit=300)
print("DH-A*  :", result.summary())
for step in result.plan:
    print("   ", step)

# What was learned: the sound model (everything in it is certain).
result.save_model("learned_sound_domain.pddl")
print("Learned sound model written to learned_sound_domain.pddl")
