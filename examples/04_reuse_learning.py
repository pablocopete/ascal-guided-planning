"""Learn once, reuse on new problems of the same domain.

What the learner knows is about action *schemas* ("stack ?x ?y"), not about
particular objects, so it carries over to other problems of the same domain.
Pass ``result.learner`` to the next run: it starts from what was learned.

With DMPV, a learner that already knows a lot can often plan in the *sound*
model straight away: every action of such a plan is certain to work, so no
action fails, but the sound model only contains what has been confirmed, so
the plan can be longer than the optimum.

Run from the repository root:  python examples/04_reuse_learning.py
"""

from pathlib import Path

from ascal_guided_planning import DMPV, PDDLEnvironment

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "blocks"
problems = [BENCH / "problems" / f"problem-0{i}.pddl" for i in range(3)]

learner = None
for problem in problems:
    env = PDDLEnvironment(BENCH / "domain.pddl", problem)
    fresh = DMPV.satisficing().solve(env.signature(), env, time_limit=300)
    reused = DMPV.satisficing().solve(env.signature(), env, learner, time_limit=300)
    print(f"{problem.stem}: from scratch {fresh.interactions:3d} interactions "
          f"({fresh.failed_interactions} failed), cost {fresh.cost}; "
          f"reusing {reused.interactions:3d} ({reused.failed_interactions} failed), "
          f"cost {reused.cost}, planned in the {reused.plan_source} model")
    learner = reused.learner  # carries everything learned so far

print("Models still possible per action (1 = fully learned):",
      {a: v["total"] for a, v in learner.version_space_size().items()})
