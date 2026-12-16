"""Run the library DH-A* on one benchmark instance like the AAAI-27 CLI (8 GiB RLIMIT_AS)."""
import json, resource, sys, time
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
preset, domain, problem, out, tl = sys.argv[1:6]
from ascal_guided_planning import PDDLEnvironment, DHAStar
limit = 8 * 1024**3
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
B = os.path.join(REPO, "benchmarks")
env = PDDLEnvironment(f"{B}/{domain}/domain.pddl", f"{B}/{domain}/problems/{problem}.pddl")
alg = DHAStar.optimal() if preset == "opt" else DHAStar.satisficing()
r = alg.solve(env.signature(), env, time_limit=float(tl))
raw = r.stats["raw"]
json.dump({
    "outcome": raw["outcome"], "stop_reason": raw["stop_reason"], "goal_reached": raw["goal_reached"],
    "plan_cost": raw["plan_cost"], "plan": raw["plan"], "wall_time_sec": raw["wall_time_sec"],
    "expansions": raw["expansions"], "incumbents_published": raw["incumbents_published"],
    "stats": raw["stats"], "gt_replay": raw["gt_replay"],
    "incumbent_sources": [h.get("source") for h in raw["incumbent_history"]],
    "result": {"solved": r.solved, "optimal": r.optimal, "cost": r.cost, "interactions": r.interactions},
}, open(out, "w"), default=str)
