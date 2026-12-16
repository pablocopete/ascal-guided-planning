"""Does DMPV only act on (a) the state the system is in now, or (b) the initial state?

Usage, from the repository root:  PYTHONHASHSEED=0 python docs/regression/phase4_scripts/dmpv_reset_check.py
"""
from pathlib import Path
from ascal_guided_planning import DMPV, Environment, PDDLEnvironment

class Watch(Environment):
    def __init__(self, inner):
        self.inner, self.current, self.calls, self.jumps, self.resets = inner, None, 0, 0, 0
    def initial_state(self):
        return self.inner.initial_state()
    def is_goal(self, s):
        return self.inner.is_goal(s)
    def apply(self, s, a):
        self.calls += 1
        if self.current is not None and s != self.current:
            if s == self.inner.initial_state():
                self.resets += 1
            else:
                self.jumps += 1
        nxt = self.inner.apply(s, a)
        self.current = nxt if nxt is not None else s
        return nxt

B = str(Path(__file__).resolve().parents[3] / "benchmarks") + "/"
for dom, prob in [("blocks", "problem-00"), ("miconic", "problem-00"), ("driverlog", "problem-03"),
                  ("satellite", "problem-01"), ("floortile", "instance-2"), ("n-puzzle", "instance-1"),
                  ("sokoban", "instance-1"), ("gold-miner", "instance-1")]:
    for name, alg in [("sat", DMPV.satisficing(post_run_checks=False)), ("opt", DMPV.optimal(post_run_checks=False))]:
        env = PDDLEnvironment(B + dom + "/domain.pddl", B + dom + f"/problems/{prob}.pddl")
        w = Watch(env)
        r = alg.solve(env.signature(), w, time_limit=120)
        print(f"{dom}/{prob} {name}: solved={r.solved} calls={w.calls} interactions={r.interactions} "
              f"resets={w.resets} jumps_to_other_states={w.jumps}", flush=True)
