"""Library DMPV on one instance, like the AAAI-27 CLI (8 GiB RLIMIT_AS); writes an AAAI-27-format log."""
import resource, sys
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
preset, domain, problem, log, tl, certify = sys.argv[1:7]
from ascal_guided_planning import PDDLEnvironment, DMPV
limit = 8 * 1024**3
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
B = os.path.join(REPO, "benchmarks")
env = PDDLEnvironment(f"{B}/{domain}/domain.pddl", f"{B}/{domain}/problems/{problem}.pddl")
opts = dict(track_version_space=True)
if certify != "none":
    opts["certify_time_limit"] = certify
alg = DMPV.optimal(**opts) if preset == "opt" else DMPV.satisficing(**opts)
r = alg.solve(env.signature(), env, time_limit=float(tl), log_file=log)
