"""Phase 4: run experiments/aaai27/run.py on the Phase 2 + 3 samples (4 jobs)."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
# Usage: python drive.py RUN_NAME   (outputs under $REGRESSION_OUT, default ./.regression/phase4)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.environ.get("REGRESSION_OUT", os.path.join(REPO, ".regression", "phase4"))
os.makedirs(OUT, exist_ok=True)
PY = sys.executable; TL = 900
items = [("dh-astar-" + i["preset"], i["domain"], i["problem"])
         for i in json.load(open(f"{REPO}/docs/regression/phase2_scripts/sample.json"))]
items += [("dmpv-" + i["preset"], i["domain"], i["problem"])
          for i in json.load(open(f"{REPO}/docs/regression/phase3_scripts/sample.json"))]
env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
def one(it):
    arm, dom, prob = it
    cmd = ["timeout", "-s", "KILL", str(TL + 120), PY, f"{REPO}/experiments/aaai27/run.py", arm,
           "--domain", dom, "--problem", f"problems/{prob}.pddl",
           "--results-root", f"{OUT}/{sys.argv[1]}/{arm.replace('-', '_')}",
           "--time-limit", str(TL), "--mem-limit-gb", "8", "--skip-if-done"]
    t = time.time(); p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=OUT)
    if p.returncode: open(f"{OUT}/{sys.argv[1]}_{arm}_{dom}_{prob}.err", "w").write(p.stdout[-5000:] + p.stderr[-20000:])
    print(f"{arm} {dom} {prob} rc={p.returncode} {time.time()-t:.0f}s", flush=True)
t0 = time.time()
with ThreadPoolExecutor(4) as ex: list(ex.map(one, items))
print(f"PASS {sys.argv[1]} {len(items)} runs in {time.time()-t0:.0f}s", flush=True)
