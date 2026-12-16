import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
mode, tag = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.environ.get("REGRESSION_OUT", os.getcwd())  # where the pass folders are written
PY = sys.executable; TL = 900
ARCHIVE = os.environ.get("ARCHIVE_ROOT")  # a copy of the AAAI-27 release (archive mode)
if mode == "archive" and not (ARCHIVE and os.path.isdir(f"{ARCHIVE}/experiments/DMVP/scripts")):
    sys.exit("archive mode needs ARCHIVE_ROOT = a copy of the AAAI-27 release "
             "(it holds the original experiments/DH_ASTAR and experiments/DMVP scripts)")
sample = json.load(open(os.environ.get("SAMPLE", f"{HERE}/sample.json")))
outdir = f"{OUT}/{tag}"; os.makedirs(outdir, exist_ok=True)
env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")

def one(item):
    key = f'{item["preset"]}__{item["domain"]}__{item["problem"]}'
    log = f"{outdir}/{item['preset']}/{item['domain']}/{item['problem']}.log"
    if os.path.exists(log) and "# end_utc" in open(log).read():
        return
    os.makedirs(os.path.dirname(log), exist_ok=True)
    a = item["argv"]
    certify = a[a.index("--certify-search-time-limit") + 1] if "--certify-search-time-limit" in a else "none"
    if mode == "archive":
        argv = [x.replace("<repo>/benchmarks_olam/suite_light", "<repo>/benchmarks").replace("<repo>", ARCHIVE)
                for x in a if x != "--skip-if-done"]
        argv[0] = f"{ARCHIVE}/experiments/DMVP/scripts/loop_ascal_cascade.py"  # older logs name experiments/ModelBased/
        i = argv.index("--problem"); argv[i + 1] = argv[i + 1].replace("instances/", "problems/")
        i = argv.index("--results-root"); argv[i + 1] = f"{outdir}/{item['preset']}"
        i = argv.index("--time-limit"); argv[i + 1] = str(TL)
        cmd = [PY] + argv + ["--no-skip-if-done"]
    else:
        cmd = [PY, f"{HERE}/lib_run.py", item["preset"], item["domain"], item["problem"], log, str(TL), certify]
    t = time.time()
    p = subprocess.run(["timeout", "-s", "KILL", str(TL + 120)] + cmd, env=env, capture_output=True, text=True)
    open(f"{outdir}/{key}.stderr", "w").write(p.stdout[-20000:] + "\n---\n" + p.stderr[-20000:])
    print(f"{key} rc={p.returncode} {time.time()-t:.0f}s", flush=True)

t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, sample))
print(f"PASS {tag} done in {time.time()-t0:.0f}s", flush=True)
