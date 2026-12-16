"""Parse paper logs and run.py logs with make_figures.py's own loaders; compare rows."""
import json, os, sys, tempfile
from pathlib import Path
# Usage: python compare_rows.py RUN_NAME   (reads $REGRESSION_OUT/RUN_NAME, as drive.py wrote it)
REPO = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("REGRESSION_OUT", REPO / ".regression" / "phase4")) / sys.argv[1]
src = (REPO / "experiments/aaai27/figures/make_figures.py").read_text()
src = src[: src.index("# --- assemble")]
os.environ["FIG_DIR"] = tempfile.mkdtemp()
import types
mod = types.ModuleType("mf"); mod.__file__ = str(REPO / "experiments/aaai27/figures/make_figures.py")
sys.modules["mf"] = mod; ns = mod.__dict__
exec(compile(src, "make_figures_head", "exec"), ns)
RES = REPO / "experiments/aaai27/results"
s2 = json.load(open(REPO / "docs/regression/phase2_scripts/sample.json"))
s3 = json.load(open(REPO / "docs/regression/phase3_scripts/sample.json"))
items = [("dh_astar_" + i["preset"], i["domain"], i["problem"]) for i in s2] + \
        [("dmpv_" + i["preset"], i["domain"], i["problem"]) for i in s3]

def row(root, arm, dom, prob):
    log = root / arm / dom / f"{prob}.log"
    if not log.exists():
        return None
    if arm.startswith("dh"):
        return ns["parse_dh_log"](log, arm)
    rows = [r for r in ns["load_dmvp_logs"](root / arm, arm) if r.domain == dom and r.problem == prob]
    return rows[0] if rows else None

fields = ("solved", "plan_cost", "first_cost", "interactions")
stats = {}
for arm, dom, prob in items:
    a, b = row(RES, arm, dom, prob), row(OUT, arm, dom, prob)
    st = stats.setdefault(arm, {"n": 0, "missing": [], **{f: 0 for f in fields}, "diff": []})
    if a is None or b is None:
        st["missing"].append(f"{dom}/{prob}"); continue
    st["n"] += 1
    for f in fields:
        st[f] += getattr(a, f) == getattr(b, f)
    hard = ["solved"] + (["plan_cost"] if arm.endswith("opt") or arm.startswith("dmpv") else [])
    bad = [f for f in hard if getattr(a, f) != getattr(b, f)]
    if bad or getattr(a, "interactions") != getattr(b, "interactions"):
        st["diff"].append((f"{dom}/{prob}", bad, {f: (getattr(a, f), getattr(b, f)) for f in fields}))
for arm, st in stats.items():
    print(f"{arm}: {st['n']} compared, missing {len(st['missing'])} {st['missing'][:4]}")
    print("   " + "  ".join(f"{f} {st[f]}/{st['n']}" for f in fields))
    for d in st["diff"]:
        print("   ", "HARD" if d[1] else "soft", d)
