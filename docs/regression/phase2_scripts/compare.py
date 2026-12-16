"""Compare passes. Usage: compare.py PASS_A PASS_B  (each: archiveN or libN)."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.environ.get("REGRESSION_OUT", os.getcwd())  # where the pass folders are written
sample = json.load(open(f"{HERE}/sample.json"))

def load(tag, it):
    if tag.startswith("archive") or tag == "paper":
        cfg = {"opt": "dh_astar_opt", "sat": "dh_astar_sat"}[it["preset"]]
        f = (f"{REPO}/experiments/aaai27/results/{cfg}/{it['domain']}/{it['problem']}.log"
             if tag == "paper" else f"{OUT}/{tag}/{it['preset']}/{it['domain']}/{it['problem']}.log")
        if not os.path.exists(f): return None
        t = open(f).read()
        def tagj(name):
            m = re.search(rf'^\[{name}\] (.*)$', t, re.M)
            return json.loads(m.group(1)) if m else None
        mg = tagj("model_guided")
        if mg is None: return None
        st = tagj("stats") or {}
        hist = tagj("incumbent_history") or []
        return dict(outcome=mg["outcome"], stop=mg["stop_reason"], cost=mg["plan_cost"],
                    plan=tagj("final_plan"), probes=st.get("simulator_probes"),
                    neg=st.get("demos_negative"), exp=mg["expansions"], wall=mg["wall_time_sec"],
                    replay_ok=st.get("gt_replay_ok"), sources=[h.get("source") for h in hist],
                    first_inc_cost=st.get("first_incumbent_cost"))
    f = f"{OUT}/{tag}/{it['preset']}__{it['domain']}__{it['problem']}.json"
    if not os.path.exists(f): return None
    d = json.load(open(f)); st = d["stats"]
    return dict(outcome=d["outcome"], stop=d["stop_reason"], cost=d["plan_cost"], plan=d["plan"],
                probes=st["simulator_probes"], neg=st["demos_negative"], exp=d["expansions"],
                wall=d["wall_time_sec"], replay_ok=st["gt_replay_ok"], sources=d["incumbent_sources"],
                first_inc_cost=st.get("first_incumbent_cost"))

a, b = sys.argv[1], sys.argv[2]
fields = ["outcome", "stop", "cost", "plan", "probes", "exp", "sources", "first_inc_cost", "replay_ok"]
same = {f: 0 for f in fields}; n = 0; missing = []; diffs = []; ratios = []
for it in sample:
    x, y = load(a, it), load(b, it)
    key = f"{it['preset']}/{it['domain']}/{it['problem']}"
    if x is None or y is None:
        missing.append(key); continue
    n += 1
    for f in fields:
        if x[f] == y[f]: same[f] += 1
    if x["wall"] and y["wall"]: ratios.append(y["wall"] / x["wall"])
    bad = [f for f in ("outcome", "stop", "cost", "replay_ok") if x[f] != y[f]]
    soft = [f for f in ("plan", "probes", "exp", "sources") if x[f] != y[f]]
    if bad or soft:
        diffs.append((key, bad, soft, {f: (x[f], y[f]) for f in ("stop", "cost", "probes", "exp", "sources")}))
print(f"{a} vs {b}: {n} compared, missing {len(missing)} {missing[:5]}")
for f in fields: print(f"  same {f:15s} {same[f]}/{n}")
ratios.sort()
if ratios: print(f"  wall ratio {b}/{a}: median {ratios[len(ratios)//2]:.2f}  min {ratios[0]:.2f}  max {ratios[-1]:.2f}")
for key, bad, soft, vals in diffs:
    print(("  HARD " if bad else "  soft ") + key, bad, soft, vals if bad else {k: vals[k] for k in ('probes','exp','sources')})
