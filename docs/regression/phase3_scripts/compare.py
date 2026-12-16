import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.environ.get("REGRESSION_OUT", os.getcwd())  # where the pass folders are written
sample = json.load(open(f"{HERE}/sample.json"))
RES = REPO + "/experiments/aaai27/results"

def path(tag, it):
    if tag == "paper":
        return f"{RES}/{'dmpv_opt' if it['preset']=='opt' else 'dmpv_sat'}/{it['domain']}/{it['problem']}.log"
    return f"{OUT}/{tag}/{it['preset']}/{it['domain']}/{it['problem']}.log"

def load(tag, it):
    f = path(tag, it)
    if not os.path.exists(f): return None
    t = open(f).read()
    m = re.search(r"^\[online loop\] wall ([0-9.]+)s\s+\(outer iterations=(\d+), stop_reason='([a-z_-]+)', goal_reached=(\w+)\)", t, re.M)
    if not m: return None
    inter = re.search(r'^\[interactions\] (.*)$', t, re.M)
    pv = re.search(r'^\[plan_validation\] (.*)$', t, re.M)
    pv = json.loads(pv.group(1)) if pv else {}
    return dict(wall=float(m.group(1)), iters=int(m.group(2)), stop=m.group(3), goal=m.group(4),
                probes=json.loads(inter.group(1))["gt_action_attempts"] if inter else None,
                length=pv.get("plan_length"), valid=pv.get("valid"), source=pv.get("plan_source"))

a, b = sys.argv[1], sys.argv[2]
hard = ["stop", "goal", "valid"]; fields = hard + ["length", "source", "iters", "probes"]
same = {f: 0 for f in fields}; n = 0; missing = []; rows = []; ratios = []; pr = []
for it in sample:
    x, y = load(a, it), load(b, it); key = f"{it['preset']}/{it['domain']}/{it['problem']}"
    if x is None or y is None: missing.append(key); continue
    n += 1
    for f in fields: same[f] += x[f] == y[f]
    ratios.append(y["wall"] / x["wall"] if x["wall"] else 1)
    if x["probes"] and y["probes"]: pr.append(y["probes"] / x["probes"])
    bad = [f for f in hard if x[f] != y[f]]
    if it["preset"] == "opt" and x["length"] != y["length"]: bad.append("length(opt)")
    if bad: rows.append((key, bad, {f: (x[f], y[f]) for f in fields}))
print(f"{a} vs {b}: {n} compared, missing {len(missing)} {missing[:6]}")
for f in fields: print(f"  same {f:8s} {same[f]}/{n}")
for lst, nm in ((ratios, "wall"), (pr, "interactions")):
    lst.sort()
    if lst: print(f"  {nm} ratio {b}/{a}: median {lst[len(lst)//2]:.2f}  p10 {lst[len(lst)//10]:.2f}  p90 {lst[(9*len(lst))//10]:.2f}")
for r in rows: print("  HARD", *r)
