import json, re, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.environ.get("REGRESSION_OUT", os.getcwd())  # where the pass folders are written
RES = REPO + "/experiments/aaai27/results"
out = []
for preset, cfg in (("opt", "dmpv_opt"), ("sat", "dmpv_sat")):
    for ddir in sorted(glob.glob(f"{RES}/{cfg}/*/")):
        dom = os.path.basename(ddir.rstrip("/")); rows = []
        for f in sorted(glob.glob(ddir + "*.log")):
            t = open(f).read()
            m = re.search(r"^\[online loop\] wall ([0-9.]+)s .*stop_reason='([a-z_-]+)'", t, re.M)
            argv = re.search(r"^# argv: (.*)$", t, re.M)
            if not m or not argv or m.group(2) != "goal": continue
            w = float(m.group(1))
            if w >= 300: continue
            import ast
            rows.append((w, os.path.basename(f)[:-4], ast.literal_eval(argv.group(1))))
        rows.sort(); k = len(rows)
        pick = sorted({0, k // 3, (2 * k) // 3, k - 1}) if k >= 4 else range(k)
        for i in pick:
            w, prob, argv = rows[i]
            out.append(dict(preset=preset, domain=dom, problem=prob, archived_wall=w, argv=argv))
json.dump(out, open(f"{HERE}/sample.json", "w"), indent=1)
print(len(out), "instances; archived wall total", round(sum(o["archived_wall"] for o in out)), "s")
from collections import Counter; print(Counter((o["preset"], o["domain"]) for o in out))
print(out[0]["argv"])
