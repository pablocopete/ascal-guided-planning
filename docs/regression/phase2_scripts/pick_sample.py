import json, re, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.environ.get("REGRESSION_OUT", os.getcwd())  # where the pass folders are written
RES = REPO + "/experiments/aaai27/results"
PRESETS = {"opt": "dh_astar_opt", "sat": "dh_astar_sat"}
out = []
for preset, cfg in PRESETS.items():
    for ddir in sorted(glob.glob(f"{RES}/{cfg}/*/")):
        dom = os.path.basename(ddir.rstrip("/"))
        rows = []
        for f in sorted(glob.glob(ddir + "*.log")):
            t = open(f).read()
            m = re.search(r'^\[model_guided\] (.*)$', t, re.M)
            argv = re.search(r'^# argv: (.*)$', t, re.M)
            if not m or not argv: continue
            mg = json.loads(m.group(1))
            w = mg.get("wall_time_sec")
            if w is None or w >= 300: continue
            rows.append((w, os.path.basename(f)[:-4], json.loads(argv.group(1))))
        rows.sort()
        k = len(rows)
        pick = sorted({0, k // 3, (2 * k) // 3, k - 1}) if k >= 4 else range(k)
        for i in pick:
            w, prob, argv = rows[i]
            out.append(dict(preset=preset, domain=dom, problem=prob, archived_wall=w, argv=argv))
json.dump(out, open(f"{HERE}/sample.json", "w"), indent=1)
print(len(out), "instances; archived wall total", round(sum(o["archived_wall"] for o in out)), "s")
print(out[0]["argv"])
