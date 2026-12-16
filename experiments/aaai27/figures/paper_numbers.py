"""Print the numbers quoted in the paper's text, from the shipped logs.

    python experiments/aaai27/figures/paper_numbers.py   (RESULTS_DIR: see make_figures.py)

1. Coverage per domain and arm (the table behind the figures).
2. Sound model, satisficing regime: runs whose first valid plan came from M_S
   (paper: 81 of 149 solved tasks for DMPV, 8 of 160 for DH-A*).
3. Sound model vs optimal certification: whenever M_S provided the first plan, how
   much earlier it came than the reported optimal configuration's certified plan
   (paper: 0.2/1.1/748 s for DMPV and 0.3/62/613 s for DH-A*, min/median/max).

For DMPV, (3) uses the h_FF DMPV-sat runs in experiments/aaai27/results/
dmpv_sat_hff_submission. DMPV-opt explores with the same h_FF cascade (minus the
sound tier), so up to the iteration where M_S fires both runs take the same steps;
the lead is the DMPV-opt time from that iteration to its certified plan. For DH-A*,
the M_S plan time comes from DH-A*-sat and the certification time from DH-A*-opt.
"""
from __future__ import annotations

import csv
import json
import os
import re
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXP = Path(os.environ.get("RESULTS_DIR", REPO / "experiments" / "aaai27" / "results"))
BASE = REPO / "baselines"
DOMAINS = ("blocks", "driverlog", "miconic", "satellite", "floortile", "gold-miner", "n-puzzle", "sokoban")
DH_OPT = EXP / "dh_astar_opt"
DH_SAT = EXP / "dh_astar_sat"
DMPV_OPT = EXP / "dmpv_opt"
DMPV_SAT = EXP / "dmpv_sat"
DMPV_SAT_HFF = EXP / "dmpv_sat_hff_submission"

_ONLINE = re.compile(r"wall ([0-9.]+)s\s+\(outer iterations=(\d+), stop_reason='([^']+)', "
                     r"goal_reached=(True|False)\)")


def _tags(text: str) -> dict:
    out = {}
    for m in re.finditer(r"^\[([^\]]+)\]\s*(\{.*\})\s*$", text, re.M):
        try:
            out[m.group(1)] = json.loads(m.group(2))
        except json.JSONDecodeError:
            pass
    return out


def _array(text: str, tag: str) -> list:
    m = re.search(rf"^\[{re.escape(tag)}\]\s*(\[.*\])\s*$", text, re.M)
    return json.loads(m.group(1)) if m else []


def _logs(root: Path):
    for dom in DOMAINS:
        for p in sorted((root / dom).glob("*.log")):
            yield dom, p, p.read_text(errors="replace")


def dh_runs(root: Path) -> dict:
    runs = {}
    for dom, p, text in _logs(root):
        mg = _tags(text).get("model_guided", {})
        runs[(dom, p.stem)] = {
            "solved": mg.get("outcome") == "SOLVED" or str(mg.get("stop_reason", "")).lower() == "goal",
            "wall": mg.get("wall_time_sec"),
            "history": _array(text, "incumbent_history"),  # published plans: source, elapsed, cost
        }
    return runs


def dmpv_runs(root: Path) -> dict:
    runs = {}
    for dom, p, text in _logs(root):
        m = _ONLINE.search(text)
        vsh = p.with_suffix(".vshist.jsonl")
        runs[(dom, p.stem)] = {
            "solved": bool(m and m.group(4) == "True"),
            "wall": float(m.group(1)) if m else None,
            "outer": int(m.group(2)) if m else None,
            "plan_source": (_tags(text).get("plan_validation") or {}).get("plan_source"),
            "switch": (int(s.group(1)) if (s := re.search(
                r"^\[hybrid_stage\] switch explore -> certify at iter (\d+)", text, re.M)) else None),
            # elapsed time after each iteration (sample k is written after iteration k-1)
            "elapsed": {v["iteration"]: v["elapsed"] for v in map(json.loads, vsh.read_text().splitlines())}
            if vsh.exists() else {},
        }
    return runs


def mmm(xs: list[float]) -> str:
    return f"{min(xs):.1f} / {st.median(xs):.1f} / {max(xs):.1f} s" if xs else "-"


def coverage() -> None:
    def csv_rows(path):
        with path.open() as f:
            return list(csv.DictReader(f))

    solved = {
        "DMPV-sat": {k: r["solved"] for k, r in dmpv_runs(DMPV_SAT).items()},
        "DH-A*-sat": {k: r["solved"] for k, r in dh_runs(DH_SAT).items()},
        "OLAM+": {(r["domain"], r["problem"]): r["solved"] == "True"
                  for r in csv_rows(BASE / "olam_plus/results/olam_plus_summary.csv")},
        "NOAM": {(r["domain"], Path(r["problem"]).stem.replace(".pddl", "")): r["solved"] == "True"
                 for n in ("noam_new_suite_summary.csv", "noam_ipc_summary.csv")
                 for r in csv_rows(BASE / "noam" / n) if r["domain"] in DOMAINS},
        "DH-A*-opt": {k: r["solved"] for k, r in dh_runs(DH_OPT).items()},
        "DMPV-opt": {k: r["solved"] for k, r in dmpv_runs(DMPV_OPT).items()},
    }
    blind = {}
    for dom, p, text in _logs(BASE / "blind/results"):
        gt = _tags(text).get("gt_replay") or {}
        m = re.search(r"^\[ucs\]\s*\n(\{[\s\S]*?\n\})", text, re.M)  # multi-line JSON
        ucs = json.loads(m.group(1)) if m else {}
        blind[(dom, p.stem)] = bool(gt.get("goal_reached")) if gt else bool(
            ucs.get("goal_reached") or ucs.get("outcome") == "SOLVED")
    solved["blind"] = blind
    print("1. Coverage (solved / 20 per domain)\n")
    print(f"{'domain':12s}" + "".join(f"{s:>11s}" for s in solved))
    for d in DOMAINS + ("TOTAL",):
        print(f"{d:12s}" + "".join(
            f"{sum(v for k, v in arm.items() if d == 'TOTAL' or k[0] == d):>11d}" for arm in solved.values()))


def sound_model() -> None:
    dmpv_sat = dmpv_runs(DMPV_SAT)
    ms = [k for k, r in dmpv_sat.items() if r["solved"] and r["plan_source"] == "sound"]
    dh_sat = dh_runs(DH_SAT)
    dh_ms = {k: r["history"][0]["elapsed"] for k, r in dh_sat.items()
             if r["history"] and r["history"][0]["source"] == "ms_suffix"}
    print("\n2. Sound model, satisficing regime: first valid plan from M_S")
    print(f"   DMPV-sat (LAMA): {len(ms)} of {sum(r['solved'] for r in dmpv_sat.values())} solved")
    print(f"   DH-A*-sat      : {len(dh_ms)} of {sum(r['solved'] for r in dh_sat.values())} solved")

    hff, opt = dmpv_runs(DMPV_SAT_HFF), dmpv_runs(DMPV_OPT)
    leads = []
    for k, s in hff.items():
        o = opt[k]
        if not (s["solved"] and s["plan_source"] == "sound" and o["solved"]):
            continue
        e = o["elapsed"]
        start = e.get(s["outer"], e.get(o["switch"] + 1) if o["switch"] is not None else None)
        leads.append(o["wall"] - start)
    dh_opt = dh_runs(DH_OPT)
    dh_leads = [dh_opt[k]["wall"] - t for k, t in dh_ms.items() if dh_opt[k]["solved"]]
    print("\n3. M_S plan vs optimal certification (min / median / max lead)")
    print(f"   DMPV : {len(leads)} tasks  {mmm(leads)}")
    print(f"   DH-A*: {len(dh_leads)} tasks  {mmm(dh_leads)}")


if __name__ == "__main__":
    coverage()
    sound_model()
