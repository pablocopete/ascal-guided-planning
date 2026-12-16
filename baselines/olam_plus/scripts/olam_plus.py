"""OLAM+ : OLAM with restarts, planning on the learned model with LAMA.

OLAM (Lamanna et al. 2021) learns an action model by active exploration and is then
asked for a plan. OLAM+ adds two things, and changes nothing inside OLAM:

1. **Final planning with LAMA.** Once a learning segment ends, the task is solved on
   the learned model with Fast Downward's ``lama-first`` (Unified Planning's
   ``fast-downward`` engine). As in OLAM's own planning calls
   (``olam/util/util.py:140-145``), every operator with no learned effect gets a dummy
   effect first: otherwise Unified Planning writes it without ``:effect`` and Fast
   Downward rejects the task. The plan is validated on the ground-truth domain.

2. **Restarts.** If a segment ends without a ground-truth-valid plan, the simulator is
   reset to the initial state and ``OLAM.run`` is called again on the *same* OLAM
   object. ``OLAM.reset`` keeps the learned model (preconditions, uncertain effects)
   and clears only the per-state history, so learning resumes from what is known. At
   most ``--restarts`` restarts (default 5); all segments share one time budget. A
   segment whose learned model equals the previous one (literal order aside) would
   repeat itself, since OLAM is deterministic at a fixed seed, so the run stops there.
   If a segment produces a plan that fails on the ground truth, the run stops and the
   segment is flagged ``failed_plan`` (feeding that plan back as the first exploration
   plan is not implemented; it never happened in the reported runs).

Learning uses OLAM's own planner and settings: seed 0, ``--max-steps 20000``,
``--planner-timeout 30``. Every simulator step across all segments counts as one
interaction, failures included. Budget: 3,600 s and 8 GiB per instance.

Run in the OLAM environment (``pip install olam==1.0.3``; see README.md):

    PYTHONHASHSEED=0 python olam_plus.py --out ../results [--jobs 4] [domain[/instance] ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import resource
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_olam_baseline as w  # noqa: E402  (OLAM wrapper: simulator, step counter, GT validation)
from olam.OLAM import OLAM  # noqa: E402
from olam.modeling.PDDLenv import PDDLEnv  # noqa: E402
from unified_planning.io import PDDLReader  # noqa: E402
from unified_planning.model import Fluent  # noqa: E402
from unified_planning.shortcuts import BoolType, OneshotPlanner, SequentialSimulator  # noqa: E402

DOMAINS = ("blocks", "driverlog", "miconic", "satellite", "floortile", "gold-miner", "n-puzzle", "sokoban")
TIME_BUDGET = 3600.0
MAX_STEPS = 20000
PLANNER_TIMEOUT = 30
MEM_GB = 8
SEED = 0
FINAL_PLANNER = "lama-first"


def with_dummy_effect(problem):
    """OLAM's own workaround (olam/util/util.py:140-145): effect-less actions get a dummy effect."""
    problem = problem.clone()
    dummy = Fluent("dummy", BoolType())
    problem.add_fluent(dummy, default_initial_value=False)
    for action in problem.actions:
        if len(action.effects) == 0:
            action.add_effect(dummy, True)
    return problem


def literal_order_free(domain_text: str) -> list[str]:
    """Learned PDDL with the literals of each precondition/effect conjunction sorted.

    OLAM writes conjunctions from Python sets, so two identical models can differ in
    literal order only.
    """
    out = []
    for line in domain_text.splitlines():
        m = re.match(r"(\s*:(?:precondition|effect) \(and )(.*)\)$", line)
        out.append(m.group(1) + " ".join(sorted(re.findall(r"\((?:not )?\([^()]*\)\)|\([^()]*\)", m.group(2))))
                   if m else line)
    return out


def final_plan(domain_text: str, problem_file: Path, olam: OLAM, remaining: float):
    """Plan with LAMA (lama-first) on the learned domain; returns (plan, status, effect-less ops)."""
    fd, path = tempfile.mkstemp(prefix="olam_plus_learned_", suffix=".pddl")
    os.close(fd)
    Path(path).write_text(domain_text)
    try:
        prob = PDDLReader().parse_problem(path, str(problem_file))
        effectless = sorted(a.name for a in prob.actions if len(a.effects) == 0)
        with OneshotPlanner(**w._final_planner_kwargs(FINAL_PLANNER, olam, remaining)) as planner:
            res = planner.solve(with_dummy_effect(prob), timeout=remaining)
            return res.plan, res.status.name, effectless
    except Exception as exc:  # a crash on a learned model is a non-solve
        return None, f"EXCEPTION {type(exc).__name__}: {str(exc)[:300]}", []
    finally:
        Path(path).unlink(missing_ok=True)


def run_instance(domain: str, problem_file: Path, restarts: int, out_dir: Path) -> dict:
    gt_problem = w.del_numeric_fluents(
        PDDLReader().parse_problem(str(REPO / "benchmarks" / domain / "domain.pddl"), str(problem_file)))
    fd, empty_path = tempfile.mkstemp(prefix=f"olam_empty_{domain}_", suffix=".pddl")
    os.close(fd)
    w.empty_domain(str(REPO / "benchmarks" / domain / "domain.pddl"), empty_domain_path=empty_path)
    try:
        olam = OLAM(empty_path, planning_timeout=PLANNER_TIMEOUT)
    finally:
        os.remove(empty_path)

    start = time.perf_counter()
    counter = w._install_step_counter(start + TIME_BUDGET)
    segments, solved_plan, learned_str, prev_learned = [], None, "", None
    try:
        for seg in range(restarts + 1):
            n0, f0, t0 = counter["n"], counter["fail"], time.perf_counter()
            try:
                learned_str, _ = olam.run(SequentialSimulator(gt_problem), max_steps=MAX_STEPS)
                stop = "converged" if len(olam.learned_operators) == len(gt_problem.actions) else "max_steps"
            except w._BudgetExceeded:
                learned_str, stop = w._dump_current_model(olam), "timeout"
            learn_sec = time.perf_counter() - t0
            remaining = TIME_BUDGET - (time.perf_counter() - start)
            plan, status, valid, plan_sec, effectless = None, "not_run", False, 0.0, []
            if remaining > 0:
                t1 = time.perf_counter()
                plan, status, effectless = final_plan(learned_str, problem_file, olam, remaining)
                plan_sec = time.perf_counter() - t1
                valid = plan is not None and w._validate_on_gt(gt_problem, plan)
            segments.append({
                "segment": seg, "stop": stop, "interactions": counter["n"] - n0,
                "failed": counter["fail"] - f0, "learned_operators": len(olam.learned_operators),
                "learn_sec": round(learn_sec, 3), "plan_sec": round(plan_sec, 3),
                "plan_found": plan is not None, "plan_length": len(plan.actions) if plan else None,
                "gt_valid": valid, "planner_status": status, "dummy_effect_ops": effectless,
            })
            print(f"  [{domain}/{problem_file.stem} seg {seg}] {stop} int={segments[-1]['interactions']} "
                  f"valid={valid} status={status[:80]}", flush=True)
            if valid:
                solved_plan = plan
                break
            if plan is not None:
                segments[-1]["stop"] = "failed_plan"
                break
            if stop == "timeout" or remaining <= 0:
                break
            if prev_learned is not None and literal_order_free(learned_str) == literal_order_free(prev_learned):
                segments[-1]["stop"] = "fixpoint"
                break
            prev_learned = learned_str
    finally:
        w._restore_step(counter)
    total = time.perf_counter() - start

    res = {
        "domain": domain, "problem": problem_file.stem, "final_planner": FINAL_PLANNER,
        "solved": solved_plan is not None and total <= TIME_BUDGET,
        "interactions": counter["n"], "interactions_failed": counter["fail"],
        "restarts_used": len(segments) - 1, "wall_sec": round(total, 3),
        "final_stop": segments[-1]["stop"] if segments else None,
        "plan_length": len(solved_plan.actions) if solved_plan else None,
        "segments": segments,
    }
    out = out_dir / domain
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{problem_file.stem}.learned.pddl").write_text(learned_str)
    if solved_plan is not None:
        (out / f"{problem_file.stem}.plan.json").write_text(json.dumps(
            [{"action": ai.action.name, "params": [o.object().name for o in ai.actual_parameters]}
             for ai in solved_plan.actions], indent=1))
    return res


def _task(args: tuple) -> dict:
    """One instance per fresh process: seeded, memory-capped, in its own working directory."""
    domain, problem_file, restarts, out_dir = args
    random.seed(SEED)
    np.random.seed(SEED)
    lim = MEM_GB * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    work = tempfile.mkdtemp(prefix=f"olam_plus_{domain}_{Path(problem_file).stem}_")
    prev = os.getcwd()
    os.chdir(work)  # Fast Downward writes output.sas / sas_plan into the CWD
    try:
        res = run_instance(domain, Path(problem_file), restarts, Path(out_dir))
    except Exception as exc:
        res = {"domain": domain, "problem": Path(problem_file).stem, "solved": False,
               "error": f"{type(exc).__name__}: {exc}"}
    finally:
        os.chdir(prev)
        shutil.rmtree(work, ignore_errors=True)
    out = Path(out_dir) / domain
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{Path(problem_file).stem}.json").write_text(json.dumps(res, indent=1))
    return res


def _instances(spec: str) -> list[tuple[str, Path]]:
    dom, _, inst = spec.partition("/")
    probs = REPO / "benchmarks" / dom / "problems"
    files = [probs / f"{inst}.pddl"] if inst else sorted(probs.glob("*.pddl"), key=w._instance_sort_key)
    return [(dom, f) for f in files]


SUMMARY_FIELDS = ("domain", "problem", "solved", "interactions", "interactions_failed", "restarts_used",
                  "wall_sec", "plan_length", "final_stop", "final_planner", "error")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("specs", nargs="*", help="domain or domain/instance (default: all 8 domains)")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("set PYTHONHASHSEED=0 (OLAM's set iteration order depends on it)")
    out = args.out.resolve()
    tasks = [(d, str(f), args.restarts, str(out)) for s in (args.specs or DOMAINS) for d, f in _instances(s)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
        for fut in as_completed([pool.submit(_task, t) for t in tasks]):
            r = fut.result()
            rows.append(r)
            print(f"[{r['domain']}/{r['problem']}] solved={r['solved']} int={r.get('interactions')} "
                  f"restarts={r.get('restarts_used')} wall={r.get('wall_sec')} {r.get('error', '')}", flush=True)
    rows.sort(key=lambda r: (DOMAINS.index(r["domain"]), w._instance_sort_key(Path(r["problem"]))))
    with (out / "olam_plus_summary.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"solved {sum(r['solved'] for r in rows)}/{len(rows)} -> {out / 'olam_plus_summary.csv'}")


if __name__ == "__main__":
    main()
