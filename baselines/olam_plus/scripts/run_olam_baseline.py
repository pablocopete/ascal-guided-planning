"""OLAM learn-then-plan baseline driver for the ASCAL-guided comparison.

Protocol (learn-then-plan):
  1. Give OLAM the empty skeleton (predicates + operator signatures) of our GT domain.
  2. Run OLAM forward from s0 on the *same* UP SequentialSimulator we use, letting it
     self-explore until it converges OR a step / wall-time budget is hit. Count every
     action-execution attempt on the simulator (one PDDLEnv.step == one interaction)
     and timestamp the run.
  3. Hand the *final* learned model + the task to a regular planner (Fast Downward).
     By default this is OLAM's OWN exploration planner (satisficing lazy_greedy over
     hff/hcea, see --final-planner), so the baseline introduces no planner OLAM does
     not already use and coverage is measured the way the AML literature reports it.
  4. Validate the produced plan on the ground-truth model (UP PlanValidator on the real
     domain). "Solved" == a GT-valid plan obtained within the total time budget.

Emits one CSV row per (domain, problem) with the interaction count and the wall-clock
split (learning / planning / total), so problem coverage can be plotted against BOTH
time and interactions. No version-space columns (this is a model-learning baseline, not
our anytime system).

Run under ``olam_env`` (same UP 1.3.0 / up-fast-downward 0.5.2 stack as ascal_env):

    conda run -n olam_env python run_olam_baseline.py \
        --domains-root ../benchmarks --domains blocks driverlog miconic satellite \
        --time-budget 1800 --max-steps 20000 --out-csv olam_baseline_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import resource
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

import unified_planning
from unified_planning.io import PDDLReader
from unified_planning.plans import SequentialPlan
from unified_planning.shortcuts import OneshotPlanner, SequentialSimulator

import importlib.util

# --- olam (OLAM is run-from-source, not vendored in this artifact) -----------
# OLAM root from --olam-root (non-empty) else OLAM_ROOT; an empty --olam-root ""
# (e.g. an unset $OLAM_ROOT) must NOT override a real OLAM_ROOT.
_olam_root = os.environ.get("OLAM_ROOT") or None
if "--olam-root" in sys.argv:
    _idx = sys.argv.index("--olam-root")
    if _idx + 1 < len(sys.argv) and sys.argv[_idx + 1]:
        _olam_root = sys.argv[_idx + 1]
if _olam_root:
    sys.path.insert(0, str(Path(_olam_root).expanduser().resolve()))
if importlib.util.find_spec("olam") is None:
    raise SystemExit(
        "error: cannot find the OLAM 'olam' package.\n"
        "  Point --olam-root (or OLAM_ROOT) at the cloned OLAM repo ROOT — the\n"
        "  directory that contains 'olam/'. Clone and build it with:\n"
        "    git clone https://github.com/LamannaLeonardo/OLAM\n"
        "    cd OLAM && git checkout 1090938 && pip install -e .\n"
        "  (the Cython extension olam/util/executability must be built)\n"
        f"  (resolved --olam-root/OLAM_ROOT = {_olam_root!r})"
    )

from olam.OLAM import OLAM
from olam.modeling.PDDLenv import PDDLEnv
from olam.util.util import del_numeric_fluents, empty_domain

# OLAM logs at DEBUG on the root logger; silence it for batch runs.
logging.disable(logging.CRITICAL)
unified_planning.shortcuts.get_environment().credits_stream = None


class _BudgetExceeded(Exception):
    """Raised inside the OLAM loop when the wall-time budget is hit."""


@dataclass
class ResultRow:
    """One CSV row: the outcome of a single benchmark instance."""
    domain: str
    problem: str
    solved: bool = False
    stop_reason: str = ""
    interactions: int = 0            # simulator action-execution attempts during learning
    interactions_failed: int = 0     # subset that were inapplicable probes
    learning_time_sec: float = 0.0
    planning_time_sec: float = 0.0
    total_time_sec: float = 0.0      # x-axis for coverage-vs-time
    learned_operators: int = 0
    n_operators: int = 0
    converged: bool = False
    plan_length: int | None = None
    plan_cost: int | None = None     # unit-cost == plan_length for these domains
    gt_valid: bool = False
    complete: int = 1
    error: str = ""
    # Path to the retained learned model (--keep-learned-domain); "" when not kept.
    learned_domain_path: str = ""
    # Which --final-planner produced plan_cost. Recorded per row because cost is only
    # comparable to C* across rows that used the same engine (opt vs satisficing).
    final_planner: str = ""
    # RNG seed this task ran under (--seed). OLAM draws from `random` in
    # learner.py:157 and PDDLenv.py:125, so a row is only reproducible with its seed.
    seed: int | None = None


# Shared suites (auto-detect unless --instances-subdir is set):
#   domains/<d>/domain.pddl          + instances/instance-*.pddl
#   domains/<d>/domain.pddl          + instances_light/instance-*.pddl
#   benchmarks/<d>/domain.pddl       + problems/problem-*.pddl
#   benchmarks/<d>/domain.pddl       + problems/instance-*.pddl
_DOMAIN_FILE_NAMES = ("domain.pddl", "domain_original.pddl")
# The final ("problems", "*.pddl") entry is a naming-agnostic fallback: the benchmarks/
# suite is not uniform (blocks/driverlog/miconic/satellite use problem-NN.pddl, while
# floortile/gold-miner/n-puzzle/rover/sokoban use instance-N.pddl). Without it,
# auto-detect finds problems/ but zero matches and raises, so those 5 domains were
# only reachable by passing --instances-subdir problems explicitly.
_INSTANCE_LAYOUTS = (
    ("instances", "instance-*.pddl"),
    ("problems", "problem-*.pddl"),
    ("problems", "*.pddl"),
)


def _resolve_domain_file(domain_dir: Path) -> Path:
    """The domain file in ``domain_dir``, trying each accepted filename in turn."""
    for name in _DOMAIN_FILE_NAMES:
        candidate = domain_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No GT domain ({' or '.join(_DOMAIN_FILE_NAMES)}) under {domain_dir}"
    )


def _instance_sort_key(path: Path) -> tuple[int, str]:
    """Order instances by their trailing integer (problem-07, instance-7 → 7).

    Falls back to lexicographic order for stems without one, so the
    naming-agnostic ``problems/*.pddl`` layout cannot crash on a stray file.
    """
    tail = path.stem.rsplit("-", 1)[-1]
    return (int(tail), "") if tail.isdigit() else (1 << 30, path.stem)


def _instance_files(
    domain_dir: Path,
    limit: int | None,
    instances_subdir: str | None = None,
) -> list[Path]:
    """List instance PDDL files under ``domain_dir``.

    If ``instances_subdir`` is set, only that subdirectory is used (glob
    ``*.pddl``). Otherwise auto-detect ``instances/instance-*.pddl``, then
    ``problems/problem-*.pddl``, then any ``problems/*.pddl``.
    """
    if instances_subdir:
        inst_dir = domain_dir / instances_subdir
        if not inst_dir.is_dir():
            raise FileNotFoundError(
                f"No {instances_subdir}/ under {domain_dir}"
            )
        files = sorted(inst_dir.glob("*.pddl"), key=_instance_sort_key)
        if not files:
            raise FileNotFoundError(f"No .pddl files in {inst_dir}")
        return files[:limit] if limit else files

    for subdir, pattern in _INSTANCE_LAYOUTS:
        inst_dir = domain_dir / subdir
        if inst_dir.is_dir():
            files = sorted(inst_dir.glob(pattern), key=_instance_sort_key)
            if files:
                return files[:limit] if limit else files
    raise FileNotFoundError(
        f"No instances ({' or '.join(p for _, p in _INSTANCE_LAYOUTS)}) "
        f"under {domain_dir}"
    )


def _install_step_counter(deadline: float | None) -> dict:
    """Monkeypatch PDDLEnv.step to count interactions and enforce a wall-time deadline.

    Returns a mutable counter dict; call _restore_step() with the saved original when done.
    """
    counter = {"n": 0, "fail": 0, "orig": PDDLEnv.step}

    def _counting_step(self, action):
        """Wrapper around ``PDDLEnv.step`` that bills one GT action attempt.

        ``step`` is OLAM's single execution choke point, so patching it here is what
        makes the interaction count comparable with the ASCAL arms; it also enforces
        the wall-clock budget mid-episode.
        """
        if deadline is not None and time.perf_counter() > deadline:
            raise _BudgetExceeded()
        counter["n"] += 1
        out = counter["orig"](self, action)
        if out[0] is None:
            counter["fail"] += 1
        return out

    PDDLEnv.step = _counting_step
    return counter


def _restore_step(counter: dict) -> None:
    """Undo the ``PDDLEnv.step`` patch installed to count GT actions."""
    PDDLEnv.step = counter["orig"]


# Why each run ended. `no_plan` is the one worth reading carefully: it does NOT mean the
# task is unsolvable, only that the final planner refuted the model OLAM had learned.
_STOP_MSGS = {
    "converged": "OLAM converged (no operator admits a refinement plan) and the task was solved",
    "solved": "final planner produced a GT-valid plan on the learned model",
    "no_plan": "final planner found NO plan on the learned model "
               "(the learned model, not the task, is what was refuted)",
    "plan_invalid_on_gt": "a plan was found but replaying it on the GT model failed",
    "max_steps": "hit --max-steps without converging",
    "timeout": "wall-clock budget exhausted",
    "memory_limit": "per-process memory limit (RLIMIT_AS) reached",
    "driver_error": "the wrapper raised before OLAM could finish (see the error column)",
}


class _TaskLog:
    """Line-buffered per-instance log, or a no-op when no path is given.

    Written incrementally and flushed per line so that a task killed outright -- by the
    OOM killer, a Slurm cancellation, or a crash -- still leaves the phase it died in on
    disk. The CSV row alone cannot do that: it is only written once the task returns.
    """

    def __init__(self, path: Path | None, header: dict | None = None):
        """Open the per-instance log and write its provenance header."""
        self._fp = None
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = path.open("w", encoding="utf-8", buffering=1)
        self.emit(f"# start_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
        self.emit(f"# argv: {' '.join(sys.argv)}")
        if header:
            self.emit("[config] " + json.dumps(header, sort_keys=True))

    def emit(self, line: str) -> None:
        """Append one line to the per-instance log."""
        if self._fp is not None:
            self._fp.write(line + "\n")

    def stop(self, reason: str, detail: str = "") -> None:
        """Record why the run stopped, in the shared ``[stop]`` log format."""
        self.emit(f"[stop] {reason}: {detail or _STOP_MSGS.get(reason, '')}")

    def close(self) -> None:
        """Stamp the end-of-run marker and close the log file."""
        if self._fp is not None:
            self.emit(f"# end_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
            self._fp.close()
            self._fp = None


def _append_stop_line(log_path: Path | None, reason: str, detail: str = "") -> None:
    """Append a terminal ``[stop]`` line to an existing log, best effort.

    ``memory_limit`` and ``driver_error`` are decided in ``_run_task``, outside the
    scope that owns the log handle, so without this an OOM-killed task leaves a log
    that stops mid-phase with no reason recorded.
    """
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[stop] {reason}: {detail or _STOP_MSGS.get(reason, '')}\n")
            handle.write(f"# end_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    except OSError:
        pass  # logging must never mask the original failure


# --final-planner choices for the FINAL plan (Phase 2). Default is olam-internal:
# reusing OLAM's own exploration planner keeps the baseline free of any planner we
# introduced, which is the configuration the AML literature reports (coverage under a
# satisficing planner). The optimal engine remains selectable for cost studies.
FINAL_PLANNER_CHOICES = (
    "olam-internal",       # OLAM's own lazy_greedy([hff,hcea], preferred=[...])
    "lama-first",          # FD's default satisficing alias (FF + landmark count)
    "fast-downward",       # legacy alias for lama-first (kept for older run scripts)
    "fast-downward-opt",   # astar(lmcut()), optimality-guaranteed
)
DEFAULT_FINAL_PLANNER = "olam-internal"


def _final_planner_kwargs(name: str, olam: OLAM, budget_sec: float) -> dict:
    """Build ``OneshotPlanner(**kwargs)`` for the Phase-2 plan on the learned model.

    ``olam-internal`` is read off ``olam.PLANNER_CFG`` (set in ``OLAM.__init__``,
    ``olam/OLAM.py:125``) rather than copied here, so the final plan cannot drift from
    the config upstream actually uses during learning. Only the FD *search* time limit
    is lifted: upstream's value is ``--planner-timeout``, a per-subproblem budget for
    the refinement problems of the learning loop, not a budget for the real task.
    """
    if name == "olam-internal":
        params = dict(olam.PLANNER_CFG["params"])
        params["fast_downward_search_time_limit"] = f"{max(1, int(budget_sec))}s"
        return {"name": olam.PLANNER_CFG["name"], "params": params}
    if name in ("lama-first", "fast-downward"):
        return {"name": "fast-downward"}
    if name == "fast-downward-opt":
        return {"name": "fast-downward-opt"}
    raise ValueError(f"unknown --final-planner: {name!r}")


def run_one(domain: str, domain_file: Path, problem_file: Path,
            *, time_budget: float, max_steps: int, planner_timeout: int,
            final_planner: str = DEFAULT_FINAL_PLANNER,
            learned_domain_dir: Path | None = None,
            plan_path: Path | None = None,
            log: "_TaskLog | None" = None) -> ResultRow:
    """Run OLAM on a single instance and return its result row.

    Learns from scratch on this instance, then plans on the learned model and
    validates the plan on the ground truth, mirroring how the ASCAL arms are scored.
    """
    row = ResultRow(domain=domain, problem=problem_file.stem,
                    final_planner=final_planner)
    log = log or _TaskLog(None)

    # --- Ground-truth task (our simulator == OLAM's simulator: same UP stack) ---
    gt_problem = del_numeric_fluents(
        PDDLReader().parse_problem(str(domain_file), str(problem_file))
    )
    row.n_operators = len(gt_problem.actions)

    # --- Empty skeleton input for OLAM (predicates + operator signatures only) ---
    # Unique temp path per task: empty_domain() defaults to a fixed 'empty.pddl' in CWD,
    # which would race across parallel workers (--max-jobs > 1).
    _fd, empty_path = tempfile.mkstemp(prefix=f"olam_empty_{domain}_", suffix=".pddl")
    os.close(_fd)
    empty_domain(str(domain_file), empty_domain_path=empty_path)
    try:
        olam = OLAM(empty_path, planning_timeout=planner_timeout)
    finally:
        if os.path.exists(empty_path):
            os.remove(empty_path)

    # --- Phase 1: learn forward from s0, counting + timing interactions ---
    start = time.perf_counter()
    deadline = start + time_budget
    counter = _install_step_counter(deadline)
    log.emit("[phase] learning start")
    try:
        learned_domain_str, _traj = olam.run(SequentialSimulator(gt_problem),
                                              max_steps=max_steps)
        row.converged = len(olam.learned_operators) == row.n_operators
        row.stop_reason = "converged" if row.converged else "max_steps"
    except _BudgetExceeded:
        # Salvage the partial model learned so far (learn-then-plan at the budget cut).
        learned_domain_str = _dump_current_model(olam)
        row.stop_reason = "timeout"
    except MemoryError:
        row.interactions = counter["n"]
        row.interactions_failed = counter["fail"]
        row.learned_operators = len(olam.learned_operators)
        row.learning_time_sec = round(time.perf_counter() - start, 3)
        row.total_time_sec = row.learning_time_sec
        row.stop_reason = "memory_limit"
        row.error = "MemoryError: per-process memory limit reached"
        log.emit(f"[learning] interactions={row.interactions} failed={row.interactions_failed} "
                 f"elapsed={row.learning_time_sec}s")
        log.stop("memory_limit")
        return row
    finally:
        _restore_step(counter)
        if row.stop_reason != "memory_limit":
            row.interactions = counter["n"]
            row.interactions_failed = counter["fail"]
            row.learned_operators = len(olam.learned_operators)
            row.learning_time_sec = round(time.perf_counter() - start, 3)
    log.emit(f"[learning] interactions={row.interactions} failed={row.interactions_failed} "
             f"learned_operators={row.learned_operators}/{row.n_operators} "
             f"converged={row.converged} elapsed={row.learning_time_sec}s "
             f"phase_stop={row.stop_reason}")

    # --- Phase 2: plan the ORIGINAL task with the LEARNED model ---
    remaining = time_budget - row.learning_time_sec
    if remaining <= 0:
        row.stop_reason = "timeout"
        row.total_time_sec = row.learning_time_sec
        log.stop("timeout", "budget exhausted during learning; no planning attempted")
        return row

    # Unique temp path per task (was keyed only by domain → raced across instances).
    _fd, _learned = tempfile.mkstemp(prefix=f"olam_learned_{domain}_", suffix=".pddl")
    os.close(_fd)
    learned_path = Path(_learned)
    learned_path.write_text(learned_domain_str)
    plan = None
    t_plan = time.perf_counter()
    try:
        learned_problem = PDDLReader().parse_problem(str(learned_path), str(problem_file))
        # Cap the final plan at the budget left after learning. Without a timeout the
        # task could overrun --time-budget entirely, and row.solved would then reject a
        # plan the driver had already paid for (audit item B5).
        with OneshotPlanner(**_final_planner_kwargs(final_planner, olam, remaining)) as planner:
            res = planner.solve(learned_problem, timeout=remaining)
        plan = res.plan
    except Exception as exc:  # planner/parse failure on a partial model is a non-solve
        row.error = f"{type(exc).__name__}: {exc}"
    finally:
        row.planning_time_sec = round(time.perf_counter() - t_plan, 3)
        # Keep the learned model when asked: on a `no_plan` row it is the only
        # artifact that distinguishes premature convergence (OLAM declared an
        # operator learned because `plan_for_operator` found no refinement plan)
        # from a genuinely hard task or a defect in our own export. Without it,
        # "OLAM converged but could not plan" can only be inferred, never checked.
        if learned_domain_dir is not None:
            kept = learned_domain_dir / domain / f"{problem_file.stem}.pddl"
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                kept.write_text(learned_domain_str, encoding="utf-8")
                row.learned_domain_path = str(kept)
            except OSError as exc:  # diagnostics must never fail the run
                print(f"warn: could not keep learned domain for {domain}/{problem_file.stem}: {exc}",
                      file=sys.stderr)
        if learned_path.exists():
            learned_path.unlink()

    row.total_time_sec = round(row.learning_time_sec + row.planning_time_sec, 3)
    log.emit(f"[planning] plan_found={plan is not None} elapsed={row.planning_time_sec}s"
             + (f" error={row.error}" if row.error else ""))
    if row.learned_domain_path:
        log.emit(f"[learned_domain] {row.learned_domain_path}")

    if plan is None:
        if not row.stop_reason or row.stop_reason == "converged":
            row.stop_reason = "no_plan"
        log.emit("[interactions] " + json.dumps(
            {"pddlenv_steps": row.interactions, "failed": row.interactions_failed}))
        log.stop(row.stop_reason)
        return row
    row.plan_length = len(plan.actions)
    row.plan_cost = len(plan.actions)  # unit cost

    # Persist the final plan as [{"action", "params"}, ...] (same schema as MG/NOAM) so
    # validate_plans.py can replay it on an independent simulator at end of run. The
    # params are object names, rebindable to the GT problem exactly as _validate_on_gt does.
    if plan_path is not None:
        plan_json = [
            {"action": ai.action.name,
             "params": [o.object().name for o in ai.actual_parameters]}
            for ai in plan.actions
        ]
        try:
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan_json, indent=2) + "\n", encoding="utf-8")
            log.emit(f"[plan_saved] {plan_path.name} steps={len(plan_json)}")
        except OSError as exc:  # diagnostics must never fail the run
            log.emit(f"[plan_saved] FAILED: {type(exc).__name__}: {exc}")

    # --- Phase 3: validate the plan on the GROUND-TRUTH model ---
    row.gt_valid = _validate_on_gt(gt_problem, plan)
    row.solved = row.gt_valid and row.total_time_sec <= time_budget
    if row.solved:
        row.stop_reason = row.stop_reason if row.stop_reason in ("converged",) else "solved"
    elif plan is not None and not row.gt_valid:
        row.stop_reason = "plan_invalid_on_gt"
    log.emit(f"[gt_replay] valid={row.gt_valid} plan_length={row.plan_length} "
             f"solved={row.solved} total={row.total_time_sec}s")
    log.emit("[interactions] " + json.dumps(
        {"pddlenv_steps": row.interactions, "failed": row.interactions_failed}))
    log.stop(row.stop_reason)
    return row


def _dump_current_model(olam: OLAM) -> str:
    """Serialize OLAM's current (possibly partial) learned domain to a PDDL string.

    Mirrors the tail of OLAM.run(): add a dummy effect so PDDLWriter accepts operators
    with no learned effects yet, then strip it out.
    """
    from unified_planning.model import Fluent
    from unified_planning.shortcuts import BoolType
    from unified_planning.io import PDDLWriter

    domain = olam.domain.clone()
    dummy = Fluent("dummy", BoolType())
    for a in domain.actions:
        a.add_effect(dummy, True)
    return PDDLWriter(domain).get_domain().replace("(dummy)", "")


def _validate_on_gt(gt_problem, plan: SequentialPlan) -> bool:
    """Replay a plan on the ground-truth simulator, matching by name.

    The FD plan is bound to the *learned* problem's Action/Object instances, so we
    cannot hand it straight to a validator over the GT problem (object identity differs).
    We rebind each step to the GT problem by name and step the GT SequentialSimulator,
    then confirm the goal holds — the same independent replay our own runs use.
    """
    from unified_planning.plans import ActionInstance
    name_to_action = {a.name: a for a in gt_problem.actions}
    name_to_obj = {o.name: o for o in gt_problem.all_objects}
    sim = SequentialSimulator(gt_problem)
    state = sim.get_initial_state()
    try:
        for ai in plan.actions:
            act = name_to_action.get(ai.action.name)
            if act is None:
                return False
            params = tuple(name_to_obj[o.object().name] for o in ai.actual_parameters)
            gt_ai = ActionInstance(act, params)
            if not sim.is_applicable(state, gt_ai):
                return False
            state = sim.apply(state, gt_ai)
            if state is None:
                return False
        return sim.is_goal(state)
    except (KeyError, ValueError):
        return False


def _run_task(task: dict) -> ResultRow:
    """Top-level worker entry point for the process pool (must be picklable).

    Runs one (domain, problem) task, converting any failure into a result row so a
    single crashing task never takes down a pool worker.
    """
    domain, problem_file = task["domain"], Path(task["problem_file"])
    t0 = time.perf_counter()
    # Run each task in its own working directory: Fast Downward (called by OLAM's
    # learning loop and by our final planner) drops output.sas / sas_plan into the CWD,
    # so concurrent workers sharing a CWD corrupt each other's learning and plans.
    # All paths handed to run_one are absolute, so chdir is safe.
    prev_cwd = os.getcwd()
    # Seed per task, inside the worker process. OLAM draws from `random` (learner.py:157
    # random.choices over ambiguous object types; PDDLenv.py:125 partial observability)
    # and upstream main.py:44-45 seeds `random` + numpy per domain — our wrapper seeded
    # nothing, so runs were not reproducible. Seeding here rather than in the parent is
    # what makes it work under max_tasks_per_child=1: every task gets its own process,
    # and each must be seeded identically to be replayable in isolation.
    seed = task.get("seed")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    log_dir = task.get("log_dir")
    log_path = Path(log_dir) / domain / f"{problem_file.stem}.log" if log_dir else None
    # Co-locate the final plan with the log so a solved run leaves a replayable artifact.
    plan_path = log_path.with_suffix(".plan.json") if log_path is not None else None
    log: _TaskLog | None = None
    workdir = tempfile.mkdtemp(prefix=f"olam_work_{domain}_{problem_file.stem}_")
    try:
        mem_gb = task.get("mem_limit_gb")
        if mem_gb is not None:
            limit = int(float(mem_gb) * 1024**3)
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        os.chdir(workdir)
        learned_dir = task.get("learned_domain_dir")
        log = _TaskLog(log_path, header={
            "domain": domain, "problem": problem_file.stem,
            "time_budget": task["time_budget"], "max_steps": task["max_steps"],
            "planner_timeout": task["planner_timeout"],
            "final_planner": task["final_planner"],
            "mem_limit_gb": task.get("mem_limit_gb"),
            "seed": seed,
        })
        row = run_one(domain, Path(task["domain_file"]), problem_file,
                      time_budget=task["time_budget"], max_steps=task["max_steps"],
                      planner_timeout=task["planner_timeout"],
                      final_planner=task["final_planner"],
                      learned_domain_dir=Path(learned_dir) if learned_dir else None,
                      plan_path=plan_path,
                      log=log)
        row.seed = seed
    except MemoryError:
        row = ResultRow(
            domain=domain,
            problem=problem_file.stem,
            error="MemoryError: per-process memory limit reached",
            stop_reason="memory_limit",
            final_planner=task["final_planner"],
            seed=seed,
        )
        # Use the OPEN handle when we have one: _append_stop_line opens a second
        # handle, and the still-open "w" handle would then rewrite over it at close().
        if log is not None:
            log.stop("memory_limit")
        else:
            _append_stop_line(log_path, "memory_limit")
    except Exception as exc:  # never let one task kill its worker
        row = ResultRow(domain=domain, problem=problem_file.stem,
                        error=f"{type(exc).__name__}: {exc}", stop_reason="driver_error",
                        final_planner=task["final_planner"], seed=seed)
        detail = f"{type(exc).__name__}: {exc}"
        if log is not None:
            log.stop("driver_error", detail)
        else:
            _append_stop_line(log_path, "driver_error", detail)
    finally:
        if log is not None:
            log.close()
        os.chdir(prev_cwd)
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"[{domain}/{problem_file.stem}] solved={row.solved} "
          f"interactions={row.interactions} total={row.total_time_sec}s "
          f"stop={row.stop_reason} ({time.perf_counter()-t0:.1f}s wall)", flush=True)
    return row


def _read_existing_rows(path: Path) -> list[dict]:
    """Read an existing summary CSV for --resume, tolerating a truncated last line.

    A run killed mid-write can leave a partial final row; that row is dropped rather
    than resumed from, so the task is simply re-run.
    """
    try:
        with path.open(newline="") as handle:
            rows = [r for r in csv.DictReader(handle)
                    if r.get("domain") and r.get("problem")]
    except OSError as exc:
        raise SystemExit(f"error: --resume could not read {path}: {exc}") from exc
    return rows


def _rewrite_sorted(path: Path, fieldnames: list[str], rows: list[dict],
                    domain_order: list[str]) -> None:
    """Rewrite the summary CSV in (domain, instance) order via a temp file + replace.

    Written atomically so an interruption during the rewrite cannot destroy the
    incremental rows already on disk.
    """
    rank = {d: i for i, d in enumerate(domain_order)}

    def key(row: dict) -> tuple:
        """Sort key placing rows in suite order, then natural instance order."""
        return (rank.get(row["domain"], len(rank)),
                _instance_sort_key(Path(str(row["problem"]))))

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=key):
            writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def main() -> None:
    """CLI entry point: run the OLAM baseline over a domain suite and write the summary CSV."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--olam-root", default=None,
                    help="Path to the cloned OLAM repo root (the directory containing "
                         "'olam/'). Defaults to $OLAM_ROOT. OLAM is not vendored in this "
                         "artifact; see baselines/olam/README.md.")
    ap.add_argument("--domains-root", default=None,
                    help="Suite root; layout auto-detected: <domain>/domain.pddl plus "
                         "instances/instance-*.pddl, problems/problem-*.pddl, or any "
                         "problems/*.pddl (the benchmarks/ suite mixes the last two). "
                         "Default: <repo>/benchmarks, resolved from this file's location.")
    ap.add_argument("--domains", nargs="+", default=None,
                    help="Subdirectory names under --domains-root (e.g. blocksworld, "
                         "or blocks/driverlog for the benchmarks/ suite). "
                         "Required unless --task-domain/--task-problem (Slurm one-shot).")
    ap.add_argument("--task-domain", default=None,
                    help="Single-task mode (Slurm): domain name under --domains-root.")
    ap.add_argument("--task-problem", default=None,
                    help="Single-task mode: problem path under the domain "
                         "(e.g. instances/instance-1.pddl).")
    ap.add_argument("--out-json", default=None,
                    help="Single-task mode: write one ResultRow as JSON to this path.")
    ap.add_argument("--skip-if-done", action="store_true",
                    help="Single-task mode: exit 0 if --out-json already exists "
                         "and parses as JSON with a 'domain' field.")
    ap.add_argument("--instances-subdir", default=None, metavar="NAME",
                    help="Instance subdirectory under each domain "
                         "(e.g. instances_light). Default: auto-detect "
                         "instances/ then problems/.")
    ap.add_argument("--instances-per-domain", type=int, default=None)
    ap.add_argument("--time-budget", type=float, default=1800.0,
                    help="Total wall-clock budget per task (learning + planning), seconds. "
                         "Exhaustion is logged as stop_reason=timeout.")
    ap.add_argument("--mem-limit-gb", type=float, default=None,
                    help="Per-process virtual-memory cap (RLIMIT_AS, GiB). "
                         "Exceeding it logs stop_reason=memory_limit.")
    ap.add_argument("--log-dir", default=None, metavar="DIR",
                    help="Write a per-instance log to DIR/<domain>/<problem>.log, ending in a "
                         "[stop] <reason> line. Written incrementally, so a task killed by the "
                         "OOM killer or a scheduler still leaves the phase it died in on disk "
                         "(the CSV row is only written if the task returns).")
    ap.add_argument("--keep-learned-domain", nargs="?", const="", default=None,
                    metavar="DIR",
                    help="Retain the model OLAM learned, as DIR/<domain>/<problem>.pddl "
                         "(default: <out-dir>/learned_domains). On a stop_reason=no_plan "
                         "row this is the only artifact that separates premature "
                         "convergence from a genuinely hard task or an export defect; "
                         "the file is otherwise deleted after the final planner call. "
                         "The path is recorded in the learned_domain_path column.")
    ap.add_argument("--max-steps", type=int, default=20000,
                    help="Hard cap on OLAM exploration steps per task")
    ap.add_argument("--planner-timeout", type=int, default=30,
                    help="Per-plan FD timeout inside OLAM's learning loop, seconds")
    ap.add_argument("--final-planner", default=DEFAULT_FINAL_PLANNER,
                    choices=list(FINAL_PLANNER_CHOICES),
                    help="UP engine for the FINAL plan (Phase 2, after OLAM converges). "
                         "'olam-internal' (default) reuses OLAM's OWN exploration "
                         "planner, lazy_greedy([hff,hcea], preferred=[hff,hcea]) read "
                         "off olam.PLANNER_CFG — satisficing, and introduces no planner "
                         "OLAM does not already use. 'lama-first' (alias "
                         "'fast-downward') is FD's default satisficing config, a "
                         "stronger reference but with landmark heuristics OLAM never "
                         "uses. 'fast-downward-opt' = astar(lmcut()), "
                         "optimality-guaranteed; use it only for cost studies against "
                         "C*, and note the arm it is compared to must also be optimal.")
    ap.add_argument("--seed", type=int, default=0,
                    help="RNG seed applied per task, in the worker process. OLAM draws "
                         "from `random` (learner.py:157, PDDLenv.py:125) and upstream "
                         "main.py seeds random+numpy per domain, so without this a run "
                         "is not reproducible. Also set PYTHONHASHSEED in the "
                         "environment: OLAM iterates over sets, which this cannot fix "
                         "(the interpreter hash seed is fixed before startup). "
                         "Recorded in the seed column. Default 0.")
    ap.add_argument("--resume", action="store_true",
                    help="Skip (domain, problem) pairs already present in the output "
                         "CSV, and append to it instead of truncating. Rows are written "
                         "incrementally as tasks finish, so a run killed at hour 40 of "
                         "45 keeps its completed rows and can be restarted in place.")
    ap.add_argument("--out-csv", default="olam_baseline_summary.csv",
                    help="Output CSV path (absolute or relative to CWD)")
    ap.add_argument("--out-dir", default=None,
                    help="If set, write --out-csv's basename into this directory "
                         "(created if absent); convenient for our results/ tree")
    ap.add_argument("--max-jobs", type=int, default=1,
                    help="Number of tasks to run in parallel (process pool). Each job "
                         "also spawns Fast Downward, so size max_jobs to the machine's "
                         "cores and RAM. Default 1 (sequential).")
    args = ap.parse_args()

    # Default to <repo>/benchmarks derived from this file, not from the caller's CWD:
    # this driver lives at baselines/olam/scripts/, so a CWD-relative default resolves
    # somewhere different for every invocation.
    root = (Path(args.domains_root).resolve() if args.domains_root
            else (Path(__file__).resolve().parents[3] / "benchmarks"))

    # Resolve --keep-learned-domain to an ABSOLUTE path: _run_task chdirs into a temp
    # workdir that is rmtree'd on exit, so a relative target would be silently discarded.
    learned_domain_dir: str | None = None
    if args.keep_learned_domain is not None:
        base = args.keep_learned_domain or str(Path(args.out_dir or ".") / "learned_domains")
        learned_domain_dir = str(Path(base).resolve())
    # Same reason as above: _run_task chdirs into a temp workdir that is rmtree'd.
    log_dir = str(Path(args.log_dir).resolve()) if args.log_dir else None

    # --- Slurm / one-shot path: one (domain, problem) → one JSON ---
    if args.task_domain or args.task_problem or args.out_json:
        if not (args.task_domain and args.task_problem and args.out_json):
            raise SystemExit(
                "error: single-task mode needs --task-domain, --task-problem, "
                "and --out-json together"
            )
        out_json = Path(args.out_json)
        if args.skip_if_done and out_json.is_file():
            try:
                prev = json.loads(out_json.read_text(encoding="utf-8"))
                if prev.get("domain"):
                    print(f"[olam] skip (complete): {out_json}", flush=True)
                    return
            except (OSError, json.JSONDecodeError):
                pass
        domain_dir = root / args.task_domain
        if not domain_dir.is_dir():
            raise FileNotFoundError(f"No domain dir: {domain_dir}")
        domain_file = _resolve_domain_file(domain_dir)
        problem_file = (domain_dir / args.task_problem).resolve()
        if not problem_file.is_file():
            raise FileNotFoundError(f"No problem file: {problem_file}")
        row = _run_task({
            "domain": args.task_domain,
            "domain_file": str(domain_file),
            "problem_file": str(problem_file),
            "time_budget": args.time_budget,
            "max_steps": args.max_steps,
            "planner_timeout": args.planner_timeout,
            "final_planner": args.final_planner,
            "seed": args.seed,
            "mem_limit_gb": args.mem_limit_gb,
            "learned_domain_dir": learned_domain_dir,
            "log_dir": log_dir,
        })
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(asdict(row), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_json}  solved={row.solved}", flush=True)
        return

    if not args.domains:
        raise SystemExit("error: --domains is required unless using single-task mode")

    # Build the flat task list (one entry per (domain, instance)).
    tasks: list[dict] = []
    for domain in args.domains:
        domain_dir = root / domain
        if not domain_dir.is_dir():
            raise FileNotFoundError(f"No domain dir: {domain_dir}")
        domain_file = _resolve_domain_file(domain_dir)
        for problem_file in _instance_files(
            domain_dir,
            args.instances_per_domain,
            instances_subdir=args.instances_subdir,
        ):
            tasks.append({
                "domain": domain,
                "domain_file": str(domain_file),
                "problem_file": str(problem_file),
                "time_budget": args.time_budget,
                "max_steps": args.max_steps,
                "planner_timeout": args.planner_timeout,
                "final_planner": args.final_planner,
                "seed": args.seed,
                "mem_limit_gb": args.mem_limit_gb,
                "learned_domain_dir": learned_domain_dir,
                "log_dir": log_dir,
            })

    out = Path(args.out_csv)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / out.name

    # --- Resume: drop tasks already recorded, and keep their rows for the final sort ---
    done_rows: list[dict] = []
    if args.resume and out.is_file():
        done_rows = _read_existing_rows(out)
        done_keys = {(r["domain"], r["problem"]) for r in done_rows}
        before = len(tasks)
        tasks = [t for t in tasks
                 if (t["domain"], Path(t["problem_file"]).stem) not in done_keys]
        print(f"[resume] {out} has {len(done_keys)} completed task(s); "
              f"skipping {before - len(tasks)}, running {len(tasks)}", flush=True)
    if not tasks:
        print(f"[resume] nothing left to run; {out} is complete", flush=True)
        return

    # Rows are written as each task finishes, not batched at the end: a 180-task run at
    # T=3600 spans ~45 h, and the previous write-once-at-exit behaviour meant a run
    # killed near the end produced NO csv at all (the per-instance logs survived, but the
    # summary did not). Append mode + flush per row makes the file valid at all times.
    fieldnames = [f.name for f in fields(ResultRow)]
    append = args.resume and out.is_file() and bool(done_rows)
    rows: list[ResultRow] = []
    with out.open("a" if append else "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not append:
            writer.writeheader()
            handle.flush()

        def _record(row: ResultRow) -> None:
            """Append one finished row to the CSV, flushing so partial runs stay readable."""
            rows.append(row)
            writer.writerow(asdict(row))
            handle.flush()
            os.fsync(handle.fileno())

        if args.max_jobs <= 1:
            for task in tasks:
                _record(_run_task(task))
        else:
            # One fresh process per task (max_tasks_per_child=1): UP's global Environment
            # singleton accumulates name registries, so a reused worker would bleed state
            # across tasks of different domains ("<action> does not correspond to any
            # item"). The parent only globs paths, so each forked child starts clean.
            with ProcessPoolExecutor(max_workers=args.max_jobs,
                                     max_tasks_per_child=1) as pool:
                futures = [pool.submit(_run_task, t) for t in tasks]
                for fut in as_completed(futures):
                    _record(fut.result())

    # The incremental file is in completion order; rewrite it in (domain, instance) order
    # now that the run finished. A crash skips this and leaves the unsorted-but-complete
    # rows on disk, which is the point.
    _rewrite_sorted(out, fieldnames, done_rows + [asdict(r) for r in rows], args.domains)

    # Count over this run's rows AND any resumed from a previous one, so the headline
    # reflects the file on disk rather than only the tasks this invocation executed.
    n_solved = (sum(1 for r in rows if r.solved)
                + sum(1 for r in done_rows if r.get("solved") == "True"))
    n_total = len(rows) + len(done_rows)
    print(f"\nWrote {out}  ({n_solved}/{n_total} solved)")


if __name__ == "__main__":
    main()
