"""NOAM baseline driver for the ASCAL-guided comparison -- two protocols.

Every action execution on the GT simulator == one interaction (the locked baseline
unit); counted by wrapping ``IPCAgent.observe``, NOAM's single
action-execution choke point (used by both plan execution and exploration). NOAM's
internal planning goes through Fast Downward via the UP adapter
(``up_fd_solver.UPFastDownwardSolver``), so NO Metric-FF / ENHSP is needed.

``--protocol cascade-loop`` (default) -- interleaved, matches ``experiments/DMVP/``
  NOAM is a tier cascade (safe -> optimistic -> explore) that plans on a learned model,
  executes on GT and feeds the trace back: structurally Algorithms 1-2, not
  learn-then-plan. Upstream's ``try_to_solve_problem`` runs that cascade ONCE per
  episode and, when it falls through to exploration, ends the episode WITHOUT
  re-planning -- it is written for a curriculum where episode N+1 opens with what
  1..N learned. Per-instance, that hands every task NOAM's episode-1 behaviour, whose
  safe model is unsolvable by construction (no effects learned yet).

  This protocol supplies the missing outer loop: one persistent learner, call the
  cascade until the goal is reached on GT / the wall budget or iteration cap is spent.
  ``solved`` is then NOAM's own GT-executed goal, exactly as DMVP ``stop_reason="goal"``.
  Restart semantics match too: DMVP's ``--carry-state`` is off by default and NOAM
  re-derives the initial state from the PDDL on every call.

``--protocol learn-then-plan`` -- the original OLAM-style protocol, kept for
  comparison against the interleaved one
  1. One NOAM episode from s0 (its cascade fires once, then explores).
  2. Take the FINAL learned *safe* (sound) model and plan the ORIGINAL task with
     ``fast-downward-opt`` (astar(lmcut)).
  3. Validate that plan on the GT model. ``solved`` == GT-valid optimal plan.
  Because of the missing re-plan above, step 2 is doing work NOAM itself never does:
  it lifted coverage from 26/80 (NOAM's own) to 77/80. Under ``cascade-loop`` the same
  replan is kept only as the post-loop DIAGNOSTIC, mirroring DMVP's
  ``[sound model post-loop]`` line -- reported, never the headline.

Mirrors ``baselines/olam_plus/scripts/run_olam_baseline.py`` (CSV schema, GT validation, Slurm
single-task + ``--max-jobs`` infra). With ``--log-dir`` the cascade loop also writes
one ``<domain>/<problem>.log`` per task carrying the same log tags the DMVP
driver emits (``[online loop]``, ``[cascade_stats]``, ``[interactions]``,
``[stop]``), so one parser reads both systems' logs.

Requires the NOAM source tree on the path -- pass ``--noam-root /path/to/clone`` (or
set ``NOAM_ROOT``); the repo is not a pip package. Install deps with ``noam_env.yml``:

    conda env create -f noam_env.yml            # creates env 'noam_env'
    conda run -n noam_env python run_noam_baseline.py \
        --noam-root ~/numeric-online-action-model-learning \
        --domains-root ../benchmarks --domains blocks driverlog miconic satellite \
        --max-jobs 4 --out-csv noam_cascade_loop_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import resource
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path


# --- Bootstrap the NOAM source tree + this file's dir onto sys.path BEFORE importing
#     sam_learning (NOAM is run-from-source, not pip-installed). ------------------------
def _bootstrap_paths() -> None:
    # NOAM root from --noam-root (non-empty) else NOAM_ROOT; an empty --noam-root ""
    # (e.g. an unset $NOAM_ROOT) must NOT override a real NOAM_ROOT.
    """Put the NOAM clone on ``sys.path`` from ``--noam-root`` or ``NOAM_ROOT``.

    NOAM is run from source rather than installed, and this must happen before the
    first NOAM import, hence a module-level call rather than work inside ``main``.
    """
    noam_root = os.environ.get("NOAM_ROOT") or None
    if "--noam-root" in sys.argv:
        idx = sys.argv.index("--noam-root")
        if idx + 1 < len(sys.argv) and sys.argv[idx + 1]:
            noam_root = sys.argv[idx + 1]
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # for up_fd_solver
    if noam_root:
        sys.path.insert(0, str(Path(noam_root).expanduser().resolve()))
    if importlib.util.find_spec("sam_learning") is None:
        raise SystemExit(
            "error: cannot find the NOAM 'sam_learning' package.\n"
            "  Point --noam-root (or NOAM_ROOT) at the cloned NOAM repo ROOT — the\n"
            "  directory that contains 'sam_learning/'. Clone it with:\n"
            "    git clone https://github.com/SPL-BGU/numeric-online-action-model-learning\n"
            f"  (resolved --noam-root/NOAM_ROOT = {noam_root!r})"
        )


_bootstrap_paths()

import logging

logging.disable(logging.CRITICAL)  # NOAM logs verbosely at DEBUG; silence for batch runs

from pddl_plus_parser.lisp_parsers import DomainParser, ProblemParser
from pddl_plus_parser.models import State
from sam_learning.core import EpisodeInfoRecord
from sam_learning.core.online_learning_agents import IPCAgent
import sam_learning.core.online_learning_agents.ipc_agent as _ipc_mod
from sam_learning.learners import NumericOnlineActionModelLearner
import sam_learning.learners.noam_algorithm as _noam_mod
import sam_learning.learners.semi_online_learning_algorithm as _semi_mod
from sam_learning.core.online_learning.online_utilities import (
    construct_safe_action_model,
    export_learned_domain,
    create_plan_actions,
)
from utilities import LearningAlgorithmType

from up_fd_solver import UPFastDownwardSolver

PROTOCOLS = ("cascade-loop", "learn-then-plan")


@dataclass
class ResultRow:
    """One CSV row: the outcome of a single benchmark instance."""
    domain: str
    problem: str
    protocol: str = ""
    solved: bool = False
    solved_via: str = ""             # safe | optimistic | explore | post_hoc_replan
    stop_reason: str = ""
    outer_iterations: int = 0        # cascade-loop only (DMVP `n_outer`)
    interactions: int = 0            # simulator action executions during learning
    interactions_failed: int = 0     # subset that were inapplicable probes
    learning_time_sec: float = 0.0
    planning_time_sec: float = 0.0
    total_time_sec: float = 0.0
    learned_operators: int = 0       # actions executed successfully >=1 time
    n_operators: int = 0
    all_actions_exercised: bool = False  # every operator executed successfully >=1 time
    safe_solve_calls: int = 0        # cascade tier stats (DMVP `[cascade_stats]`)
    safe_solved: int = 0
    optimistic_solve_calls: int = 0
    optimistic_solved: int = 0
    # The plan NOAM itself executed on GT. None when the goal was reached by
    # exploration (solved_via=explore): there is no plan, and back-filling the
    # post-loop OPTIMAL plan's length here would silently mix two different costs.
    plan_length: int | None = None
    plan_cost: int | None = None     # unit cost == plan_length for these domains
    gt_valid: bool = False
    post_plan_found: bool = False    # post-loop safe-model replan: FD found a plan
    post_goal_on_gt: bool = False    # ... and it reached the goal on GT (diagnostic)
    post_plan_cost: int | None = None  # that plan's cost -- OPTIMAL, kept separate
    complete: int = 1
    error: str = ""
    noam_goal_reached: bool = False  # did NOAM's own cascade reach the GT goal


@dataclass
class RunConfig:
    """Per-task protocol settings (picklable; travels to pool workers as a dict)."""

    protocol: str = "cascade-loop"
    # cascade-loop: successful exploration steps per OUTER ITERATION (upstream's own
    # per-episode default). learn-then-plan: the single episode's whole budget.
    episode_steps: int = 100
    max_steps: int = 500
    max_outer: int = 500             # DMVP --max-outer default
    time_limit: float = 3600.0       # DMVP TIME_LIMIT default
    opt_planner_timeout: int = 300
    internal_planner_timeout: int | None = None  # caps NOAM's PROBLEM_SOLVING_TIMEOUT=300
    max_failed_steps: int | None = None          # caps NOAM's MAX_FAILED_STEPS_PER_EPISODE=50000
    max_interactions: int | None = None          # hard cap on GT action attempts
    post_loop_check: bool = True


def _apply_upstream_caps(cfg: RunConfig) -> None:
    """Override NOAM's hardcoded per-episode failure cap, process-locally.

    ``MAX_FAILED_STEPS_PER_EPISODE = 50000`` (``semi_online_learning_algorithm.py:52``)
    is what actually terminated exploration on satellite, not our step budget.
    Under the cascade loop it applies PER ITERATION, so
    it becomes a multiplier on the headline interaction axis unless bounded. Rebound
    here rather than in NOAM's source, keeping the clone unmodified; the constant is
    read from both modules' namespaces, so both are set.
    """
    if cfg.max_failed_steps is None:
        return
    _semi_mod.MAX_FAILED_STEPS_PER_EPISODE = cfg.max_failed_steps
    _noam_mod.MAX_FAILED_STEPS_PER_EPISODE = cfg.max_failed_steps


_DOMAIN_FILE_NAMES = ("domain.pddl", "domain_original.pddl")
_INSTANCE_LAYOUTS = (("instances", "instance-*.pddl"), ("problems", "problem-*.pddl"))


def _resolve_domain_file(domain_dir: Path) -> Path:
    """The domain file in ``domain_dir``, trying each accepted filename in turn."""
    for name in _DOMAIN_FILE_NAMES:
        candidate = domain_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No GT domain ({' or '.join(_DOMAIN_FILE_NAMES)}) under {domain_dir}")


def _instance_files(domain_dir: Path, limit: int | None, instances_subdir: str | None = None) -> list[Path]:
    """Instance files for one domain, sorted naturally and optionally truncated.

    Natural order matters because the suite mixes zero-padded and unpadded
    numbering, which sort differently under plain lexicographic order.
    """
    if instances_subdir:
        inst_dir = domain_dir / instances_subdir
        if not inst_dir.is_dir():
            raise FileNotFoundError(f"No {instances_subdir}/ under {domain_dir}")
        files = sorted(inst_dir.glob("*.pddl"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        if not files:
            raise FileNotFoundError(f"No .pddl files in {inst_dir}")
        return files[:limit] if limit else files
    for subdir, pattern in _INSTANCE_LAYOUTS:
        inst_dir = domain_dir / subdir
        if inst_dir.is_dir():
            files = sorted(inst_dir.glob(pattern), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
            if files:
                return files[:limit] if limit else files
    raise FileNotFoundError(f"No instances under {domain_dir}")


def _normalize_domain_name(domain_text: str, problem_text: str, canonical: str) -> tuple[str, str]:
    """Rewrite ``(domain X)`` and ``(:domain X)`` to a canonical matching token.

    Some benchmark files (blocks, miconic) were generated with a mangled domain name
    that differs between the domain file and the problem's ``(:domain ...)`` reference,
    which pddl_plus_parser (strict) rejects. UP tolerates it; this preserves semantics.
    """
    dom = re.sub(r"\(domain\s+[^)\s]+", f"(domain {canonical}", domain_text, count=1, flags=re.I)
    prob = re.sub(r"\(:domain\s+[^)\s]+", f"(:domain {canonical}", problem_text, count=1, flags=re.I)
    return dom, prob


def _read_balanced(text: str, start: int) -> tuple[int, int] | None:
    """Return ``(open, end)`` of the first balanced s-expression at or after ``start``.

    ``end`` is exclusive. Returns ``None`` if the next non-space character is not
    ``(`` or the expression is unterminated.
    """
    i, n = start, len(text)
    while i < n and text[i].isspace():
        i += 1
    if i >= n or text[i] != "(":
        return None
    depth = 0
    for j in range(i, n):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return i, j + 1
    return None


def _wrap_bodies_in_and(text: str, keyword_pattern: str) -> tuple[str, int]:
    """Wrap the s-expression following each ``keyword_pattern`` match in ``(and ...)``.

    Bodies already headed by ``and`` are left alone. Returns the rewritten text and
    the number of wraps applied.
    """
    pieces: list[str] = []
    cursor = wrapped = 0
    for match in re.finditer(keyword_pattern, text, flags=re.I):
        if match.start() < cursor:  # inside a body we already rewrote
            continue
        span = _read_balanced(text, match.end())
        if span is None:
            continue
        open_idx, end_idx = span
        body = text[open_idx:end_idx]
        head = re.match(r"\(\s*([^\s()]+)", body)
        if head is not None and head.group(1).lower() == "and":
            continue
        pieces.append(text[cursor:open_idx])
        pieces.append(f"(and {body})")
        cursor = end_idx
        wrapped += 1
    pieces.append(text[cursor:])
    return "".join(pieces), wrapped


# pddl_plus_parser requires an explicit (and ...) around goals, effects and
# preconditions; plain PDDL does not, and a single literal is legal in all three
# positions. Wrapping is semantics-preserving -- (and X) is equivalent to X.
_AND_REQUIRED_POSITIONS = (
    ("goal", r"\(:goal\b"),
    ("effect", r":effect\b"),
    ("precondition", r":precondition\b"),
)


def _normalize_conjunctions(domain_text: str, problem_text: str) -> tuple[str, str, dict[str, int]]:
    """Wrap bare single-literal goals/effects/preconditions in ``(and ...)``.

    Without this, ``pddl_plus_parser`` rejects otherwise-valid PDDL with
    ``"Goal state should always start with an AND statement!"`` or
    ``"Only accepting conjunctive effects! Action - <a> does not conform!"``, which
    aborts the task before NOAM runs at all. Measured on the suite_light benchmarks
    (2026-07-22): 60 bare goals (grid, gold-miner, sokoban) and rover's ``calibrate``
    effect -- exactly the 80 driver_error rows in olam_light_overnight_0721.

    Applied to workdir-local copies only; the benchmark files are never modified.

    Returns:
        ``(domain_text, problem_text, counts)`` where ``counts`` maps position name
        to the number of wraps applied, for logging.
    """
    counts: dict[str, int] = {}
    for name, pattern in _AND_REQUIRED_POSITIONS:
        target = problem_text if name == "goal" else domain_text
        rewritten, n = _wrap_bodies_in_and(target, pattern)
        if name == "goal":
            problem_text = rewritten
        else:
            domain_text = rewritten
        if n:
            counts[name] = n
    return domain_text, problem_text, counts


class _BudgetExhausted(BaseException):
    """Raised inside the interaction counter to abort an in-flight NOAM episode.

    Derives from BaseException, not Exception: NOAM catches ``Exception`` in places
    (e.g. inapplicable-action handling), and a budget stop must not be swallowed and
    mistaken for a failed probe. The learner's models are updated incrementally per
    transition, so unwinding mid-episode loses no learning -- only the episode's
    bookkeeping row, which the driver does not read.
    """

    def __init__(self, reason: str):
        """Carry the machine-readable reason a run stopped."""
        super().__init__(reason)
        self.reason = reason


def _make_observe_counter(deadline: float | None = None,
                          max_interactions: int | None = None) -> dict:
    """Wrap IPCAgent.observe to count action executions (one observe == one interaction).

    Process-local monkeypatch; safe under the pool (one task per child) and restored
    after learning so GT-validation replays don't inflate the metric.

    ``deadline`` / ``max_interactions`` turn the counter into the enforcement point for
    the wall-clock and interaction budgets: NOAM's inner exploration loop is bounded
    only by its own hardcoded step caps, so the sole reliable place to stop it mid
    episode is the GT choke point it must pass through.
    """
    # ``rollout`` records the successful GT actions of the CURRENT rollout-from-s0, in
    # execution order; the anchors (_make_rollout_anchors) reset it whenever a fresh
    # rollout from the problem's initial state begins. When the cascade reaches the goal
    # it is exactly the executed plan (explore trajectory or GT-rolled-out solver plan),
    # which _run_cascade_loop snapshots and writes to <problem>.plan.json for independent
    # end-of-run replay. One list-append per successful action -- no state hashing on the
    # GT hot path.
    counter = {"n": 0, "fail": 0, "rollout": [], "orig": _ipc_mod.IPCAgent.observe}

    def _counting_observe(self, state, action):
        """Wrapper around ``IPCAgent.observe`` that bills one GT action attempt.

        ``observe`` is NOAM's single execution choke point, so patching it here is what
        makes the interaction count comparable with the ASCAL arms; it also enforces
        the interaction and wall-clock budgets mid-episode.
        """
        if max_interactions is not None and counter["n"] >= max_interactions:
            raise _BudgetExhausted("max_interactions")
        if deadline is not None and time.perf_counter() > deadline:
            raise _BudgetExhausted("timeout")
        counter["n"] += 1
        out = counter["orig"](self, state, action)
        if not out[1]:  # out == (next_state, is_successful, reward)
            counter["fail"] += 1
        else:
            counter["rollout"].append(
                {"action": action.name, "params": [str(p) for p in action.parameters]}
            )
        return out

    _ipc_mod.IPCAgent.observe = _counting_observe
    return counter


def _restore_observe(counter: dict) -> None:
    """Undo the ``IPCAgent.observe`` patch installed to count GT actions."""
    _ipc_mod.IPCAgent.observe = counter["orig"]


def _state_fingerprint(state: State) -> tuple:
    """Order-independent identity of a State: the set of true predicates (+ fluents).

    Used only to detect when a rollout restarts from the problem's initial state, so it
    is computed O(outer iterations) times -- never inside the per-action GT loop.
    """
    try:
        preds = frozenset(
            p.untyped_representation
            for grounded in state.state_predicates.values()
            for p in grounded
        )
    except Exception:  # never let plan capture disturb the run
        preds = frozenset()
    try:
        fluents = frozenset(f"{k}={getattr(v, 'value', v)}" for k, v in state.state_fluents.items())
    except Exception:
        fluents = frozenset()
    return (preds, fluents)


def _make_rollout_anchors(counter: dict, init_fp: tuple) -> dict:
    """Reset ``counter['rollout']`` at every boundary that restarts execution from s0.

    NOAM re-executes from the problem's initial state on each ``execute_plan`` call
    (safe/optimistic solver plans) and on an exploration episode that begins at s0.
    Clearing the rollout there -- and NOT when exploration continues from a solver's
    partial GT rollout -- keeps ``counter['rollout']`` equal to the single continuous
    s0->current action sequence, so at goal it is exactly the executed plan.
    """
    anchors = {
        "orig_exec": _ipc_mod.IPCAgent.execute_plan,
        "orig_explore": NumericOnlineActionModelLearner.explore_to_refine_models,
    }

    def _anchored_execute_plan(self, plan):
        """``execute_plan`` always replays from s0, so reset the rollout trace first."""
        counter["rollout"].clear()  # execute_plan always replays from s0
        return anchors["orig_exec"](self, plan)

    def _anchored_explore(self, init_state, *args, **kwargs):
        # Exploration continues from the state it is handed. Only reset when that is s0
        # (optimistic tier found no plan); otherwise keep the solver's applicable prefix.
        """Clear the rollout trace only when exploration really restarts from the initial state."""
        if _state_fingerprint(init_state) == init_fp:
            counter["rollout"].clear()
        return anchors["orig_explore"](self, init_state, *args, **kwargs)

    _ipc_mod.IPCAgent.execute_plan = _anchored_execute_plan
    NumericOnlineActionModelLearner.explore_to_refine_models = _anchored_explore
    return anchors


def _restore_rollout_anchors(anchors: dict) -> None:
    """Undo the patches that anchor rollouts to the initial state."""
    _ipc_mod.IPCAgent.execute_plan = anchors["orig_exec"]
    NumericOnlineActionModelLearner.explore_to_refine_models = anchors["orig_explore"]


def _write_plan_json(plan_path: "Path | None", plan: list, log: "_RunLog") -> None:
    """Write the executed plan as ``[{"action", "params"}, ...]`` (same schema as MG).

    Enables validate_plans.py to replay every solve on an independent simulator. Failures
    here are diagnostics and must never fail the run.
    """
    if plan_path is None:
        return
    try:
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        log.emit(f"[plan_saved] {plan_path.name} steps={len(plan)}")
    except OSError as exc:
        log.emit(f"[plan_saved] FAILED: {type(exc).__name__}: {exc}")


def _make_tier_recorder() -> dict:
    """Wrap ``_construct_model_and_solve_problem`` to log each cascade tier attempt.

    NOAM's ``try_to_solve_problem`` returns only ``(goal_reached, steps)``, so which
    tier produced a solution -- and how long the model build + FD call took -- is not
    otherwise observable. Patched on the defining base class, inherited by NOAM.
    """
    rec = {"calls": [], "solve_sec": 0.0, "orig": _semi_mod.SemiOnlineNumericAMLearner._construct_model_and_solve_problem}

    def _recording_construct(self, model_type, problem_path, init_state, *args, **kwargs):
        """Wrapper that times each tier's model-construction-and-solve call for the log."""
        t0 = time.perf_counter()
        try:
            out = rec["orig"](self, model_type, problem_path, init_state, *args, **kwargs)
        finally:
            rec["solve_sec"] += time.perf_counter() - t0
        status, trace_len, _next_state = out
        rec["calls"].append({"tier": model_type, "status": status.name, "trace_len": trace_len})
        return out

    _semi_mod.SemiOnlineNumericAMLearner._construct_model_and_solve_problem = _recording_construct
    return rec


def _restore_tier_recorder(rec: dict) -> None:
    """Undo the patch recording per-tier solve attempts."""
    _semi_mod.SemiOnlineNumericAMLearner._construct_model_and_solve_problem = rec["orig"]


def _apply_tier_stats(row: ResultRow, calls: list[dict]) -> None:
    """Fold the recorded tier attempts into the CSV's cascade columns."""
    for call in calls:
        solved = call["status"] == "ok"
        if call["tier"] == "safe":
            row.safe_solve_calls += 1
            row.safe_solved += int(solved)
        else:
            row.optimistic_solve_calls += 1
            row.optimistic_solved += int(solved)


class _RunLog:
    """Writer for a DMVP-format per-instance log (or a no-op when no path is given).

    Emits the exact line shapes ``aggregate_results_server.py`` parses, so cascade-loop
    runs can be aggregated by the DMVP tooling with no changes on that side.
    """

    def __init__(self, path: Path | None):
        """Open the log at ``path`` and write its provenance header.

        ``path=None`` makes every method a no-op, so batch runs that do not want
        per-instance logs need no conditionals at the call sites.
        """
        self._fp = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = path.open("w", encoding="utf-8")
            self.emit(f"# start_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
            self.emit(f"# argv: {' '.join(sys.argv)}")

    def emit(self, line: str) -> None:
        """Append one line to the per-instance log, flushing so a killed task keeps its output."""
        if self._fp is not None:
            self._fp.write(line + "\n")
            self._fp.flush()  # line-buffered: a killed task keeps everything up to the kill

    def close(self) -> None:
        """Stamp the end-of-run marker and close the log file."""
        if self._fp is not None:
            self.emit(f"# end_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
            self._fp.close()
            self._fp = None


def _replan_on_safe_model(learner, prob_path: Path, workdir: Path,
                          opt_planner_timeout: int) -> list | None:
    """Plan the ORIGINAL task with the final safe model and an OPTIMAL planner.

    Sound by construction, so a returned plan is GT-valid; used as the headline step of
    ``learn-then-plan`` and as the post-loop diagnostic of ``cascade-loop``.
    Returns the plan's action calls, or None when FD found nothing.
    """
    safe_model = construct_safe_action_model(
        partial_domain=learner.partial_domain,
        discrete_models_learners=learner._discrete_models_learners,
        numeric_models_learners=learner._numeric_models_learners,
    )
    safe_path = export_learned_domain(workdir, learner.partial_domain, safe_model, is_safe_model=True)
    status = UPFastDownwardSolver("fast-downward-opt").solve_problem(
        safe_path, prob_path, workdir, solving_timeout=opt_planner_timeout
    )
    if status is None or status.name != "ok":
        return None
    return create_plan_actions(workdir / f"{prob_path.stem}.solution")


def _validate_on_gt(complete_domain, problem, plan_actions: list) -> bool:
    """Replay a plan on a fresh GT agent (the counter is restored before this runs)."""
    val_agent = IPCAgent(complete_domain)
    val_agent.initialize_problem(problem)
    _trace, goal_reached, applicable = val_agent.execute_plan(plan_actions)
    return bool(goal_reached and applicable)


def _run_learn_then_plan(row: ResultRow, learner, recorder, complete_domain, problem,
                         prob_path: Path, workdir: Path, cfg: "RunConfig") -> ResultRow:
    """One NOAM episode, then an optimal replan on the final safe model (original protocol)."""
    deadline = time.perf_counter() + cfg.time_limit
    counter = _make_observe_counter(
        deadline=deadline, max_interactions=cfg.max_interactions
    )
    t_learn = time.perf_counter()
    try:
        noam_goal, _ = learner.try_to_solve_problem(prob_path, num_steps_till_episode_end=cfg.max_steps)
        row.noam_goal_reached = bool(noam_goal)
        row.stop_reason = "episode_end"
    except _BudgetExhausted as exc:
        row.stop_reason = exc.reason
    except MemoryError:
        row.stop_reason = "memory_limit"
        row.error = "MemoryError: per-process memory limit reached"
    except Exception as exc:  # a learner crash is a non-solve, not a dead worker
        row.error = f"learn: {type(exc).__name__}: {exc}"
        row.stop_reason = "learn_error"
    finally:
        _restore_observe(counter)
        row.interactions = counter["n"]
        row.interactions_failed = counter["fail"]
        row.learning_time_sec = round(time.perf_counter() - t_learn, 3)
    _record_learned_operators(row, learner, recorder)
    if row.stop_reason in ("learn_error", "memory_limit", "timeout", "max_interactions"):
        row.total_time_sec = row.learning_time_sec
        return row

    # --- Extract the final SAFE (sound) model, plan the ORIGINAL task OPTIMALLY ---
    remaining = cfg.time_limit - row.learning_time_sec
    if remaining <= 0:
        row.stop_reason = "timeout"
        row.total_time_sec = row.learning_time_sec
        return row

    t_plan = time.perf_counter()
    plan_actions = None
    try:
        plan_actions = _replan_on_safe_model(
            learner, prob_path, workdir, min(cfg.opt_planner_timeout, max(1, int(remaining)))
        )
    except MemoryError:
        row.error = "MemoryError: per-process memory limit reached"
        row.stop_reason = "memory_limit"
        row.planning_time_sec = round(time.perf_counter() - t_plan, 3)
        row.total_time_sec = round(row.learning_time_sec + row.planning_time_sec, 3)
        return row
    except Exception as exc:
        row.error = f"plan: {type(exc).__name__}: {exc}"
    row.planning_time_sec = round(time.perf_counter() - t_plan, 3)
    row.total_time_sec = round(row.learning_time_sec + row.planning_time_sec, 3)

    if plan_actions is None:
        row.stop_reason = "plan_error" if row.error else "no_plan"
        return row
    row.post_plan_found = True
    # This protocol's plan IS the post-loop replan, so both columns carry it.
    row.plan_length = row.plan_cost = row.post_plan_cost = len(plan_actions)

    # --- Validate the optimal plan on the GROUND-TRUTH simulator ---
    try:
        row.gt_valid = _validate_on_gt(complete_domain, problem, plan_actions)
    except Exception as exc:
        row.error = f"validate: {type(exc).__name__}: {exc}"
        row.gt_valid = False
    row.post_goal_on_gt = row.gt_valid
    row.solved = row.gt_valid
    row.solved_via = "post_hoc_replan" if row.solved else ""
    row.stop_reason = "solved" if row.solved else "plan_invalid_on_gt"
    return row


_STOP_MSGS = {
    "goal": "NOAM reached the PDDL goal on the GT simulator",
    "no_plan_stalled": "cascade UNSAT and exploration hit a dead end without touching GT",
    "max_iterations": "reached --max-outer without reaching the goal",
    "timeout": "soft time limit reached without reaching the goal",
    "memory_limit": "per-process memory limit (RLIMIT_AS) reached",
    "max_interactions": "interaction budget spent without reaching the goal",
    "learn_error": "the learner raised",
    "driver_error": "the wrapper raised before NOAM could finish (see the error column)",
    "episode_end": "single learn-then-plan episode ended (protocol=learn-then-plan)",
    "no_plan": "post-episode replan on the safe model found no plan",
    "solved": "post-episode replan produced a GT-valid plan (protocol=learn-then-plan)",
}


def _append_stop_line(log_path: Path | None, stop_reason: str, detail: str = "") -> None:
    """Append a terminal ``[stop]`` line to a per-instance log, best effort.

    ``memory_limit`` and ``driver_error`` are decided in ``_run_task``, outside the
    scope that owns the log file, so without this a task killed by the RLIMIT_AS cap
    leaves a log that simply stops mid-phase with no stop reason -- which is exactly
    the OOM-vs-timeout distinction we need to be able to read off the logs.
    """
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            msg = detail or _STOP_MSGS.get(stop_reason, "")
            handle.write(f"[stop] {stop_reason}: {msg}\n")
            handle.write(f"# end_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    except OSError:
        pass  # logging must never mask the original failure


def _run_cascade_loop(row: ResultRow, learner, recorder, solver, complete_domain,
                      problem, prob_path: Path, workdir: Path, cfg: "RunConfig",
                      log: _RunLog, plan_path: Path | None = None) -> ResultRow:
    """Outer loop over NOAM's own cascade -- the DMVP Algorithms 1-2 protocol.

    One persistent learner: ``try_to_solve_problem`` re-runs safe -> optimistic ->
    explore each iteration against everything learned so far, which is the re-plan
    upstream's single-episode entry point never performs. Iteration bookkeeping
    (``clear_trajectory``) mirrors upstream's own curriculum loop
    (``try_to_solve_problems``); without it the recorder's trace grows across all
    iterations and dominates memory on exploration-heavy domains.
    """
    deadline = time.perf_counter() + cfg.time_limit
    solver.deadline = deadline  # bound each internal FD call by the remaining budget
    counter = _make_observe_counter(deadline=deadline, max_interactions=cfg.max_interactions)
    tier_rec = _make_tier_recorder()
    init_state = State(predicates=problem.initial_state_predicates,
                       fluents=problem.initial_state_fluents)
    anchors = _make_rollout_anchors(counter, _state_fingerprint(init_state))
    winning_plan: list | None = None
    t_loop = time.perf_counter()
    stop_reason = None
    dry_iterations = 0

    try:
        for i in range(cfg.max_outer):
            if time.perf_counter() > deadline:
                stop_reason = "timeout"
                break
            row.outer_iterations = i + 1
            n_before, calls_before = counter["n"], len(tier_rec["calls"])
            recorder.clear_trajectory()
            counter["rollout"].clear()  # bound to the current iteration's s0-rollout
            goal_reached, steps = learner.try_to_solve_problem(
                prob_path, num_steps_till_episode_end=cfg.episode_steps
            )
            iter_calls = tier_rec["calls"][calls_before:]
            solved_call = next((c for c in iter_calls if c["status"] == "ok"), None)
            # `steps` is the executed plan's length on a solver hit, exploration steps
            # otherwise -- only the former is a plan cost.
            plan_source = solved_call["tier"] if solved_call else "explore"
            iter_interactions = counter["n"] - n_before
            log.emit(f">>> outer i={i} plan_source={plan_source} steps={steps} "
                     f"interactions={iter_interactions} goal_reached={goal_reached}")
            if goal_reached:
                row.solved_via = plan_source
                if solved_call is not None:
                    row.plan_length = row.plan_cost = steps
                # Snapshot the executed s0->goal action sequence before the next iteration
                # (or any post-loop replay) can perturb the rollout buffer.
                winning_plan = list(counter["rollout"])
                stop_reason = "goal"
                break
            # DMVP `no_plan_stalled` analogue: an iteration that never touched GT left
            # both the model and the start state unchanged, so it can only repeat.
            dry_iterations = dry_iterations + 1 if iter_interactions == 0 else 0
            if dry_iterations >= 2:
                stop_reason = "no_plan_stalled"
                break
        else:
            stop_reason = "max_iterations"
    except _BudgetExhausted as exc:
        stop_reason = exc.reason
    except Exception as exc:
        row.error = f"learn: {type(exc).__name__}: {exc}"
        stop_reason = "learn_error"
    finally:
        _restore_observe(counter)
        _restore_rollout_anchors(anchors)
        _restore_tier_recorder(tier_rec)
        solver.deadline = None
        row.interactions = counter["n"]
        row.interactions_failed = counter["fail"]
        row.learning_time_sec = round(time.perf_counter() - t_loop, 3)

    row.stop_reason = stop_reason
    row.noam_goal_reached = stop_reason == "goal"
    # GT-executed by construction: solver plans are rolled out on the GT agent before
    # `goal_reached` is returned, and exploration reaches the goal by executing on GT.
    row.solved = row.gt_valid = stop_reason == "goal"
    # Persist the executed s0->goal plan for independent end-of-run replay (validate_plans.py).
    # The reconstructed length is the true GT plan cost, including for explore-tier solves
    # where `steps` counted exploration steps rather than the achieving sub-sequence.
    if stop_reason == "goal" and winning_plan is not None:
        row.plan_length = row.plan_cost = len(winning_plan)
        _write_plan_json(plan_path, winning_plan, log)
    _record_learned_operators(row, learner, recorder)
    _apply_tier_stats(row, tier_rec["calls"])

    log.emit("[cascade_stats] " + json.dumps(
        {"solve_calls": {"safe": row.safe_solve_calls, "optimistic": row.optimistic_solve_calls},
         "solved": {"safe": row.safe_solved, "optimistic": row.optimistic_solved}},
        sort_keys=True))
    # interaction = single GT action attempt (locked baseline unit); includes repeats.
    log.emit("[interactions] " + json.dumps({"gt_action_attempts": row.interactions}))
    # NOAM builds and exports the learned model inside the solve call, so its export
    # time is not separable and is reported inside plan_solve.
    log.emit(f"[timing summary] total plan_model_export=0.000s "
             f"total plan_solve={tier_rec['solve_sec']:.3f}s")

    # --- Post-loop diagnostic: FD on the final safe model, from the PDDL initial ---
    # DMVP reports the same line; it is NOT the coverage number for this protocol.
    if cfg.post_loop_check and stop_reason != "learn_error":
        t_plan = time.perf_counter()
        try:
            plan_actions = _replan_on_safe_model(learner, prob_path, workdir, cfg.opt_planner_timeout)
            if plan_actions is not None:
                row.post_plan_found = True
                row.post_plan_cost = len(plan_actions)
                row.post_goal_on_gt = _validate_on_gt(complete_domain, problem, plan_actions)
        except Exception as exc:
            row.error = row.error or f"post_loop: {type(exc).__name__}: {exc}"
        row.planning_time_sec = round(time.perf_counter() - t_plan, 3)
    log.emit(f"[sound model post-loop] plan_found={row.post_plan_found} "
             f"goal_on_gt={row.post_goal_on_gt}")

    row.total_time_sec = round(row.learning_time_sec + row.planning_time_sec, 3)
    log.emit(f"[online loop] wall {row.learning_time_sec:.3f}s  "
             f"(outer iterations={row.outer_iterations}, stop_reason={stop_reason!r}, "
             f"goal_reached={row.solved})")
    log.emit(f"[stop] {stop_reason}: {_STOP_MSGS.get(stop_reason, '')}")
    return row


def _record_learned_operators(row: ResultRow, learner, recorder) -> None:
    """Count operators executed successfully at least once.

    NOT convergence: NOAM's model can be far from the GT one with every action
    exercised. The recorder's success history is
    cumulative across episodes, so this is valid over a whole cascade loop.
    """
    row.learned_operators = sum(
        1 for a in learner.partial_domain.actions
        if recorder.get_number_successful_action_executions(action_name=a) > 0
    )
    row.all_actions_exercised = row.learned_operators == row.n_operators


def run_one(domain: str, domain_file: Path, problem_file: Path, cfg: "RunConfig",
            log_path: Path | None = None, plan_path: Path | None = None) -> ResultRow:
    """Run one (domain, problem) task in the current working directory (a temp dir)."""
    row = ResultRow(domain=domain, problem=problem_file.stem, protocol=cfg.protocol)
    workdir = Path.cwd()
    os.environ["CONVEX_HULL_ERROR_PATH"] = str(workdir / "convex_hull_error.txt")

    # --- Normalize names into workdir-local copies (see _normalize_domain_name) ---
    canonical = re.sub(r"[^A-Za-z0-9_-]", "_", domain)
    dom_text, prob_text = _normalize_domain_name(
        domain_file.read_text(encoding="utf-8"), problem_file.read_text(encoding="utf-8"), canonical
    )
    dom_text, prob_text, and_wraps = _normalize_conjunctions(dom_text, prob_text)
    dom_path = workdir / "domain.pddl"
    prob_path = workdir / problem_file.name
    dom_path.write_text(dom_text, encoding="utf-8")
    prob_path.write_text(prob_text, encoding="utf-8")

    complete_domain = DomainParser(dom_path).parse_domain()               # GT (simulator)
    partial_domain = DomainParser(dom_path, partial_parsing=True).parse_domain()  # skeleton
    row.n_operators = len(complete_domain.actions)
    problem = ProblemParser(prob_path, complete_domain).parse_problem()

    # --- NOAM active-online learning from s0 (UP-FD as internal planner) ---
    agent = IPCAgent(complete_domain)
    recorder = EpisodeInfoRecord(action_names=list(partial_domain.actions), working_directory=workdir,
                                 fold_number=0, algorithm_type=LearningAlgorithmType.noam_learning)
    # One solver instance so the cascade loop can retarget its wall deadline per call.
    internal_solver = UPFastDownwardSolver("fast-downward", timeout_cap=cfg.internal_planner_timeout)
    learner = NumericOnlineActionModelLearner(
        workdir=workdir, partial_domain=partial_domain, polynomial_degree=0, agent=agent,
        solvers=[internal_solver], episode_recorder=recorder,
        exploration_type=LearningAlgorithmType.noam_learning,
    )
    learner.initialize_learning_algorithms()
    agent.initialize_problem(problem)

    if cfg.protocol == "learn-then-plan":
        return _run_learn_then_plan(row, learner, recorder, complete_domain, problem,
                                    prob_path, workdir, cfg)
    log = _RunLog(log_path)
    if and_wraps:
        log.emit(f"[normalize] wrapped in (and ...): {json.dumps(and_wraps, sort_keys=True)}")
    try:
        return _run_cascade_loop(row, learner, recorder, internal_solver, complete_domain,
                                 problem, prob_path, workdir, cfg, log, plan_path=plan_path)
    finally:
        log.close()


def _run_task(task: dict) -> ResultRow:
    """Top-level worker: run one task in its own temp working directory (picklable)."""
    domain, problem_file = task["domain"], Path(task["problem_file"])
    cfg = RunConfig(**task["cfg"])
    t0 = time.perf_counter()
    prev_cwd = os.getcwd()
    _apply_upstream_caps(cfg)
    log_path = Path(task["log_dir"]) / domain / f"{problem_file.stem}.log" if task.get("log_dir") else None
    # Co-locate the executed plan with the log so a solved run leaves a replayable artifact.
    plan_path = log_path.with_suffix(".plan.json") if log_path is not None else None
    workdir = tempfile.mkdtemp(prefix=f"noam_work_{domain}_{problem_file.stem}_")
    try:
        mem_gb = task.get("mem_limit_gb")
        if mem_gb is not None:
            limit = int(float(mem_gb) * 1024**3)
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        os.chdir(workdir)
        row = run_one(domain, Path(task["domain_file"]), problem_file, cfg,
                      log_path=log_path, plan_path=plan_path)
    except MemoryError:
        row = ResultRow(
            domain=domain,
            problem=problem_file.stem,
            protocol=cfg.protocol,
            error="MemoryError: per-process memory limit reached",
            stop_reason="memory_limit",
        )
        _append_stop_line(log_path, "memory_limit")
    except Exception as exc:  # never let one task kill its worker
        row = ResultRow(domain=domain, problem=problem_file.stem, protocol=cfg.protocol,
                        error=f"{type(exc).__name__}: {exc}", stop_reason="driver_error")
        _append_stop_line(log_path, "driver_error", f"{type(exc).__name__}: {exc}")
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"[{domain}/{problem_file.stem}] solved={row.solved} via={row.solved_via or '-'} "
          f"iters={row.outer_iterations} interactions={row.interactions} cost={row.plan_cost} "
          f"total={row.total_time_sec}s stop={row.stop_reason} "
          f"({time.perf_counter() - t0:.1f}s wall)", flush=True)
    return row


def main() -> None:
    """CLI entry point: run the NOAM baseline over a domain suite and write the summary CSV."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noam-root", default=None,
                    help="Path to the cloned NOAM repo (or set NOAM_ROOT). Run-from-source.")
    ap.add_argument("--domains-root", default=None,
                    help="Suite root; layout auto-detected (domain_original.pddl + problems/problem-*.pddl). "
                         "Default: <repo>/benchmarks, resolved from this file's location.")
    ap.add_argument("--domains", nargs="+", default=None,
                    help="Subdir names under --domains-root. Required unless single-task mode.")
    ap.add_argument("--task-domain", default=None, help="Single-task mode (Slurm): domain name.")
    ap.add_argument("--task-problem", default=None,
                    help="Single-task mode: problem path under the domain (e.g. problems/problem-00.pddl).")
    ap.add_argument("--out-json", default=None, help="Single-task mode: write one ResultRow as JSON here.")
    ap.add_argument("--skip-if-done", action="store_true",
                    help="Single-task mode: exit 0 if --out-json already parses with a 'domain' field.")
    ap.add_argument("--instances-subdir", default=None, metavar="NAME",
                    help="Instance subdir under each domain. Default: auto-detect instances/ then problems/.")
    ap.add_argument("--instances-per-domain", type=int, default=None)
    ap.add_argument("--protocol", choices=PROTOCOLS, default="cascade-loop",
                    help="cascade-loop (default): outer loop over NOAM's own safe->optimistic->"
                         "explore cascade, DMVP Algorithms 1-2 style; solved == NOAM reached the "
                         "goal on GT. learn-then-plan: the original single-episode protocol with a "
                         "post-hoc optimal replan (see the module docstring).")
    ap.add_argument("--episode-steps", type=int, default=100,
                    help="cascade-loop: successful exploration steps per OUTER ITERATION "
                         "(NOAM's own per-episode default). Default 100.")
    ap.add_argument("--max-outer", type=int, default=500,
                    help="cascade-loop: max outer iterations (DMVP parity). Default 500.")
    ap.add_argument("--time-limit", type=float, default=3600.0,
                    help="Wall budget (s) per task. Exhaustion → stop_reason=timeout. "
                         "Used by cascade-loop and learn-then-plan.")
    ap.add_argument("--mem-limit-gb", type=float, default=None,
                    help="Per-process virtual-memory cap (RLIMIT_AS, GiB). "
                         "Exceeding it logs stop_reason=memory_limit.")
    ap.add_argument("--max-interactions", type=int, default=None,
                    help="Hard cap on GT action attempts. Default: none (DMVP is time-bound only); "
                         "set it to bound the headline interaction axis on stuck instances.")
    ap.add_argument("--max-failed-steps", type=int, default=None,
                    help="Override NOAM's hardcoded MAX_FAILED_STEPS_PER_EPISODE (50000). Under "
                         "cascade-loop that cap applies per iteration, so it multiplies.")
    ap.add_argument("--internal-planner-timeout", type=int, default=None,
                    help="Cap (s) on NOAM's internal planner calls, whose PROBLEM_SOLVING_TIMEOUT "
                         "is hardcoded at 300. Default: leave NOAM's value (still clamped by the "
                         "remaining --time-limit budget).")
    ap.add_argument("--max-steps", type=int, default=500,
                    help="learn-then-plan: successful exploration steps for the single episode. "
                         "Total interactions (incl. failed probes) are typically much larger.")
    ap.add_argument("--no-post-loop-check", action="store_true",
                    help="cascade-loop: skip the post-loop safe-model replan diagnostic.")
    ap.add_argument("--log-dir", default=None,
                    help="cascade-loop: write <log-dir>/<domain>/<problem>.log per task in the "
                         "same log format the DMVP driver emits.")
    ap.add_argument("--opt-planner-timeout", type=int, default=300,
                    help="Timeout (s) for the fast-downward-opt plan on the learned safe model "
                         "(learn-then-plan's final plan; cascade-loop's post-loop diagnostic).")
    ap.add_argument("--out-csv", default="noam_baseline_summary.csv", help="Output CSV path.")
    ap.add_argument("--out-dir", default=None,
                    help="If set, write --out-csv's basename into this directory (created if absent).")
    ap.add_argument("--max-jobs", type=int, default=1,
                    help="Tasks to run in parallel (process pool). Each spawns Fast Downward; size to "
                         "cores/RAM. Default 1.")
    args = ap.parse_args()

    # Default to <repo>/benchmarks derived from this file, not from the caller's CWD:
    # this driver lives at baselines/noam/scripts/, so a CWD-relative default resolves
    # somewhere different for every invocation.
    root = (Path(args.domains_root).resolve() if args.domains_root
            else (Path(__file__).resolve().parents[3] / "benchmarks"))
    cfg = asdict(RunConfig(
        protocol=args.protocol, episode_steps=args.episode_steps, max_steps=args.max_steps,
        max_outer=args.max_outer, time_limit=args.time_limit,
        opt_planner_timeout=args.opt_planner_timeout,
        internal_planner_timeout=args.internal_planner_timeout,
        max_failed_steps=args.max_failed_steps, max_interactions=args.max_interactions,
        post_loop_check=not args.no_post_loop_check,
    ))

    # --- Slurm / one-shot path: one (domain, problem) -> one JSON ---
    if args.task_domain or args.task_problem or args.out_json:
        if not (args.task_domain and args.task_problem and args.out_json):
            raise SystemExit("error: single-task mode needs --task-domain, --task-problem, --out-json together")
        out_json = Path(args.out_json)
        if args.skip_if_done and out_json.is_file():
            try:
                if json.loads(out_json.read_text(encoding="utf-8")).get("domain"):
                    print(f"[noam] skip (complete): {out_json}", flush=True)
                    return
            except (OSError, json.JSONDecodeError):
                pass
        domain_dir = root / args.task_domain
        domain_file = _resolve_domain_file(domain_dir)
        problem_file = (domain_dir / args.task_problem).resolve()
        if not problem_file.is_file():
            raise FileNotFoundError(f"No problem file: {problem_file}")
        row = _run_task({"domain": args.task_domain, "domain_file": str(domain_file),
                         "problem_file": str(problem_file), "cfg": cfg, "log_dir": args.log_dir,
                         "mem_limit_gb": args.mem_limit_gb})
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(asdict(row), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_json}  solved={row.solved}", flush=True)
        return

    if not args.domains:
        raise SystemExit("error: --domains is required unless using single-task mode")

    tasks: list[dict] = []
    for domain in args.domains:
        domain_dir = root / domain
        if not domain_dir.is_dir():
            raise FileNotFoundError(f"No domain dir: {domain_dir}")
        domain_file = _resolve_domain_file(domain_dir)
        for problem_file in _instance_files(domain_dir, args.instances_per_domain,
                                            instances_subdir=args.instances_subdir):
            tasks.append({"domain": domain, "domain_file": str(domain_file),
                          "problem_file": str(problem_file), "cfg": cfg, "log_dir": args.log_dir,
                          "mem_limit_gb": args.mem_limit_gb})

    if args.max_jobs <= 1:
        rows = [_run_task(t) for t in tasks]
    else:
        # Fresh process per task (max_tasks_per_child=1): the UP global Environment
        # accumulates a name registry, so a reused worker would bleed state across
        # tasks of different domains.
        rows = []
        with ProcessPoolExecutor(max_workers=args.max_jobs, max_tasks_per_child=1) as pool:
            futures = [pool.submit(_run_task, t) for t in tasks]
            for fut in as_completed(futures):
                rows.append(fut.result())
        order = {(t["domain"], Path(t["problem_file"]).stem): i for i, t in enumerate(tasks)}
        rows.sort(key=lambda r: order.get((r.domain, r.problem), 0))

    out = Path(args.out_csv)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))
    n_solved = sum(1 for r in rows if r.solved)
    print(f"\nWrote {out}  ({n_solved}/{len(rows)} solved, protocol={args.protocol})")
    if args.protocol == "cascade-loop":
        n_post = sum(1 for r in rows if r.post_goal_on_gt)
        print(f"  post-loop safe-model replan (DIAGNOSTIC, not coverage): {n_post}/{len(rows)}")


if __name__ == "__main__":
    main()
