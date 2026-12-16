"""DMPV core: ASCAL model-based planning (Algorithms 1-2).

Library copy of the AAAI-27 ``experiments/DMVP/scripts/loop_ascal_core.py``.
Planning logic is unchanged. Changes: ``main()`` became :func:`run_dmpv`, which
receives parsed options, a task signature and an environment instead of reading
files from the command line; the learner is built from the task signature;
every ground-truth simulator call goes through the environment
(:class:`_EnvSimulatorShim`); results are also returned as a dict.

Entry point (do not call this file as the primary CLI):

- ``loop_ascal_cascade.py`` — paper cascade: sound → border(split) → complete

The core is parameterized by ``interaction_mode``. Only ``cascade`` is used by
the paper and only its entry point ships here; the ``parallel`` mode described
below is retained because the code path is shared, but it has no entry script in
this artifact and none of the reported results use it.

The parameterization also subsumes several development-time loop variants that
are likewise not part of this artifact:

- ``--carry-state`` selects the no-restart rollout policy (plan from the last
  valid simulator state); default is the published **restart** behaviour
  (every iteration plans from the PDDL initial state).
- The ``no_sound_beginning`` hack is subsumed by a principled **tier
  fail-backoff**: a tier whose model fingerprint and start state are unchanged
  since its last UNSAT planner call is skipped until the model changes
  (disable with ``--no-tier-backoff``).

**ASCAL API (ascal 0.2.0, the release pinned in environment.yml):** the
three-tier cascade maps to the learner API as
sound → ``sound_model()`` / border → ``upper_border_split()`` (U-border with
version-splitting of ambiguous polarities) / complete → ``upper_border_single()``
(compact non-contradictory U-border).
Demonstrations are ingested with ``update_batch`` (order-independent borders).

**Planner configuration is explicit** via ``--fd-mode`` (presets) or the
advanced ``--fd-alias`` / ``--fd-search-config`` overrides. Presets cover
what ships in ``up-fast-downward==0.5.2`` / FD **24.06+** (2024–2026):

Satisficing (oneshot-friendly → portfolios):
- ``lama-first`` (default) — paper/legacy first-solution LAMA
- ``hff`` — light greedy FF
- ``lama`` / ``lama-2011`` — iterated LAMA / IPC-2011 LAMA
- ``autotune`` — ``seq-sat-fd-autotune-1``
- ``fdss-2023`` — IPC-2023 Stone Soup portfolio (needs a search time limit;
  default ``30s`` per call via ``--fd-search-time-limit``)

Optimal:
- ``lmcut`` — ``fast-downward-opt`` / ``astar(lmcut())``
- ``bjolp`` — ``seq-opt-bjolp`` (landmark cost partitioning; stronger than LM-Cut)

**Interaction modes** (chosen by the entry-point script, not a CLI flag):

- ``cascade`` — try sound, then border, then complete; one rollout per iteration.
- ``parallel`` — plan sound and border concurrently (wait for *both*); roll out
  every plan that FD returns (sound then border, then complete if needed) so
  exploratory demos always refine the shared learner (and thus the sound
  model). Goal if any rollout reaches GT goals; report sound as the source
  when it succeeds. Wall time for planning is ``max(sound, border)``.
  Concurrent ``OneshotPlanner.solve`` in threads races UP's PDDL rename map
  (``up_version*`` KeyError); parallel FD therefore runs in a
  ``ProcessPoolExecutor`` after writing each tier to a private PDDL pair.

Configuration is logged in ``[planner_config]`` / ``[config]``.

Performance changes vs the legacy loops (wall time there is 98-99% planner
calls):

- one ``SequentialSimulator`` reused for all rollouts and goal checks;
- per-tier exported models and injected plan problems are cached and rebuilt
  only when the learner-side border signature changes (content-hashed effect
  hypotheses — the audit-F1 polarity blind spot — so signature equality
  implies model equality);
- tier fail-backoff memoizes UNSAT results per (signature, start state);
- batch learner updates;
- ingest dedup (2026-07-17, DH-A* ``_seen_probe_keys`` pattern): transitions
  already ingested are not re-lifted/re-learned (GT is deterministic); the
  exploration probe simulator is cached per border signature and queried with
  the GT walk state directly (no per-step problem clone); rollout state
  signatures are chained (one conversion per state).

``--ms-suffix`` (2026-07-17, Algorithm 3's Prop. 1 suffix transplanted): after
a permissive-tier rollout, try a sound-model plan from its last valid GT
state; a SAT suffix concatenated with the executed prefix is GT-valid, so the
run ends at the goal. UNSAT attempts back off after
``MS_SUFFIX_FAIL_BACKOFF`` until the sound border changes.

``--track-version-space`` (2026-07-17): one version-space sample at t=0 and
after every outer iteration, streamed line-buffered to a
``<problem>.vshist.jsonl`` sidecar in the same format DH-A* emits (``probes`` =
GT action attempts), so the same plotting code reads both systems' series.
``[planner_config]`` carries full provenance: package versions, the vendored
FD release, and the exact driver argument expansion behind the alias.

Machine-readable log lines (``[online loop]``, ``[timing summary]``,
``[sound model post-loop]``, ``[summary]``, ``[demos_processed]``,
``[sound_complete_convergence]``, ``[stop]``) keep the legacy formats. New
diagnostic lines: ``[planner_config]``, ``[cascade_stats]``, ``[timing]``,
``[interactions]``, ``[ms_suffix_stats]``.

**Smoke test:**

    python scripts/loop_ascal_cascade.py --domain blocks --problem problem-00 --max-outer 3
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import unified_planning as up
from unified_planning.io import PDDLReader, PDDLWriter
from unified_planning.plans import ActionInstance, SequentialPlan
from unified_planning.shortcuts import OneshotPlanner, SequentialSimulator
from unified_planning.engines import PlanGenerationResultStatus
from unified_planning.engines.compilers import GrounderHelper



from ascal import Learner
from ascal.models import Action as VAction, Demonstration
from ascal.transitions import (
    build_literal_descriptors,
    lift_demonstrations,
    signature_to_state,
    state_to_signature,
)

up.shortcuts.get_environment().credits_stream = None

# Cascade order: safe exploitation first (Prop. 1), then increasingly
# permissive over-approximations (Prop. 2 guarantees the last tier is SAT
# whenever the task is solvable in M*).
TIERS: tuple[str, ...] = ("sound", "border", "complete")

# High-level FD presets for --fd-mode (see _resolve_fd_config).
# Sourced from up_fast_downward 0.5.2 / FD 24.06+ aliases + portfolios
# (seq-sat-fdss-2023 is the newest satisficing portfolio in that release).
DEFAULT_FD_MODE = "lama-first"
DEFAULT_FD_ALIAS = "lama-first"
# Greedy FF; no spaces — up_fast_downward splits search_config on whitespace.
FD_HFF_SEARCH_CONFIG = "lazy_greedy([ff()],preferred=[ff()])"
# Portfolios (fdss-*) need a search-time limit; UP documents this explicitly.
DEFAULT_FD_PORTFOLIO_TIME_LIMIT = "30s"

# mode -> (engine_name, params, family)
# family is informational (logged); "portfolio" modes auto-inject a time limit.
FD_MODE_PRESETS: dict[str, tuple[str, dict[str, str], str]] = {
    "lama-first": (
        "fast-downward",
        {"fast_downward_alias": "lama-first"},
        "satisficing",
    ),
    "hff": (
        "fast-downward",
        {"fast_downward_search_config": FD_HFF_SEARCH_CONFIG},
        "satisficing",
    ),
    "lama": (
        "fast-downward",
        {"fast_downward_alias": "lama"},
        "satisficing",
    ),
    "lama-2011": (
        "fast-downward",
        {"fast_downward_alias": "seq-sat-lama-2011"},
        "satisficing",
    ),
    "autotune": (
        "fast-downward",
        {"fast_downward_alias": "seq-sat-fd-autotune-1"},
        "satisficing",
    ),
    "fdss-2023": (
        "fast-downward",
        {"fast_downward_alias": "seq-sat-fdss-2023"},
        "portfolio",
    ),
    "lmcut": (
        "fast-downward-opt",
        {},
        "optimal",
    ),
    "bjolp": (
        "fast-downward",
        {"fast_downward_alias": "seq-opt-bjolp"},
        "optimal",
    ),
}
FD_MODES: tuple[str, ...] = tuple(FD_MODE_PRESETS)

_FD_SOLVED = frozenset(
    {
        PlanGenerationResultStatus.SOLVED_SATISFICING,
        PlanGenerationResultStatus.SOLVED_OPTIMALLY,
    }
)


def _fd_solved(status: PlanGenerationResultStatus) -> bool:
    """True for either satisficing or optimal FD success statuses."""
    return status in _FD_SOLVED


def _fd_proved_unsolvable(status: PlanGenerationResultStatus) -> bool:
    """True only when the planner *certified* that no plan exists.

    UP maps FD exit codes 10/11 (translator/search proved unsolvability) to
    ``UNSOLVABLE_PROVEN`` regardless of which engine wrapper was used. Every
    other non-success status — ``UNSUPPORTED_PROBLEM`` (exit 34, e.g. LM-cut
    refusing the conditional effects FD's translator derives from a collapsed
    version-space export), ``TIMEOUT``, ``MEMOUT``, ``INTERNAL_ERROR``, and the
    satisficing ``UNSOLVABLE_INCOMPLETELY`` — means the tier was **not
    answered**, not that the task is unsolvable. Conflating the two is what made
    the 2026-07-26 blocks runs report 17 solvable instances as
    ``no_plan_complete`` (Prop. 2 claims unsolvability; a refusal certifies
    nothing).
    """
    return status == PlanGenerationResultStatus.UNSOLVABLE_PROVEN


def _fd_proved_unsolvable_name(status_name: str | None) -> bool:
    """``_fd_proved_unsolvable`` for a recorded ``status.name`` string."""
    return status_name == PlanGenerationResultStatus.UNSOLVABLE_PROVEN.name


# CERTIFY-stage search chain for --terminate-on hybrid-optimal. Both entries are
# A* with an ADMISSIBLE heuristic, so either one returns a cost-optimal plan on
# the relaxation and the relaxed-optimal certificate is preserved. LM-cut is
# tried first (far stronger); h^max is the fallback for the exports LM-cut
# refuses, and unlike LM-cut it supports conditional effects. Run through the
# satisficing ``fast-downward`` wrapper because ``fast-downward-opt`` accepts
# neither a search config nor a search time limit (its __init__ takes only
# log_level), which is why an unbounded certify solve could previously consume a
# whole job until the launcher SIGKILLed it.
CERTIFY_SEARCH_CHAIN: tuple[tuple[str, str], ...] = (
    ("astar(lmcut())", "lmcut"),
    ("astar(hmax())", "hmax"),
)


def _run_certify_fd(plan_problem, search_time_limit: str | None):
    """Bounded optimal certify solve with an admissible fallback.

    Returns ``(result, heuristic_label)``. Falls through to the next chain entry
    only on ``UNSUPPORTED_PROBLEM`` — a refusal, which a different heuristic may
    accept. TIMEOUT/MEMOUT are returned as-is: a weaker admissible heuristic
    would not beat the same budget, so retrying only burns it twice.
    """
    result = None
    label = CERTIFY_SEARCH_CHAIN[0][1]
    for search_config, label in CERTIFY_SEARCH_CHAIN:
        params: dict[str, str] = {"fast_downward_search_config": search_config}
        if search_time_limit:
            params["fast_downward_search_time_limit"] = search_time_limit
        result = _run_tier_fd(plan_problem, "fast-downward", params)
        if result.status != PlanGenerationResultStatus.UNSUPPORTED_PROBLEM:
            return result, label
    return result, label


def dump_certify_model(plan_problem, out_dir: str, iteration: int) -> str:
    """Write the model about to be handed to the CERTIFY planner as PDDL.

    Diagnostic path for ``--dump-certify-model``: the refusal that made the
    2026-07-26 blocks runs report solvable instances as ``no_plan_complete`` is a
    property of *this* export (FD's translator derives conditional effects from
    it, which LM-cut rejects), so reproducing it outside the loop needs the exact
    bytes the planner saw. Returns the created directory.
    """
    iter_dir = os.path.join(out_dir, f"iter_{iteration:03d}")
    os.makedirs(iter_dir, exist_ok=True)
    with _pddl_export_lock:
        writer = PDDLWriter(plan_problem)
        writer.write_domain(os.path.join(iter_dir, "domain.pddl"))
        writer.write_problem(os.path.join(iter_dir, "problem.pddl"))
    return iter_dir


class _EnvSimulatorShim:
    """The four ``SequentialSimulator`` calls DMPV makes, answered by an environment.

    ``is_applicable`` executes the action in the environment (one interaction)
    and keeps the result, so the ``apply`` that follows does not execute it again.
    Action objects are only used for their name.
    """

    def __init__(self, env):
        self.env = env
        self._last = None  # (state, action name, params) -> post state

    def get_initial_state(self):
        return self.env.up_initial_state()

    def is_goal(self, state) -> bool:
        return self.env.up_is_goal(state)

    def _probe(self, state, action, params):
        key = (state, action.name, tuple(params))
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        post = self.env.up_probe(state, action.name, tuple(params))[3]
        self._last = (key, post)
        return post

    def is_applicable(self, state, action, params) -> bool:
        return self._probe(state, action, params) is not None

    def apply(self, state, action, params):
        return self._probe(state, action, params)


def replay_validate_plan(plan, gt_problem, env) -> tuple[bool, str, int]:
    """Replay ``plan`` on a FRESH GT simulator from the PDDL initial state.

    Paper: Algorithm 2 ``Feedback(D)`` — decides ``pi_c is fully validated by D``,
    the precondition for ``PublishPlan(pi_c)`` and ``Solved <- true``.

    Tier actions are rebound to GT by base name, so this shares no state with the
    incremental rollout that produced the plan. Returns ``(valid, reason, steps)``.
    """
    v_sim = _EnvSimulatorShim(env)
    v_state = v_sim.get_initial_state()
    v_steps = 0
    for ai in plan.actions:
        base_name = ai.action.name.split("_version")[0]
        try:
            base_action = gt_problem.action(base_name)
        except Exception:
            return False, f"step {v_steps}: unknown action {base_name!r}", v_steps
        params = tuple(ai.actual_parameters)
        if not v_sim.is_applicable(v_state, base_action, params):
            pstr = ",".join(str(p) for p in params)
            return False, f"step {v_steps}: {base_name}({pstr}) not applicable", v_steps
        v_state = v_sim.apply(v_state, base_action, params)
        v_steps += 1
    if not v_sim.is_goal(v_state):
        return False, "plan executed but goal not satisfied", v_steps
    return True, "ok", v_steps


def write_plan_sidecar(plan, path) -> int:
    """Write ``plan`` as IPC one-action-per-line with GT base names; return steps."""
    plan_lines = []
    for ai in plan.actions:
        base = ai.action.name.split("_version")[0]
        argstr = " ".join(str(p) for p in ai.actual_parameters)
        plan_lines.append(f"({base} {argstr})" if argstr else f"({base})")
    path.write_text("\n".join(plan_lines) + "\n", encoding="utf-8")
    return len(plan_lines)

# Bounded length of the exploration probe walk used when the planner cascade
# is stuck (all tiers UNSAT).  Long enough to escape shallow prefixes, short
# enough to keep the interaction bill of a fallback round small.
EXPLORE_WALK_STEPS = 20

# --ms-suffix: consecutive UNSAT suffix attempts before backing off until the
# sound border changes (mirrors the DH-A* driver's suffix_fail_backoff).
MS_SUFFIX_FAIL_BACKOFF = 3


def _log_is_complete(path: Path) -> bool:
    """True when ``path`` holds a finished run (skip-if-done predicate)."""
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return "# end_utc:" in text and "[online loop]" in text


def inject_actions(base_problem, learned_problem):
    """Clone ``base_problem`` and replace its actions with the learned ones."""
    p = base_problem.clone()
    p.clear_actions()
    p.add_actions(learned_problem.actions)
    return p


def clone_with_up_initial(problem, up_state):
    """Clone ``problem`` so its initial values match ``up_state`` (for planning)."""
    p = problem.clone()
    for fl, _ in list(p.initial_values.items()):
        p.set_initial_value(fl, up_state.get_value(fl))
    return p


# PDDLWriter mutates the process-global UP Environment rename map; serialize
# exports when the parent still uses threads for orchestration.
_pddl_export_lock = threading.Lock()


def _run_tier_fd(plan_problem, planner_name: str, planner_params: dict):
    """Execute one FD call in-process and return its result (blocking).

    Used by the cascade path (single-threaded). Parallel mode must not call
    this concurrently — see ``_run_tier_fd_worker``.
    """
    with OneshotPlanner(
        name=planner_name,
        problem_kind=plan_problem.kind,
        params=planner_params,
    ) as planner:
        return planner.solve(plan_problem)


def _export_tier_pddl(plan_problem) -> tuple[str, str, str]:
    """Write ``plan_problem`` to a private tempdir; return (workdir, domain, problem)."""
    work = tempfile.mkdtemp(prefix="ascal_tier_")
    domain_path = os.path.join(work, "domain.pddl")
    problem_path = os.path.join(work, "problem.pddl")
    with _pddl_export_lock:
        writer = PDDLWriter(plan_problem)
        writer.write_domain(domain_path)
        writer.write_problem(problem_path)
    return work, domain_path, problem_path


def _run_tier_fd_worker(
    domain_path: str,
    problem_path: str,
    planner_name: str,
    planner_params: dict,
) -> tuple[str, list[tuple[str, list[str]]] | None]:
    """Child-process FD solve; returns ``(status_name, steps|None)``.

    Each worker parses PDDL into its own UP Environment, so concurrent plan
    parsing cannot corrupt the parent's rename map (the ``up_version*`` race
    seen with ``ThreadPoolExecutor`` + in-process ``OneshotPlanner.solve``).
    """
    up.shortcuts.get_environment().credits_stream = None
    fd_work = tempfile.mkdtemp(prefix="ascal_fd_")
    prev_cwd = os.getcwd()
    try:
        os.chdir(fd_work)
        problem = PDDLReader().parse_problem(domain_path, problem_path)
        with OneshotPlanner(
            name=planner_name,
            problem_kind=problem.kind,
            params=planner_params,
        ) as planner:
            result = planner.solve(problem)
        status_name = result.status.name
        if result.plan is None:
            return status_name, None
        steps: list[tuple[str, list[str]]] = []
        for action_instance in result.plan.actions:
            params: list[str] = []
            for param in action_instance.actual_parameters:
                if param.is_object_exp():
                    params.append(param.object().name)
                else:
                    params.append(str(param))
            steps.append((action_instance.action.name, params))
        return status_name, steps
    finally:
        try:
            os.chdir(prev_cwd)
        except OSError:
            pass
        shutil.rmtree(fd_work, ignore_errors=True)


def _run_tier_fd_worker_obj(
    plan_problem,
    planner_name: str,
    planner_params: dict,
) -> tuple[str, list[tuple[str, list[str]]] | None]:
    """Child-process FD solve on a pickled in-memory UP Problem — no PDDL round-trip.

    ``ProcessPoolExecutor`` pickles ``plan_problem`` across to the worker, so we
    skip the ``PDDLWriter`` + ``PDDLReader`` round-trip that ``_run_tier_fd_worker``
    pays every iteration (measured ~0.7s per large version-split border export vs
    ~0.01s to pickle the same problem). Process isolation is preserved, so UP's
    non-thread-safe rename map is still never shared across concurrent solves.
    Same ``(status_name, steps|None)`` contract as ``_run_tier_fd_worker``.
    """
    up.shortcuts.get_environment().credits_stream = None
    fd_work = tempfile.mkdtemp(prefix="ascal_fd_")
    prev_cwd = os.getcwd()
    try:
        os.chdir(fd_work)
        with OneshotPlanner(
            name=planner_name,
            problem_kind=plan_problem.kind,
            params=planner_params,
        ) as planner:
            result = planner.solve(plan_problem)
        status_name = result.status.name
        if result.plan is None:
            return status_name, None
        steps: list[tuple[str, list[str]]] = []
        for action_instance in result.plan.actions:
            params: list[str] = []
            for param in action_instance.actual_parameters:
                if param.is_object_exp():
                    params.append(param.object().name)
                else:
                    params.append(str(param))
            steps.append((action_instance.action.name, params))
        return status_name, steps
    finally:
        try:
            os.chdir(prev_cwd)
        except OSError:
            pass
        shutil.rmtree(fd_work, ignore_errors=True)


def _plan_from_steps(plan_problem, steps: list[tuple[str, list[str]]]):
    """Rebuild a ``SequentialPlan`` against ``plan_problem`` from name/param steps."""
    actions_by_name = {action.name: action for action in plan_problem.actions}
    objects_by_name = {obj.name: obj for obj in plan_problem.all_objects}
    instances: list[ActionInstance] = []
    for action_name, param_names in steps:
        action = actions_by_name.get(action_name)
        if action is None:
            raise RuntimeError(
                f"parallel FD plan references unknown action {action_name!r} "
                f"in tier problem (have {sorted(actions_by_name)})"
            )
        try:
            params = tuple(objects_by_name[name] for name in param_names)
        except KeyError as exc:
            raise RuntimeError(
                f"parallel FD plan references unknown object {exc.args[0]!r} "
                f"for action {action_name!r}"
            ) from exc
        instances.append(ActionInstance(action, params))
    return SequentialPlan(instances)


def sound_complete_convergence_report(learner: Learner, gt_problem) -> dict[str, Any]:
    """Per PDDL action convergence using ``learner.version_space_size``.

    Paper: reports the version-space collapse |T(M_C)| - |T(M_S)| -> 0 that
    Proposition 2 relies on; diagnostic only, it does not steer the search.

    An action is **converged** when its version-space has collapsed to a single
    hypothesis for both preconditions and effects (``L == U`` for pre and eff).
    """
    actions = list(gt_problem.actions)
    rep = learner.version_space_size
    per_action: dict[str, dict[str, Any]] = {}
    n_conv = 0
    for a in actions:
        r = rep.get(a.name, {})
        conv = bool(r.get("converged", False))
        if conv:
            n_conv += 1
        per_action[a.name] = {
            "converged": conv,
            "n_pre_interval": r.get("n_pre"),
            "n_eff_proxy": r.get("n_eff"),
            "total": r.get("total"),
        }
    return {
        "domain_action_count": len(actions),
        "converged_action_count": n_conv,
        "per_action": per_action,
        "criterion": "version_space_size",
    }


def _version_space_totals(report: dict[str, Any]) -> tuple[int, int]:
    """Sum per-action version-space sizes into ``(n_pre, total)``.

    Same aggregation as the DH-A* aggregator's ``_version_space_sums``, so
    DMVP and DH-A* ``.vshist.jsonl`` series plot on the same axes.
    """
    n_pre = 0
    total = 0
    for row in report.get("per_action", {}).values():
        try:
            n_pre += int(row.get("n_pre_interval") or 0)
            total += int(row.get("total") or 0)
        except (TypeError, ValueError):
            continue
    return n_pre, total


def _fd_alias_expansion(aliases_py: Path, alias: str) -> list[str] | None:
    """Exact driver argument list behind ``alias`` from FD's ``aliases.py``.

    Walks the file's AST for the ``ALIASES[alias] = [...]`` assignment and
    evaluates the literal.  Returns None when the alias is absent or not a
    plain literal (e.g. portfolio aliases built programmatically).
    """
    tree = ast.parse(aliases_py.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "ALIASES"
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == alias
        ):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return None
    return None


def _resolve_fd_config(
    fd_mode: str,
    fd_alias: str | None,
    fd_search_config: str | None,
    fd_search_time_limit: str | None = None,
) -> tuple[str, dict[str, str], str]:
    """Map CLI planner knobs to ``(engine_name, planner_params, mode_label)``.

    Advanced ``--fd-alias`` / ``--fd-search-config`` override ``--fd-mode`` and
    always use the satisficing UP engine ``fast-downward``.  Portfolio presets
    (``family == "portfolio"``) inject ``fast_downward_search_time_limit``
    (default ``DEFAULT_FD_PORTFOLIO_TIME_LIMIT``) because FD portfolios require
    a bound; see ``up_fast_downward`` CHANGES / engine ctor.
    """
    if fd_search_config is not None:
        params: dict[str, str] = {"fast_downward_search_config": fd_search_config}
        if fd_search_time_limit:
            params["fast_downward_search_time_limit"] = fd_search_time_limit
        return "fast-downward", params, "custom-search"
    if fd_alias is not None:
        params = {"fast_downward_alias": fd_alias}
        if fd_search_time_limit:
            params["fast_downward_search_time_limit"] = fd_search_time_limit
        return "fast-downward", params, f"alias:{fd_alias}"

    if fd_mode not in FD_MODE_PRESETS:
        raise ValueError(f"unknown --fd-mode {fd_mode!r}; choose from {FD_MODES}")
    engine, base_params, family = FD_MODE_PRESETS[fd_mode]
    params = dict(base_params)
    time_limit = fd_search_time_limit
    if family == "portfolio" and not time_limit:
        time_limit = DEFAULT_FD_PORTFOLIO_TIME_LIMIT
    if time_limit:
        params["fast_downward_search_time_limit"] = time_limit
    return engine, params, fd_mode


def _planner_full_spec(
    planner_params: dict[str, str],
    *,
    engine_name: str = "fast-downward",
    fd_mode: str | None = None,
) -> dict[str, Any]:
    """Full provenance of the planner configuration behind this run.

    Enriches the raw UP params with package versions, the vendored Fast
    Downward release, and — when an alias is used — its exact driver argument
    expansion, so the log records the search configuration itself rather than
    only an alias name.  Every lookup degrades to a ``*_unresolved`` note
    instead of failing the run.
    """
    spec: dict[str, Any] = {"engine": engine_name, **planner_params}
    if fd_mode is not None:
        spec["fd_mode"] = fd_mode
    from importlib.metadata import PackageNotFoundError, version

    for pkg in ("unified_planning", "up_fast_downward", "ascal"):
        try:
            spec[f"{pkg}_version"] = version(pkg)
        except PackageNotFoundError:
            spec[f"{pkg}_version"] = None
    try:
        import up_fast_downward

        driver_dir = Path(up_fast_downward.__file__).parent / "downward" / "driver"
        m = re.search(
            r'__version__\s*=\s*"([^"]+)"',
            (driver_dir / "version.py").read_text(encoding="utf-8"),
        )
        spec["fast_downward_version"] = m.group(1) if m else None
        alias = planner_params.get("fast_downward_alias") or ""
        if alias:
            spec["fast_downward_alias_expansion"] = _fd_alias_expansion(
                driver_dir / "aliases.py", alias
            )
        if engine_name == "fast-downward-opt" and "fast_downward_search_config" not in planner_params:
            spec["fast_downward_search_config"] = "astar(lmcut())"
            spec["optimality_guarantee"] = "optimal"
        if alias.startswith("seq-opt-") or fd_mode in ("lmcut", "bjolp"):
            spec.setdefault("optimality_guarantee", "optimal")
    except (ImportError, OSError, SyntaxError) as exc:
        spec["fd_provenance_unresolved"] = str(exc)
    return spec


class TierExporter:
    """Per-tier model export + plan-problem template, rebuilt only on change.

    Paper: Algorithm 2 ``Step`` — supplies the model argument of
    ``pi <- Plan(F,A,M,s_I,G)``. The sound tier is M_S, the complete tier is M_C;
    the intermediate ``border`` tier is an implementation optimisation with no
    counterpart in the pseudocode (see the module docstring).

    Detects learner-side change with border signatures so signature equality
    implies model equality: hypothesis-set *sizes* suffice for preconditions
    (ASCAL hypotheses only vanish or grow by one literal — audit F1), while
    effect hypotheses are hashed by content (an ambiguous atom can flip
    polarity with unchanged count under the positive tie-break).
    """

    def __init__(
        self,
        learner: Learner,
        gt_problem,
        *,
        border_export: str = "split",
        border_cap: int | None = None,
    ):
        """Args:
            border_export: which U-border export is the middle (workhorse) tier.
                ``"split"`` — ``upper_border_split()``, the published behaviour:
                version-splitting of ambiguous effect polarities; precise but the
                export explodes early (measured 1,056 actions on a fresh blocks
                learner → ~12 s FD translate per call). ``"single"`` —
                ``upper_border_single()``: compact non-contradictory U-border
                (4 actions, ~0.1 s).
            border_cap: optional ``max_completions_per_hp`` for the split
                export. Always safe: completeness is backed by the final tier,
                not the split.

        The final (``complete``) tier is **always** ``learner.complete_model()``
        — the full version space, one action per consistent ``(hp, he)`` pair.
        The true model is a consistent pair by the learner's L ⊆ true ⊆ U
        invariant, so this export is **transition-complete**: it cannot be UNSAT
        on a solvable instance, which is what backs both the all-tiers-UNSAT
        invariant (LOOP_ASCAL_EXPLAINED.md §4) and the ``no_plan`` ⇒ unsolvable
        claim (Prop. 2). The 2026-07-12 rewrite had silently substituted
        ``upper_border_single()``/``upper_border_split()`` here (maximal
        completions — NOT transition-complete), which made miconic's cascade go
        all-tiers-UNSAT mid-run; restored 2026-07-23 to the original
        ``loop_ascal_restart.py`` semantics. Cost note: ``complete_model()`` is
        exponential in ``|U_eff − L_eff|`` but is only ever exported when sound
        AND border are both UNSAT — empirically mid-run, after the version space
        has collapsed (a fresh border is wish-granting and always SAT).
        """
        if border_export not in ("split", "single"):
            raise ValueError(f"border_export must be 'split' or 'single', got {border_export!r}")
        split_capped = lambda l: l.upper_border_split(max_completions_per_hp=border_cap)
        split_full = lambda l: l.upper_border_split()
        single = lambda l: l.upper_border_single()
        if border_export == "split":
            border_fn = split_capped if border_cap is not None else split_full
        else:
            border_fn = single
        self._export_fn = {
            "sound": lambda l: l.sound_model(),
            "border": border_fn,
            "complete": lambda l: l.complete_model(),
        }
        self._learner = learner
        self._gt_problem = gt_problem
        self._signature: dict[str, tuple] = {}
        self._template: dict[str, Any] = {}
        self._exported: dict[str, Any] = {}
        self.export_count: Counter[str] = Counter()

    def _tier_signature(self, tier: str) -> tuple:
        """Content-faithful snapshot of the borders this tier's export reads."""
        if tier == "sound":
            pre, eff = self._learner.L_pre, self._learner.L_eff
        else:
            pre, eff = self._learner.U_pre, self._learner.U_eff
        sig = []
        for name in sorted(set(pre) | set(eff)):
            pre_sizes = tuple(sorted(len(h) for h in pre.get(name, ())))
            eff_content = tuple(
                sorted(tuple(sorted(map(str, h))) for h in _as_hypotheses(eff.get(name, ())))
            )
            sig.append((name, pre_sizes, eff_content))
        return tuple(sig)

    def refresh(self, tier: str) -> tuple[bool, tuple]:
        """Re-export ``tier`` iff its borders changed since the last export.

        Returns:
            ``(changed, signature)`` — ``changed`` is True when a new export
            (and plan-problem template) was built.
        """
        sig = self._tier_signature(tier)
        if sig == self._signature.get(tier):
            return False, sig
        exported = self._export_fn[tier](self._learner)
        self._exported[tier] = exported
        self._template[tier] = inject_actions(self._gt_problem, exported)
        self._signature[tier] = sig
        self.export_count[tier] += 1
        return True, sig

    def plan_problem(self, tier: str, carry_up_state):
        """Plan problem for ``tier`` rooted at ``carry_up_state`` (or the PDDL initial)."""
        template = self._template[tier]
        if carry_up_state is None:
            return template
        return clone_with_up_initial(template, carry_up_state)

    def exported(self, tier: str):
        """The most recently exported model for ``tier`` (see :meth:`refresh`)."""
        return self._exported[tier]


def _as_hypotheses(container) -> list:
    """Normalize a border container (dict values or iterable) to hypothesis sets."""
    if isinstance(container, dict):
        return list(container.values())
    return list(container)


def build_arg_parser(*, interaction_mode: str) -> argparse.ArgumentParser:
    """CLI shared by cascade and parallel entry points."""
    if interaction_mode not in ("cascade", "parallel"):
        raise ValueError(f"interaction_mode must be cascade|parallel, got {interaction_mode!r}")
    mode_blurb = (
        "sequential cascade sound → border → complete"
        if interaction_mode == "cascade"
        else "parallel sound‖border planning, dual rollout, shared learner"
    )
    ap = argparse.ArgumentParser(
        description=(
            f"ASCAL model-based planning loop ({mode_blurb}). "
            "Plan on learned models, validate on GT."
        ),
    )
    ap.add_argument("--domain", default="blocks")
    ap.add_argument(
        "--problem",
        default="problems/problem-00.pddl",
        help="Path under <benchmarks-root>/<domain>/, or shorthand like problem-00.",
    )
    ap.add_argument("--max-outer", type=int, default=500)
    ap.add_argument(
        "--time-limit",
        type=float,
        default=3600.0,
        help="Soft wall-clock budget in seconds, checked at each outer iteration (default 3600).",
    )
    ap.add_argument(
        "--carry-state",
        action="store_true",
        help=(
            "No-restart rollout policy: plan from the last valid simulator state "
            "of the previous iteration (default: restart from the PDDL initial)."
        ),
    )
    ap.add_argument(
        "--no-tier-backoff",
        action="store_true",
        help="Disable the UNSAT memo; every tier is re-solved every iteration (legacy behaviour).",
    )
    ap.add_argument(
        "--tiers",
        default=None,
        help=(
            "Comma-separated cascade tiers to attempt, in order (subset of "
            "sound,border,complete; default: all three). '--tiers border' plans only "
            "the frontier (upper_border_split); '--tiers sound,border' is the "
            "sound->frontier cascade. Used to probe skipping the sound tier in the "
            "optimal arm (see --terminate-on relaxed-optimal)."
        ),
    )
    ap.add_argument(
        "--terminate-on",
        choices=("first-goal", "relaxed-optimal", "hybrid-optimal"),
        default="first-goal",
        help=(
            "first-goal (default): stop at the first GT-goal-reaching rollout from "
            "any tier. relaxed-optimal: stop only when a RELAXATION tier "
            "(border/complete) plan reaches the GT goal -- with an optimal planner "
            "(--fd-mode lmcut) that plan is certified GT-optimal, since the frontier "
            "is a relaxation whose optimal cost lower-bounds GT and a GT-valid "
            "frontier-optimal plan achieves that bound. The cascade does not stop at a "
            "sound-tier plan in this mode (sound is feasible but not the certificate), "
            "so the frontier is always solved. hybrid-optimal: two-phase — EXPLORE "
            "with --fd-mode (fast/greedy) over the non-complete tiers in --tiers "
            "(e.g. 'sound,border') until the first GT-goal-reaching rollout from ANY "
            "tier, then switch to CERTIFY: replan with --fd-mode-certify (optimal, "
            "default lmcut) on the 'complete' tier only until a GT-valid complete-tier "
            "plan is found -- that plan is GT-optimal by the same relaxed-optimal "
            "argument, restricted to the complete tier. Requires 'complete' in --tiers. "
            "Learner state (probes/demos) persists across the phase switch -- this is "
            "one continuous run, not two. Uses --fd-mode's satisficing speed to bound "
            "the instance quickly, then pays the optimal-search cost only once, on the "
            "smallest tier that must certify."
        ),
    )
    ap.add_argument(
        "--parallel-inmem",
        action="store_true",
        default=False,
        help=(
            "PARALLEL mode only (prototype): send the in-memory UP problem to the FD "
            "worker (pickled by the process pool) instead of writing/re-parsing PDDL "
            "text. Skips the ~0.7s-per-iteration PDDLWriter+PDDLReader round-trip on "
            "large version-split border exports that makes the default parallel path "
            "slower than the sequential cascade (see LOOP_ASCAL_EXPLAINED.md §3). No "
            "effect in cascade mode."
        ),
    )
    ap.add_argument(
        "--explore-on-stuck",
        action="store_true",
        default=False,
        help=(
            "DIAGNOSTIC ONLY — OFF by default. Under the algorithm's guarantees the "
            "sound -> border -> complete cascade must NEVER be simultaneously UNSAT for a "
            "solvable instance (see LOOP_ASCAL_EXPLAINED.md §4). With this flag OFF, such "
            "a cascade terminates as no_plan_complete so the violated invariant is "
            "surfaced. Enabling it instead probes export-applicable actions on GT and "
            "keeps looping; use it only to investigate WHY a stuck cascade occurred, "
            "never in a reported run."
        ),
    )
    ap.add_argument(
        "--no-explore-on-stuck",
        action="store_true",
        default=False,
        help=(
            "Deprecated no-op: explore-on-stuck is now OFF by default, so this flag has "
            "no effect. Kept only so older command lines still parse."
        ),
    )
    ap.add_argument(
        "--ms-suffix",
        action="store_true",
        help=(
            "After a permissive-tier rollout, attempt a sound-model (M_S) plan "
            "from its last valid GT state; a SAT suffix is GT-valid (Prop. 1), "
            "so executed prefix + suffix ends the run at the goal. Consecutive "
            f"UNSATs ({MS_SUFFIX_FAIL_BACKOFF}) back off until the sound border "
            "changes."
        ),
    )
    ap.add_argument(
        "--track-version-space",
        action="store_true",
        help=(
            "Sample the ASCAL version-space size at t=0 and after every outer "
            "iteration into a <problem>.vshist.jsonl sidecar (DH-A* format: "
            "iteration/elapsed/probes/vs_n_pre/vs_total/converged_action_count), "
            "written line-buffered so a killed run keeps its samples."
        ),
    )
    ap.add_argument(
        "--fd-mode",
        choices=FD_MODES,
        default=DEFAULT_FD_MODE,
        help=(
            "Fast Downward preset (up-fast-downward 0.5.2 / FD 24.06+): "
            "satisficing lama-first|hff|lama|lama-2011|autotune|fdss-2023; "
            "optimal lmcut|bjolp. Default: lama-first (paper). "
            "Overridden by --fd-alias / --fd-search-config."
        ),
    )
    fd = ap.add_mutually_exclusive_group()
    fd.add_argument(
        "--fd-alias",
        default=None,
        help=(
            "Advanced: raw Fast Downward --alias (forces engine fast-downward; "
            f"overrides --fd-mode). Single-config examples: {DEFAULT_FD_ALIAS}, "
            "seq-opt-lmcut; portfolios: seq-sat-fdss-2023 (set --fd-search-time-limit)."
        ),
    )
    fd.add_argument(
        "--fd-search-config",
        default=None,
        help=(
            "Advanced: raw FD --search string (forces engine fast-downward; "
            "overrides --fd-mode). No spaces, e.g. "
            "'lazy_greedy([ff()],preferred=[ff()])'."
        ),
    )
    ap.add_argument(
        "--fd-search-time-limit",
        default=None,
        metavar="LIMIT",
        help=(
            "Passed to UP as fast_downward_search_time_limit (FD --search-time-limit). "
            f"Required for portfolios; --fd-mode fdss-2023 defaults to "
            f"{DEFAULT_FD_PORTFOLIO_TIME_LIMIT} when unset. Examples: 30s, 5m."
        ),
    )
    ap.add_argument(
        "--fd-mode-certify",
        choices=FD_MODES,
        default="lmcut",
        help=(
            "CERTIFY-phase planner, only used when --terminate-on hybrid-optimal "
            "(ignored otherwise). Should be an optimal preset (lmcut default, or "
            "bjolp) so the complete-tier plan it returns is a valid optimality "
            "certificate; see --terminate-on hybrid-optimal."
        ),
    )
    ap.add_argument(
        "--certify-search-time-limit",
        default=None,
        metavar="SECONDS",
        help=(
            "Per-solve FD search budget for the CERTIFY stage (hybrid-optimal only). "
            "Unset = unbounded, the pre-2026-07-27 behaviour: a single certify solve "
            "on a large version-space export can then outlive the run's own soft "
            "budget (checked only between outer iterations) until the launcher kills "
            "the job, losing the log and the incumbent. With a budget, a certify "
            "solve that overruns ends the run cleanly and the explore incumbent is "
            "still published as <stem>.feasible.plan."
        ),
    )
    ap.add_argument(
        "--dump-certify-model",
        default=None,
        metavar="DIR",
        help=(
            "Diagnostic only (hybrid-optimal): write the exact model handed to the "
            "CERTIFY planner to DIR/iter_<NNN>/{domain,problem}.pddl on every certify "
            "solve, plus a meta.json recording the chain entry that answered. Lets the "
            "LM-cut refusal (FD exit 34) be reproduced outside the loop with "
            "analyze_certify_refusal.py. Off by default: it costs a PDDLWriter "
            "round-trip per certify iteration."
        ),
    )
    ap.add_argument(
        "--border-export",
        choices=("split", "single"),
        default="split",
        help=(
            "Middle-tier U-border export: 'split' = upper_border_split(), the published "
            "behaviour; 'single' = compact upper_border_single() (measured 107x "
            "cheaper FD calls early on), with the uncapped split as final fallback."
        ),
    )
    ap.add_argument(
        "--border-cap",
        type=int,
        default=None,
        metavar="K",
        help=(
            "max_completions_per_hp for the split export (only when it is not the "
            "final tier; a capped split is not guaranteed complete)."
        ),
    )
    ap.add_argument("--skip-if-done", action="store_true", default=True)
    ap.add_argument("--no-skip-if-done", dest="skip_if_done", action="store_false")
    ap.add_argument("--quiet", action="store_true", default=True)
    ap.add_argument("--log-file", type=Path, default=None, metavar="PATH")
    ap.add_argument("--no-log-file", action="store_true")
    ap.add_argument("--console", action="store_true")
    ap.add_argument("--benchmarks-root", type=Path, default=None, metavar="DIR")
    ap.add_argument("--results-root", type=Path, default=None, metavar="DIR")
    return ap


def run_dmpv(
    args,
    task,
    env,
    *,
    interaction_mode: str = "cascade",
    log_file_path=None,
    console: bool = False,
    on_line=None,
    header_lines=None,
    learner=None,
) -> dict:
    """Run the model-based loop.

    Paper: Algorithm 1 — the driver loop, and Algorithm 2 ``Step``/``Feedback``
    inlined into it: each outer iteration re-exports the models
    (``ASCAL.Models()``), plans on them (``pi <- Plan(F,A,M,s_I,G)``), executes the
    candidate on the GT simulator (``Query``), and feeds the trace back
    (``ASCAL.Update(D)``).

    Args:
        interaction_mode: ``"cascade"`` (paper sequential tiers) or
            ``"parallel"`` (sound‖border plan, dual GT rollout, shared learner).
    """
    args.interaction_mode = interaction_mode
    log_lines: list[str] = []

    if args.tiers:
        selected_tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
        bad = [t for t in selected_tiers if t not in TIERS]
        if bad:
            raise SystemExit(f"error: --tiers has unknown tier(s) {bad}; choose from {TIERS}")
        if not selected_tiers:
            raise SystemExit("error: --tiers is empty")
    else:
        selected_tiers = TIERS
    args.selected_tiers = selected_tiers

    if args.terminate_on == "hybrid-optimal":
        if "complete" not in selected_tiers:
            raise SystemExit(
                "error: --terminate-on hybrid-optimal requires 'complete' in --tiers "
                "-- EXPLORE keeps it as a fallback (border can go persistently UNSAT "
                "on some domains, e.g. miconic; complete cannot on a solvable "
                "instance) and CERTIFY always plans on it"
            )
        if interaction_mode != "cascade":
            raise SystemExit(
                "error: --terminate-on hybrid-optimal is only implemented for "
                "interaction_mode='cascade' (loop_ascal_cascade.py)"
            )

    if args.fd_search_config is not None and " " in args.fd_search_config:
        print(
            "error: --fd-search-config must not contain spaces "
            "(up_fast_downward splits the string on whitespace)",
            file=sys.stderr,
        )
        raise SystemExit(2)

    planner_name, planner_params, fd_mode_label = _resolve_fd_config(
        args.fd_mode,
        args.fd_alias,
        args.fd_search_config,
        args.fd_search_time_limit,
    )
    # Library option DMPVConfig.planner_engine: any Unified Planning engine
    # for the tiers (certification of hybrid-optimal stays on Fast Downward).
    if getattr(args, "planner_engine", None):
        planner_name = args.planner_engine
        planner_params = dict(getattr(args, "planner_engine_params", None) or {})
        fd_mode_label = f"engine:{planner_name}"
    certify_planner_name = certify_planner_params = certify_fd_mode_label = None
    if args.terminate_on == "hybrid-optimal":
        certify_planner_name, certify_planner_params, certify_fd_mode_label = _resolve_fd_config(
            args.fd_mode_certify, None, None, args.fd_search_time_limit
        )

    console_out = console

    # FD writes translator/plan artifacts in cwd; isolate parallel runs.
    _fd_workdir = tempfile.mkdtemp(prefix="ascal_")
    _orig_cwd = os.getcwd()
    os.chdir(_fd_workdir)

    log_fp = None
    vs_fp = None
    # Process pool: each FD call gets its own UP Environment (see module doc).
    parallel_executor = (
        concurrent.futures.ProcessPoolExecutor(max_workers=2)
        if interaction_mode == "parallel"
        else None
    )

    def emit(msg: str = "") -> None:
        """Write one line to the run log and, when enabled, echo it to the console."""
        log_lines.append(msg)
        if on_line is not None:
            on_line(msg)
        if log_fp is not None:
            log_fp.write(msg + "\n")
            log_fp.flush()
        if console_out:
            print(msg)

    try:
        if log_file_path is not None:
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            log_fp = open(log_file_path, "w", encoding="utf-8", buffering=1)
            if header_lines is None:
                print(
                    f"[loop_ascal_{interaction_mode}] log file: {log_file_path}",
                    file=sys.stderr,
                )
            if header_lines is None:
                emit(f"# argv: {sys.argv}")
                emit(f"# log_file: {log_file_path}")
            for line in header_lines or ():
                emit(line)
            emit(f"# start_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")

        vs_path = None
        if args.track_version_space and log_file_path is not None:
            vs_path = log_file_path.with_suffix(".vshist.jsonl")
            vs_fp = open(vs_path, "w", encoding="utf-8", buffering=1)

        # Template problem: vocabulary, objects, s_I and G of the task, no dynamics.
        gt_problem = task.problem
        from ...learning import ASCALLearner  # local import: avoids a cycle

        library_learner = learner if learner is not None else ASCALLearner(task)
        learner = library_learner.ascal
        all_ground_literals = list(gt_problem.initial_values.keys())
        literal_descriptors = build_literal_descriptors(all_ground_literals)

        emit(f"Loaded: {task.name}")
        # Full planner provenance: versions + the alias's exact FD argument
        # expansion (the same params drive the cascade, --ms-suffix, and the
        # post-loop sound check).
        emit(
            "[planner_config] "
            + json.dumps(
                _planner_full_spec(
                    planner_params,
                    engine_name=planner_name,
                    fd_mode=fd_mode_label,
                ),
                sort_keys=True,
            )
        )
        emit(
            "[config] "
            + json.dumps(
                {
                    "carry_state": bool(args.carry_state),
                    "tier_backoff": not args.no_tier_backoff,
                    "tiers": list(args.selected_tiers),
                    "terminate_on": args.terminate_on,
                    "interaction_mode": interaction_mode,
                    "border_export": args.border_export,
                    "border_cap": args.border_cap,
                    "explore_on_stuck": args.explore_on_stuck,
                    "ms_suffix": bool(args.ms_suffix),
                    "track_version_space": bool(args.track_version_space),
                    "fd_mode": fd_mode_label,
                    "fd_engine": planner_name,
                    "fd_mode_certify": certify_fd_mode_label,
                    "fd_engine_certify": certify_planner_name,
                    "time_limit_sec": args.time_limit,
                    "max_outer": args.max_outer,
                },
                sort_keys=True,
            )
        )
        if args.terminate_on == "hybrid-optimal":
            emit(
                "[planner_config_certify] "
                + json.dumps(
                    {
                        **_planner_full_spec(
                            certify_planner_params,
                            engine_name=certify_planner_name,
                            fd_mode=certify_fd_mode_label,
                        ),
                        # What the CERTIFY stage actually runs: A* over an
                        # admissible chain via the satisficing wrapper (the only
                        # one that accepts a search config / time limit). Every
                        # entry is admissible, so the relaxed-optimal certificate
                        # holds whichever one answers.
                        "certify_search_chain": [c for c, _ in CERTIFY_SEARCH_CHAIN],
                        "certify_search_time_limit": args.certify_search_time_limit,
                    },
                    sort_keys=True,
                )
            )

        if args.border_export == "single" and args.border_cap is not None:
            emit("# note: --border-cap ignored with --border-export single (split is the final tier)")
        exporter = TierExporter(
            learner,
            gt_problem,
            border_export=args.border_export,
            border_cap=args.border_cap if args.border_export == "split" else None,
        )
        gt_sim = _EnvSimulatorShim(env)
        initial_state = gt_sim.get_initial_state()
        initial_sig = state_to_signature(initial_state, literal_descriptors)

        def rollout(plan, start_state):
            """Execute ``plan`` on GT from ``start_state``.

            Paper: Algorithm 1 — ``D <- D U Query(i)``: every action of ``plan`` is an
            instruction executed on the GT simulator, and the resulting transitions are the
            demonstrations handed to ``ASCAL.Update(D)``.

            Returns ``(positives, neg_demo, final_up_state_or_none, carry_state)``
            where ``carry_state`` is the last valid state of the walk and
            ``final_up_state`` is None iff some step was inapplicable on GT.

            Transitions already ingested in an earlier batch are omitted from
            the returned demonstrations — GT is deterministic, so a repeated
            ``(state, action, params)`` key re-derives a demonstration the
            learner has already processed (the ``_seen_probe_keys`` guard of
            the DH-A* core).  Every step is still executed on GT and billed
            as an interaction.  State signatures are chained (step k's post
            signature is step k+1's pre signature) so each state is converted
            once instead of twice.
            """
            nonlocal gt_interactions, demo_repeat_skips
            positives = []
            neg_demo = None
            final_up_state = None
            state = start_state
            state_sig = state_to_signature(state, literal_descriptors)
            for ai in plan.actions:
                base_name = ai.action.name.split("_version")[0]
                base_action = gt_problem.action(base_name)
                params = tuple(ai.actual_parameters)
                key = (state_sig, base_name, tuple(map(str, params)))
                new_transition = key not in seen_transitions
                if new_transition:
                    seen_transitions.add(key)
                else:
                    demo_repeat_skips += 1
                gt_interactions += 1
                if not gt_sim.is_applicable(state, base_action, params):
                    if new_transition:
                        neg_demo = Demonstration(
                            pre_state=signature_to_state(state_sig),
                            action=VAction(base_name, tuple(str(p) for p in params)),
                            post_state=None,
                        )
                    break
                post = gt_sim.apply(state, base_action, params)
                post_sig = state_to_signature(post, literal_descriptors)
                if new_transition:
                    positives.append(
                        Demonstration(
                            pre_state=signature_to_state(state_sig),
                            action=VAction(base_name, tuple(str(p) for p in params)),
                            post_state=signature_to_state(post_sig),
                        )
                    )
                state = post
                state_sig = post_sig
            else:
                final_up_state = state
            return positives, neg_demo, final_up_state, state

        _t_model0 = time.perf_counter()
        exporter.refresh("sound")
        _t_model1 = time.perf_counter()
        _n_init = len(list(exporter.exported("sound").actions))
        emit(
            f"[timing] initial UP export (sound): {_t_model1 - _t_model0:.4f}s  |  inject: 0.0000s"
        )
        emit(f"Planning actions (sound): {_n_init}")

        stats = {
            "plan_found": 0,
            "plan_found_sound": 0,
            "plan_found_border": 0,
            "plan_found_complete": 0,
            "plan_verified": 0,
            "plan_spurious": 0,
            "no_plan": 0,
        }
        cascade = {
            "solve_calls": Counter(),
            "unsat": Counter(),
            "refused": Counter(),
            "backoff_skips": Counter(),
        }
        # Last FD status per tier, so the stop reason can tell a certified
        # "no plan exists" (Prop. 2) from a tier that was never answered.
        tier_status: dict[str, str] = {}
        certify_heuristic_used: str | None = None

        demo_step = 0
        demo_pos_total = 0
        demo_neg_total = 0
        demo_pos_by_action: Counter[str] = Counter()
        demo_neg_by_action: Counter[str] = Counter()
        _t_loop_start = time.perf_counter()
        winning_plan = None  # the plan that reached the GT goal (for post-loop validation)
        # Anytime incumbent: a GT-valid goal-reaching plan from the EXPLORE stage,
        # kept so a certify phase that never lands cannot discard a solved instance.
        feasible_plan = None
        feasible_plan_source: str | None = None
        version_space_history: list[dict[str, Any]] = []

        def sample_version_space(iteration: int) -> None:
            """Append one version-space sample (sample k = state after k outer
            iterations); line-buffered to the sidecar so kills lose nothing."""
            if not args.track_version_space:
                return
            rep = sound_complete_convergence_report(learner, gt_problem)
            n_pre, total = _version_space_totals(rep)
            row = {
                "converged_action_count": rep.get("converged_action_count", 0),
                "demos": demo_step,
                "elapsed": round(time.perf_counter() - _t_loop_start, 6),
                "iteration": iteration,
                "probes": gt_interactions,
                "vs_n_pre": n_pre,
                "vs_total": total,
            }
            version_space_history.append(row)
            if vs_fp is not None:
                vs_fp.write(json.dumps(row, sort_keys=True) + "\n")

        goal_reached = False
        stop_reason = None
        i = -1
        _sum_export_build = 0.0
        _sum_solve = 0.0
        _sum_rollout = 0.0
        _sum_learn = 0.0
        carry_up_state = None  # None -> plan/execute from the PDDL initial
        # Per-tier UNSAT memo: (model signature, start-state signature) of the
        # last unsolvable call.  Skipping while both are unchanged is exact:
        # the same planner input cannot become solvable.
        unsat_memo: dict[str, tuple] = {}
        # Ingest dedup shared by rollouts and exploration probes, keyed by
        # (state signature, base action, params).  GT is deterministic, so a
        # repeated key re-derives an already-processed demonstration: skip the
        # learner ingest, keep the GT execution (and its interaction bill).
        seen_transitions: set[tuple] = set()
        gt_interactions = 0     # GT action attempts (rollout steps + probes)
        demo_repeat_skips = 0   # demonstrations skipped by the dedup guard
        # Exploration-fallback state (stuck cascade): probe simulator cached
        # per border signature (the DH-A* `_mc_sim` pattern — applicability at
        # a GT walk state is queried directly, no per-step problem clone or
        # simulator build), plus a stagnation counter for the stop condition.
        probe_sim = None
        probe_sim_sig: tuple | None = None
        explore_rounds = 0
        consecutive_dry_explores = 0
        explore_rng = random.Random(0)
        # --ms-suffix backoff: after MS_SUFFIX_FAIL_BACKOFF consecutive UNSAT
        # suffix calls, skip further attempts until the sound border changes.
        ms_suffix_stats: Counter[str] = Counter()
        ms_suffix_failures = 0
        ms_suffix_backoff_sig: tuple | None = None
        # Deepest recent GT state (last valid rollout state, kept even in
        # restart mode): exploration probes there, not at the planning root —
        # s0 may structurally lack situations for some actions (e.g. blocks
        # towers never allow pickup at s0).
        last_valid_state = None

        sample_version_space(0)  # t=0 seed: the untouched version space

        first_kind_problem = inject_actions(gt_problem, exporter.exported("sound"))
        # hybrid-optimal switches engine (hff -> lmcut) between the EXPLORE and
        # CERTIFY phases, so the persistent OneshotPlanner used by every other
        # mode doesn't fit; each hybrid solve opens/closes its own via
        # _run_tier_fd instead (nullcontext keeps this branch a no-op elsewhere).
        hybrid = args.terminate_on == "hybrid-optimal"
        planner_cm = (
            contextlib.nullcontext(None)
            if hybrid
            else OneshotPlanner(
                name=planner_name,
                problem_kind=first_kind_problem.kind,
                params=planner_params,
            )
        )
        # EXPLORE keeps the full --tiers list (so "complete" is still a
        # fallback if border ever goes persistently UNSAT, e.g. miconic --
        # see NEXT_STEPS_MODEL_BASED.md "complete tier is load-bearing").
        # CERTIFY narrows to complete-only once EXPLORE finds a GT-valid plan.
        stage = "explore" if hybrid else "certify"
        with planner_cm as planner:
            while (i + 1) < args.max_outer:
                if time.perf_counter() - _t_loop_start > args.time_limit:
                    stop_reason = "timeout"
                    break
                i += 1
                goal_reached = False
                plan = None
                plan_source: str | None = None
                # Plans found this iteration, keyed by tier. Cascade fills at
                # most one; parallel may fill sound and border (and complete).
                tier_plans: dict[str, Any] = {}
                current_tiers = (
                    ("complete",) if (hybrid and stage == "certify") else args.selected_tiers
                )

                if carry_up_state is not None:
                    emit("[carry] planning from previous iteration last valid state")
                    # frozenset: hashable, order-free equality for the memo key
                    start_sig = state_to_signature(carry_up_state, literal_descriptors)
                else:
                    start_sig = "s0"

                if interaction_mode == "parallel":
                    # Plan sound and border concurrently; wait for BOTH so every
                    # returned plan can be rolled out on GT. Exploratory demos
                    # then refine the shared learner (and thus the sound model)
                    # even when sound also returned a plan. Falls through to
                    # complete sequentially only if both are UNSAT/skipped.
                    assert parallel_executor is not None
                    t_race0 = time.perf_counter()
                    race_problems: dict[str, tuple] = {}
                    for tier in ("sound", "border"):
                        t_e0 = time.perf_counter()
                        changed, sig = exporter.refresh(tier)
                        _sum_export_build += time.perf_counter() - t_e0
                        memo_key = (sig, start_sig)
                        if not args.no_tier_backoff and unsat_memo.get(tier) == memo_key:
                            cascade["backoff_skips"][tier] += 1
                            continue
                        race_problems[tier] = (
                            exporter.plan_problem(tier, carry_up_state),
                            memo_key,
                        )

                    if len(race_problems) >= 1:
                        tier_pddl_dirs: list[str] = []
                        futures: dict[concurrent.futures.Future, tuple[str, Any]] = {}
                        try:
                            for tier, (prob, _memo) in race_problems.items():
                                if args.parallel_inmem:
                                    # Prototype: pickle the in-memory problem to the
                                    # worker (no PDDL write/re-parse round-trip).
                                    fut = parallel_executor.submit(
                                        _run_tier_fd_worker_obj,
                                        prob,
                                        planner_name,
                                        planner_params,
                                    )
                                else:
                                    work, dom, prb = _export_tier_pddl(prob)
                                    tier_pddl_dirs.append(work)
                                    fut = parallel_executor.submit(
                                        _run_tier_fd_worker,
                                        dom,
                                        prb,
                                        planner_name,
                                        planner_params,
                                    )
                                futures[fut] = (tier, prob)
                            done, _pending = concurrent.futures.wait(
                                futures,
                                return_when=concurrent.futures.ALL_COMPLETED,
                            )
                            for fut in done:
                                tier, prob = futures[fut]
                                status_name, steps = fut.result()
                                status = PlanGenerationResultStatus[status_name]
                                cascade["solve_calls"][tier] += 1
                                tier_status[tier] = status_name
                                if _fd_solved(status) and steps is not None:
                                    tier_plans[tier] = _plan_from_steps(prob, steps)
                                else:
                                    if _fd_proved_unsolvable(status):
                                        cascade["unsat"][tier] += 1
                                    else:
                                        cascade["refused"][tier] += 1
                                    unsat_memo[tier] = race_problems[tier][1]
                        finally:
                            for work in tier_pddl_dirs:
                                shutil.rmtree(work, ignore_errors=True)
                    _sum_solve += time.perf_counter() - t_race0

                    if not tier_plans:
                        t_e0 = time.perf_counter()
                        changed, sig = exporter.refresh("complete")
                        _sum_export_build += time.perf_counter() - t_e0
                        memo_key = (sig, start_sig)
                        if args.no_tier_backoff or unsat_memo.get("complete") != memo_key:
                            plan_problem = exporter.plan_problem("complete", carry_up_state)
                            t0 = time.perf_counter()
                            result = planner.solve(plan_problem)
                            _sum_solve += time.perf_counter() - t0
                            cascade["solve_calls"]["complete"] += 1
                            tier_status["complete"] = result.status.name
                            if _fd_solved(result.status):
                                tier_plans["complete"] = result.plan
                            else:
                                if _fd_proved_unsolvable(result.status):
                                    cascade["unsat"]["complete"] += 1
                                else:
                                    cascade["refused"]["complete"] += 1
                                unsat_memo["complete"] = memo_key
                        else:
                            cascade["backoff_skips"]["complete"] += 1
                else:
                    for tier in current_tiers:
                        t_e0 = time.perf_counter()
                        changed, sig = exporter.refresh(tier)
                        _sum_export_build += time.perf_counter() - t_e0
                        memo_key = (sig, start_sig)
                        if not args.no_tier_backoff and unsat_memo.get(tier) == memo_key:
                            cascade["backoff_skips"][tier] += 1
                            continue
                        plan_problem = exporter.plan_problem(tier, carry_up_state)
                        t0 = time.perf_counter()
                        if hybrid and stage == "certify":
                            dump_dir = None
                            if args.dump_certify_model:
                                dump_dir = dump_certify_model(
                                    plan_problem, args.dump_certify_model, i
                                )
                            result, certify_h = _run_certify_fd(
                                plan_problem, args.certify_search_time_limit
                            )
                            if dump_dir is not None:
                                with open(
                                    os.path.join(dump_dir, "meta.json"), "w"
                                ) as meta_fp:
                                    json.dump(
                                        {
                                            "iteration": i,
                                            "tier": tier,
                                            "answered_by": certify_h,
                                            "status": result.status.name,
                                            "certify_search_chain": [
                                                c for c, _ in CERTIFY_SEARCH_CHAIN
                                            ],
                                            "certify_search_time_limit":
                                                args.certify_search_time_limit,
                                            "n_actions": len(plan_problem.actions),
                                            "n_fluents": len(plan_problem.fluents),
                                        },
                                        meta_fp,
                                        indent=2,
                                        sort_keys=True,
                                    )
                                emit(f"[certify_model_dump] {dump_dir}")
                            if certify_h != certify_heuristic_used:
                                # Only ever changes on an LM-cut refusal; record it
                                # so the run's optimality provenance stays auditable.
                                certify_heuristic_used = certify_h
                                emit(f"[certify_heuristic] using astar({certify_h}()) "
                                     f"at iter {i}")
                        elif hybrid:
                            result = _run_tier_fd(plan_problem, planner_name, planner_params)
                        else:
                            result = planner.solve(plan_problem)
                        _sum_solve += time.perf_counter() - t0
                        cascade["solve_calls"][tier] += 1
                        tier_status[tier] = result.status.name
                        if _fd_solved(result.status):
                            tier_plans[tier] = result.plan
                            # relaxed-optimal: a sound plan is feasible but not the
                            # optimality certificate, so keep cascading until a
                            # relaxation tier (border/complete) is solved; then stop.
                            # (hybrid-optimal's certify stage never includes "sound"
                            # in current_tiers, so this branch is relaxed-optimal-only.)
                            if args.terminate_on == "relaxed-optimal" and tier == "sound":
                                continue
                            break
                        if _fd_proved_unsolvable(result.status):
                            cascade["unsat"][tier] += 1
                        else:
                            cascade["refused"][tier] += 1
                        unsat_memo[tier] = memo_key

                pos_demos: list[Demonstration] = []
                neg_demo = None
                explore_negs: list[Demonstration] = []
                sim_carry_state = None
                sound_carry = None
                exploratory_carry = None
                exploratory_source: str | None = None
                goal_source: str | None = None
                relaxed_goal_reached = False  # a border/complete plan reached GT goal
                rollout_root = (
                    carry_up_state if carry_up_state is not None else initial_state
                )

                if tier_plans:
                    # Parallel: roll out every returned plan (sound then border
                    # then complete) so exploratory demos always reach the
                    # shared learner. Cascade: a single tier in tier_plans.
                    for tier in ("sound", "border", "complete"):
                        if tier not in tier_plans:
                            continue
                        plan_t = tier_plans[tier]
                        stats["plan_found"] += 1
                        stats[f"plan_found_{tier}"] += 1
                        t_r0 = time.perf_counter()
                        pos_t, neg_t, final_t, carry_t = rollout(plan_t, rollout_root)
                        _sum_rollout += time.perf_counter() - t_r0
                        pos_demos.extend(pos_t)
                        if neg_t is not None:
                            explore_negs.append(neg_t)
                        if final_t is not None:
                            stats["plan_verified"] += 1
                            if gt_sim.is_goal(final_t):
                                goal_reached = True
                                if tier in ("border", "complete"):
                                    relaxed_goal_reached = True
                                # Prefer sound when both tiers reach the goal.
                                if goal_source is None or tier == "sound":
                                    goal_source = tier
                        else:
                            stats["plan_spurious"] += 1
                        if carry_t is not None:
                            if tier == "sound":
                                sound_carry = carry_t
                            else:
                                exploratory_carry = carry_t
                                exploratory_source = tier

                    if args.terminate_on == "relaxed-optimal" and relaxed_goal_reached:
                        # Publish the certified-optimal frontier plan, not a feasible
                        # (possibly suboptimal) sound plan.
                        for _t in ("border", "complete"):
                            if _t in tier_plans:
                                plan_source = _t
                                plan = tier_plans[_t]
                                break
                    elif goal_source is not None:
                        plan_source = goal_source
                        plan = tier_plans[goal_source]
                    elif "sound" in tier_plans:
                        plan_source = "sound"
                        plan = tier_plans["sound"]
                    else:
                        plan_source = next(iter(tier_plans))
                        plan = tier_plans[plan_source]
                    # Carry for restart/--carry-state / ms-suffix: prefer sound
                    # when it rolled out; else the exploratory carry.
                    sim_carry_state = (
                        sound_carry if sound_carry is not None else exploratory_carry
                    )
                    if (
                        not goal_reached
                        and exploratory_carry is not None
                        and exploratory_source is not None
                    ):
                        # ms-suffix needs a non-sound prefix carry.
                        plan_source = exploratory_source
                        plan = tier_plans[exploratory_source]
                        sim_carry_state = exploratory_carry
                else:
                    stats["no_plan"] += 1
                    # INVARIANT: under the algorithm's guarantees the
                    # sound -> border -> complete cascade must NEVER be
                    # simultaneously UNSAT for a solvable instance
                    # (LOOP_ASCAL_EXPLAINED.md §4). Reaching this branch is an
                    # anomaly to investigate, not normal operation; by default
                    # (explore_on_stuck OFF) the run terminates as
                    # no_plan_complete below so the violation is surfaced.
                    emit(f"[no plan] all tiers UNSAT (outer i={i}) -- this should "
                         f"not happen; see LOOP_ASCAL_EXPLAINED.md §4.")
                    # --explore-on-stuck is a DIAGNOSTIC-ONLY opt-in: probe the
                    # export-applicable actions at the planning state on GT to
                    # refine the borders and keep looping, to help diagnose why
                    # the cascade got stuck. Never enabled in a reported run.
                    if args.explore_on_stuck:
                        # Bounded probe walk: at each visited state, probe every
                        # not-yet-probed export-applicable action on GT (the
                        # U_pre completeness invariant guarantees no truly
                        # applicable action is missed), then step through one
                        # successful probe.  Walking is what reaches situations
                        # the spurious-plan prefixes never create.
                        state = (
                            carry_up_state
                            if carry_up_state is not None
                            else (last_valid_state or initial_state)
                        )
                        _, border_sig = exporter.refresh("border")
                        if probe_sim is None or probe_sim_sig != border_sig:
                            _border_problem = exporter.plan_problem("border", None)
                            probe_sim = SequentialSimulator(problem=_border_problem)
                            # prune_actions=False: UP's static-fluent grounding
                            # optimization (GrounderHelper._purge_items_list)
                            # raises ValueError when a single parameter is
                            # constrained by >=1 static bool preconditions whose
                            # valid-object sets both try to remove the same
                            # already-removed object -- observed on miconic's
                            # learned border export (probes_0717, 2026-07-17;
                            # reproduced locally). Same fix as
                            # mono_weighted_core.py's _full_mc_ground; purely a
                            # grounding-efficiency toggle, not a correctness one
                            # -- ground_action still discards unsatisfiable
                            # candidates downstream either way.
                            probe_sim._grounder = GrounderHelper(
                                _border_problem, prune_actions=False
                            )
                            probe_sim._grounded_actions = None
                            probe_sim_sig = border_sig
                        new_probes = 0
                        for _step in range(EXPLORE_WALK_STEPS):
                            state_sig = state_to_signature(state, literal_descriptors)
                            pre_v = signature_to_state(state_sig)
                            next_state = None
                            applicable = list(
                                probe_sim.get_applicable_actions(state)
                            )
                            explore_rng.shuffle(applicable)
                            for act, params in applicable:
                                base_name = act.name.split("_version")[0]
                                key = (state_sig, base_name, tuple(map(str, params)))
                                already = key in seen_transitions
                                if not already:
                                    seen_transitions.add(key)
                                    new_probes += 1
                                else:
                                    demo_repeat_skips += 1
                                base_action = gt_problem.action(base_name)
                                gt_interactions += 1
                                if gt_sim.is_applicable(state, base_action, params):
                                    post = gt_sim.apply(state, base_action, params)
                                    if not already:
                                        pos_demos.append(
                                            Demonstration(
                                                pre_state=pre_v,
                                                action=VAction(
                                                    base_name,
                                                    tuple(str(q) for q in params),
                                                ),
                                                post_state=signature_to_state(
                                                    state_to_signature(
                                                        post, literal_descriptors
                                                    )
                                                ),
                                            )
                                        )
                                    if next_state is None:
                                        next_state = post
                                elif not already:
                                    explore_negs.append(
                                        Demonstration(
                                            pre_state=pre_v,
                                            action=VAction(
                                                base_name, tuple(str(q) for q in params)
                                            ),
                                            post_state=None,
                                        )
                                    )
                            if next_state is None:
                                break
                            state = next_state
                        explore_rounds += 1
                        emit(
                            f"[explore] stuck cascade: probe walk collected "
                            f"{new_probes} new GT probes (round {explore_rounds})"
                        )
                        if new_probes == 0:
                            consecutive_dry_explores += 1
                        else:
                            consecutive_dry_explores = 0

                # --ms-suffix (Prop. 1): the rollout prefix reached
                # ``sim_carry_state`` through GT-valid steps; if the sound
                # model plans from there to the goal, prefix + suffix is a
                # GT-valid solution — finish now instead of restarting.
                # Sound-tier plans are excluded (already valid to their end),
                # as is the cascade's own start state (its sound tier was just
                # attempted or is UNSAT-memoized there).
                if (
                    args.ms_suffix
                    and plan is not None
                    and not goal_reached
                    and plan_source != "sound"
                    and sim_carry_state is not None
                ):
                    _, sound_sig = exporter.refresh("sound")
                    if (
                        ms_suffix_backoff_sig is not None
                        and sound_sig != ms_suffix_backoff_sig
                    ):
                        ms_suffix_failures = 0
                        ms_suffix_backoff_sig = None
                    suffix_sig = state_to_signature(sim_carry_state, literal_descriptors)
                    cascade_start_sig = initial_sig if start_sig == "s0" else start_sig
                    if suffix_sig == cascade_start_sig:
                        ms_suffix_stats["skip_same_state"] += 1
                    elif ms_suffix_failures >= MS_SUFFIX_FAIL_BACKOFF:
                        ms_suffix_stats["skip_backoff"] += 1
                    elif gt_sim.is_goal(sim_carry_state):
                        # zero-length suffix: the partial rollout already
                        # stranded us on a goal state reached via GT steps
                        goal_reached = True
                        ms_suffix_stats["goal_at_carry_state"] += 1
                        emit(f"[ms_suffix] carry state satisfies the goal (outer i={i})")
                    else:
                        ms_suffix_stats["attempts"] += 1
                        sfx_problem = exporter.plan_problem("sound", sim_carry_state)
                        t0 = time.perf_counter()
                        sfx_result = planner.solve(sfx_problem)
                        _sum_solve += time.perf_counter() - t0
                        if _fd_solved(sfx_result.status):
                            ms_suffix_stats["sat"] += 1
                            ms_suffix_failures = 0
                            sfx_pos, sfx_neg, sfx_final, sfx_carry = rollout(
                                sfx_result.plan, sim_carry_state
                            )
                            pos_demos.extend(sfx_pos)
                            if sfx_neg is not None:
                                explore_negs.append(sfx_neg)
                            sim_carry_state = sfx_carry
                            if sfx_final is None:
                                # Prop. 1 says a sound-model plan cannot fail
                                # on GT: reaching this line means the sound
                                # border is not sound.  Surface loudly, keep
                                # the run alive (the demos still refine).
                                ms_suffix_stats["prop1_violations"] += 1
                                emit(
                                    "[ms_suffix] WARNING: M_S suffix plan failed on GT "
                                    "— Prop. 1 violation, check learner soundness"
                                )
                            else:
                                goal_reached = gt_sim.is_goal(sfx_final)
                                if goal_reached:
                                    ms_suffix_stats["goal"] += 1
                                    emit(
                                        f"[ms_suffix] goal via M_S suffix (outer i={i}, "
                                        f"len={len(sfx_result.plan.actions)})"
                                    )
                                else:
                                    # also Prop. 1: a full M_S plan must achieve G
                                    ms_suffix_stats["prop1_goal_miss"] += 1
                                    emit(
                                        "[ms_suffix] WARNING: M_S suffix executed fully "
                                        "but missed the goal — Prop. 1 violation"
                                    )
                        else:
                            ms_suffix_stats["unsat"] += 1
                            ms_suffix_failures += 1
                            if ms_suffix_failures == MS_SUFFIX_FAIL_BACKOFF:
                                ms_suffix_backoff_sig = sound_sig
                            if args.carry_state:
                                # the next cascade would re-solve this exact
                                # (sound model, carry state) input first thing
                                unsat_memo["sound"] = (sound_sig, suffix_sig)

                if plan is not None and sim_carry_state is not None:
                    last_valid_state = sim_carry_state
                carry_up_state = (
                    sim_carry_state if (plan is not None and args.carry_state) else None
                )

                batch = pos_demos + explore_negs + ([neg_demo] if neg_demo is not None else [])
                t_l0 = time.perf_counter()
                lifted_batch = lift_demonstrations(batch, list(gt_problem.actions))
                for demo in lifted_batch:
                    an = demo.action.name
                    if demo.is_positive:
                        demo_pos_total += 1
                        demo_pos_by_action[an] += 1
                    else:
                        demo_neg_total += 1
                        demo_neg_by_action[an] += 1
                if lifted_batch:
                    learner.update_batch(lifted_batch)
                    demo_step += len(lifted_batch)
                _sum_learn += time.perf_counter() - t_l0
                sample_version_space(i + 1)

                if not args.quiet:
                    emit(
                        f">>> outer i={i} plan_source={plan_source!s} "
                        f"batch={len(lifted_batch)} goal_reached={goal_reached} stats={stats}"
                    )

                if plan is None:
                    if not args.explore_on_stuck:
                        # Default path: an all-tiers-UNSAT cascade must not
                        # happen under the algorithm's guarantees, so terminate
                        # and surface it rather than walking around it. (In
                        # hybrid-optimal CERTIFY, current_tiers is complete-only,
                        # which is transition-complete and cannot go UNSAT on a
                        # solvable instance, so this still only fires on a real
                        # invariant violation.)
                        #
                        # Only a planner-CERTIFIED unsolvable on the final tier
                        # supports the Prop. 2 reading. A refusal/timeout/memout
                        # means the tier was never answered, which certifies
                        # nothing -- reported as no_plan_unavailable so it can
                        # never be counted as an unsolvable instance.
                        final_tier = current_tiers[-1]
                        if _fd_proved_unsolvable_name(tier_status.get(final_tier)):
                            stop_reason = "no_plan_complete"
                        else:
                            stop_reason = "no_plan_unavailable"
                            emit(f"[no plan] final tier {final_tier!r} returned "
                                 f"{tier_status.get(final_tier)!r} -- NOT a proof of "
                                 f"unsolvability (the planner declined the task).")
                        break
                    if consecutive_dry_explores >= 2:
                        stop_reason = "no_plan_stalled"
                        break
                elif goal_reached:
                    if hybrid:
                        if stage == "explore":
                            # First GT-valid rollout from an explore tier: stop
                            # exploring, switch to the CERTIFY phase (complete
                            # tier, optimal planner) — same learner/probe state,
                            # one continuous run. Does not stop the loop.
                            emit(
                                f"[hybrid_stage] switch explore -> certify at iter {i} "
                                f"(explore incumbent plan_source={plan_source})"
                            )
                            stage = "certify"
                            # Retain the incumbent: this plan just executed on GT
                            # and reached the goal, so the instance is SOLVED even
                            # if certify never lands. Published post-loop as
                            # <stem>.feasible.plan -- deliberately NOT <stem>.plan,
                            # which the collector reads as an optimality certificate.
                            feasible_plan = plan
                            feasible_plan_source = plan_source
                            # Persist NOW, not post-loop. The CERTIFY stage can
                            # blow up in complete_model() *in process* (rover:
                            # 22 min with no FD subprocess, version space ~1e10),
                            # which no FD time limit bounds, so the job may be
                            # SIGKILLed before any post-loop code runs. Writing
                            # here guarantees an instance that reached the GT goal
                            # is never reported as unsolved.
                            if (not args.carry_state and log_file_path is not None
                                    and getattr(args, "post_run_checks", True)):
                                try:
                                    f_valid, f_reason, f_steps = replay_validate_plan(
                                        plan, gt_problem, env
                                    )
                                    emit(
                                        "[feasible_validation] "
                                        + json.dumps(
                                            {"valid": f_valid, "steps": f_steps,
                                             "plan_length": len(plan.actions),
                                             "plan_source": plan_source,
                                             "found_at_iter": i,
                                             "certified_optimal": False,
                                             "reason": f_reason},
                                            sort_keys=True,
                                        )
                                    )
                                    fp = log_file_path.with_suffix(".feasible.plan")
                                    n_steps = write_plan_sidecar(plan, fp)
                                    emit(f"[feasible_plan_file] {fp.name} ({n_steps} steps)")
                                except Exception as exc:
                                    emit(f"[feasible_plan_file] error: {exc}")
                        else:
                            # CERTIFY phase, current_tiers == ("complete",): a
                            # GT-valid complete-tier optimal plan is the certificate
                            # (same relaxed-optimal argument, restricted to complete).
                            stop_reason = "goal"
                            winning_plan = plan
                            break
                    elif args.terminate_on == "relaxed-optimal" and not relaxed_goal_reached:
                        # A sound-tier plan reached the goal: a valid GT solution but
                        # not the optimality certificate. Keep learning until the
                        # frontier's optimal plan is itself GT-valid.
                        pass
                    else:
                        stop_reason = "goal"
                        winning_plan = plan
                        break

        if stop_reason is None:
            stop_reason = "max_iterations"

        demo_action_names = sorted(set(demo_pos_by_action) | set(demo_neg_by_action))
        emit(
            "[demos_processed] "
            + json.dumps(
                {
                    "positive_total": demo_pos_total,
                    "negative_total": demo_neg_total,
                    "repeated_skipped": demo_repeat_skips,
                    "per_action": {
                        a: {
                            "positive": int(demo_pos_by_action[a]),
                            "negative": int(demo_neg_by_action[a]),
                        }
                        for a in demo_action_names
                    },
                },
                sort_keys=True,
            )
        )
        emit(
            "[sound_complete_convergence] "
            + json.dumps(sound_complete_convergence_report(learner, gt_problem))
        )
        emit(
            "[cascade_stats] "
            + json.dumps(
                {
                    "solve_calls": dict(cascade["solve_calls"]),
                    "unsat": dict(cascade["unsat"]),
                    "refused": dict(cascade["refused"]),
                    "certify_heuristic": certify_heuristic_used,
                    "backoff_skips": dict(cascade["backoff_skips"]),
                    "exports": dict(exporter.export_count),
                },
                sort_keys=True,
            )
        )
        # interaction = single GT action attempt (locked baseline unit);
        # includes repeats, which the ingest dedup skips but the bill counts.
        emit(
            "[interactions] "
            + json.dumps({"gt_action_attempts": gt_interactions})
        )
        # Library: the reported count stops here; the optional post-run checks
        # below execute extra actions that are not part of the algorithm.
        interactions_in_loop = gt_interactions
        post_run_checks = getattr(args, "post_run_checks", True)
        if args.ms_suffix:
            emit(
                "[ms_suffix_stats] "
                + json.dumps(dict(ms_suffix_stats), sort_keys=True)
            )
        if args.track_version_space:
            if vs_fp is not None:
                emit(
                    f"# version_space_history_file: {vs_path} "
                    f"({len(version_space_history)} samples)"
                )
            else:
                # console mode: no sidecar target, inline the series instead
                emit(
                    "[version_space_history] "
                    + json.dumps(version_space_history)
                )
        emit(
            "[timing] "
            + json.dumps(
                {
                    "export_sec": round(_sum_export_build, 4),
                    "solve_sec": round(_sum_solve, 4),
                    "rollout_sec": round(_sum_rollout, 4),
                    "learn_sec": round(_sum_learn, 4),
                },
                sort_keys=True,
            )
        )

        # Post-loop check: final sound model — planner SAT vs GT goal, from the
        # ORIGINAL PDDL initial for comparability across variants and runs.
        sound_post_loop_plan_found = False
        sound_post_loop_goal_gt = False
        if post_run_checks:
            exporter.refresh("sound")
            plan_problem_final_sound = exporter.plan_problem("sound", None)
            with OneshotPlanner(
                name=planner_name,
                problem_kind=plan_problem_final_sound.kind,
                params=planner_params,
            ) as planner_final:
                result_final = planner_final.solve(plan_problem_final_sound)
                if _fd_solved(result_final.status):
                    sound_post_loop_plan_found = True
                    _pos_f, _neg_f, final_up_f, _carry_f = rollout(
                        result_final.plan, initial_state
                    )
                    # final_up_f is None iff a step failed on GT (the returned
                    # neg demo may be suppressed by the ingest dedup guard)
                    if final_up_f is not None:
                        sound_post_loop_goal_gt = gt_sim.is_goal(final_up_f)

        emit(
            "[sound model post-loop] "
            f"plan_found={sound_post_loop_plan_found} "
            f"goal_on_gt={sound_post_loop_goal_gt}"
        )

        n_outer = max(0, i + 1)
        emit(
            f"[online loop] wall {time.perf_counter() - _t_loop_start:.3f}s  "
            f"(outer iterations={n_outer}, stop_reason={stop_reason!r}, "
            f"goal_reached={goal_reached})"
        )
        _stop_msgs = {
            "goal": "GT state after full simulated plan satisfies PDDL goals",
            "no_plan_complete": (
                "final tier CERTIFIED unsolvable (UNSOLVABLE_PROVEN) for sound, border, "
                "and complete"
            ),
            "no_plan_unavailable": (
                "final tier was not answered (refused/timeout/memout) -- this does NOT "
                "certify unsolvability; a retained incumbent, if any, is reported as "
                "[feasible_validation]"
            ),
            "no_plan_stalled": (
                "cascade UNSAT and exploration exhausted the export-applicable "
                "probes at the planning state (exports are not transition-complete; "
                "this does not certify unsolvability)"
            ),
            "max_iterations": f"reached MAX_OUTER_ITERATIONS ({args.max_outer}) without goal",
            "timeout": f"soft time limit ({args.time_limit:.0f}s) reached without goal",
        }
        emit(f"[stop] {stop_reason}: {_stop_msgs[stop_reason]}")
        if n_outer > 0:
            emit(
                f"[timing summary] total plan_model_export={_sum_export_build:.3f}s  "
                f"total plan_solve={_sum_solve:.3f}s  "
                f"avg plan_model_export/iter={_sum_export_build / n_outer:.3f}s  "
                f"avg plan_solve/iter={_sum_solve / n_outer:.3f}s"
            )

        emit(
            "[summary] "
            f"{stats} learn_steps {demo_step} exported_UP_actions_end "
            f"{len(list(exporter.exported('sound').actions))} "
            f"(started {_n_init})"
        )

        # Independent end-of-run plan validation. Replays the winning plan on a
        # FRESH GT SequentialSimulator from the original PDDL initial state,
        # rebinding tier actions to GT by base name -- a from-scratch check of
        # the goal-reached verdict, separate from the incremental rollout that
        # produced it. Runs AFTER the [online loop] wall was captured above, so
        # it is NOT counted in the reported wall time.
        if winning_plan is not None:
            if not post_run_checks:
                emit('[plan_validation] {"valid": null, "reason": '
                     '"skipped: post_run_checks disabled"}')
            elif args.carry_state:
                # A carry-state winning plan is a suffix from a carried GT state,
                # not a full s0 plan, so an s0 replay would not reconstruct it.
                emit('[plan_validation] {"valid": null, "reason": '
                     '"skipped: carry_state plan is a suffix, not a full s0 plan"}')
            else:
                v_valid, v_reason, v_steps = replay_validate_plan(winning_plan, gt_problem, env)
                emit(
                    "[plan_validation] "
                    + json.dumps(
                        {"valid": v_valid, "steps": v_steps,
                         "plan_length": len(winning_plan.actions),
                         "plan_source": plan_source, "reason": v_reason},
                        sort_keys=True,
                    )
                )

        # The incumbent was already validated and persisted at the switch (see
        # above). If CERTIFY later succeeded, the certified <stem>.plan supersedes
        # it: drop the sidecar so no consumer sees both for one instance.
        if winning_plan is not None and feasible_plan is not None and log_file_path is not None:
            stale = log_file_path.with_suffix(".feasible.plan")
            try:
                stale.unlink(missing_ok=True)
                emit("[feasible_plan_file] superseded by the certified plan, removed")
            except OSError as exc:
                emit(f"[feasible_plan_file] could not remove stale sidecar: {exc}")

        # === Post-loop artifacts — OUTSIDE the [online loop] wall budget ===
        # Final version-space size, reported BOTH ways: the exact distinct-model
        # count (ascal >= 0.2.0) and the pre-0.2.0 n_pre*n_eff upper bound, so
        # this run stays comparable with older .vshist series (ascal CHANGELOG
        # 0.2.0). Wrapped so a report failure never discards a finished run.
        try:
            vs_new = learner.version_space_size
            exact_total = sum(int(r.get("total", 0)) for r in vs_new.values())
            if hasattr(learner, "version_space_upper_bound"):
                proxy_total = sum(
                    int(r.get("total", 0))
                    for r in learner.version_space_upper_bound.values()
                )
            else:
                # ascal < 0.2.0: total already IS the n_pre*n_eff proxy
                proxy_total = sum(
                    int(r.get("n_pre", 0)) * int(r.get("n_eff", 0))
                    for r in vs_new.values()
                )
            n_pre_total = sum(int(r.get("n_pre", 0)) for r in vs_new.values())
            converged = sum(1 for r in vs_new.values() if r.get("converged"))
            all_exact = all(
                bool(r.get("total_exact", r.get("n_pre_exact", True)))
                for r in vs_new.values()
            )
            try:
                import importlib.metadata as _im
                ascal_ver = _im.version("ascal")
            except Exception:
                ascal_ver = None
            emit(
                "[version_space_final] "
                + json.dumps(
                    {
                        "exact_total": exact_total,
                        "upper_bound_total": proxy_total,
                        "n_pre": n_pre_total,
                        "converged_actions": converged,
                        "domain_action_count": len(vs_new),
                        "all_exact": all_exact,
                        "ascal_version": ascal_ver,
                    },
                    sort_keys=True,
                )
            )
        except Exception as exc:  # never lose a finished run over a report line
            emit("[version_space_final] " + json.dumps({"error": str(exc)}))

        # Persist the goal-reaching plan (GT base-name actions, IPC one-per-line
        # format) to a <stem>.plan sidecar so it can be re-validated later against
        # the GT domain/problem, independently of this run. Skipped for
        # carry_state (winning plan is a suffix, not a full s0 plan) and console
        # mode (no sidecar target).
        if (
            winning_plan is not None
            and not args.carry_state
            and log_file_path is not None
        ):
            try:
                plan_path = log_file_path.with_suffix(".plan")
                n_steps = write_plan_sidecar(winning_plan, plan_path)
                emit(f"[plan_file] {plan_path.name} ({n_steps} steps)")
            except Exception as exc:
                emit(f"[plan_file] error: {exc}")

        # Incumbent sidecar. Suffix is deliberately ".feasible.plan", NOT ".plan":
        # the collector treats a <stem>.plan next to a goal-reaching log as an
        # optimality certificate and uses its cost as the C* reference, so writing
        # an uncertified plan there would silently corrupt every suboptimality
        # ratio in the sweep.

        return {
            "stop_reason": stop_reason,
            "goal_reached": goal_reached,
            "winning_plan": winning_plan,
            "plan_source": plan_source if winning_plan is not None else None,
            "feasible_plan": feasible_plan,
            "feasible_plan_source": feasible_plan_source,
            "interactions": interactions_in_loop,
            "iterations": n_outer,
            "learner": library_learner,
            "log_lines": log_lines,
        }

    except BaseException as exc:  # library: record the failure in the log
        emit("")
        emit(f"[error] {type(exc).__name__}: {exc}")
        raise
    finally:
        end_line = f"# end_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"
        if parallel_executor is not None:
            # Futures are waited on per iteration (ALL_COMPLETED); shutdown
            # is just cleanup. wait=True so worker processes exit cleanly
            # before we tear down their PDDL tempdirs / cwd.
            parallel_executor.shutdown(wait=True, cancel_futures=True)
        if vs_fp is not None:
            vs_fp.close()
        if log_fp is not None:
            log_fp.write(end_line + "\n")
            log_fp.close()
        if console_out:
            print(end_line)
        try:
            os.chdir(_orig_cwd)
        except OSError:
            pass
        shutil.rmtree(_fd_workdir, ignore_errors=True)
