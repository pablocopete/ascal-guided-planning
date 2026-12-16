"""Blind UCS without an applicability oracle ("attempt-all" protocol).

The baseline in :mod:`ucs_baseline_core` asks the ground-truth simulator which
actions are applicable (``sim.get_applicable_actions``). That is information no
model-free agent has, and it is exactly what the ASCAL arms spend interactions
learning: model-guided probing charges a GT interaction for every action that is
applicable in ``M_C`` but fails on GT (I4), and the DMVP cascade eats the same
failures as negative demonstrations. Counting only successful transitions for the
blind arm therefore compares two different units.

Here the agent knows only what ASCAL is given -- the action signatures and the
typed object universe -- so it must *try* every type-consistent ground action at
every state it expands, and learns applicability only from the outcome.

Failed attempts produce no successor, so the search tree, the returned plan, the
optimal cost and the expansion count are identical to the oracle baseline; only
the interaction accounting changes. Because uniform-cost search expands each
state at most once, that accounting has a closed form::

    gt_action_attempts = expansions * |A_ground|

which ``attempt_mode="count"`` uses to keep the batch as fast as the oracle
baseline. ``attempt_mode="execute"`` performs the attempts for real; it is the
ground truth for that identity (see :func:`compare_attempt_modes`) but costs one
``is_applicable`` call per ground action per expansion.

Cost, tie-breaking and plan-reconstruction helpers are imported from
:mod:`ucs_baseline_core` rather than reimplemented, so both arms remain
numerically comparable by construction.
"""
from __future__ import annotations

import heapq
import itertools
import time
from typing import Any

import unified_planning as up
from unified_planning.shortcuts import SequentialSimulator

from ucs_baseline_core import (
    _ap_key,
    _g_after_transition,
    _initial_g,
    _metric_name,
    _pick_metric,
    _reconstruct_plan,
    sorted_applicable,
)

up.shortcuts.get_environment().credits_stream = None

ATTEMPT_MODES = ("count", "execute")


def ground_actions(problem: up.model.Problem) -> list[tuple[up.model.Action, tuple]]:
    """All type-consistent ground actions of ``problem``, in deterministic order.

    This is the action set a model-free agent can enumerate from the domain
    signature alone -- no precondition knowledge. Sorted by ``(name, params)`` so
    successor generation order matches :func:`ucs_baseline_core.sorted_applicable`
    and the two protocols explore the search space identically.
    """
    expression_manager = problem.environment.expression_manager
    grounded: list[tuple[up.model.Action, tuple]] = []
    for action in problem.actions:
        param_domains = [list(problem.objects(p.type)) for p in action.parameters]
        # An empty domain means the schema has no instantiation in this problem.
        if any(not domain for domain in param_domains):
            continue
        for combo in itertools.product(*param_domains):
            grounded.append(
                (action, tuple(expression_manager.ObjectExp(o) for o in combo))
            )
    grounded.sort(key=_ap_key)
    return grounded


def run_ucs_attempt_all(
    problem: up.model.Problem,
    *,
    max_expansions: int = 0,
    max_wall_sec: float | None = None,
    attempt_mode: str = "count",
    return_plan: bool = True,
) -> dict[str, Any]:
    """Uniform-cost search charging one GT interaction per *attempted* action.

    Args:
        problem: ground-truth UP problem; the simulator is the environment.
        max_expansions: expansion cap; ``<= 0`` means uncapped.
        max_wall_sec: wall-clock cap in seconds; ``None`` or ``<= 0`` disables it.
        attempt_mode: ``"count"`` bills ``expansions * |A_ground|`` while using the
            simulator's applicable set to generate successors; ``"execute"``
            actually probes every ground action. Both yield the same search.
        return_plan: include the reconstructed plan in the result.

    Returns:
        Result dict with the usual UCS fields plus ``n_ground_actions``,
        ``gt_action_attempts``, ``attempts_applicable`` and ``attempts_failed``.
    """
    if attempt_mode not in ATTEMPT_MODES:
        raise ValueError(
            f"attempt_mode must be one of {ATTEMPT_MODES}, got {attempt_mode!r}"
        )

    wall0 = time.perf_counter()
    metric = _pick_metric(problem)
    metric_name = _metric_name(metric)
    grounded = ground_actions(problem)
    n_ground = len(grounded)
    if n_ground == 0:
        raise RuntimeError(
            "no type-consistent ground actions; check the domain/problem pairing"
        )

    def wall_exceeded() -> bool:
        """True once this run's wall-clock budget is spent."""
        return (
            max_wall_sec is not None
            and max_wall_sec > 0
            and (time.perf_counter() - wall0) >= max_wall_sec
        )

    def finish(outcome: str, *, expansions: int, applications: int, **kw: Any) -> dict[str, Any]:
        """Assemble the result dict, stamping the fields shared by every outcome.

        Also converts expansions into GT *action attempts* (``expansions * n_ground``),
        the interaction unit every system in the paper is billed in.
        """
        attempts = expansions * n_ground
        base = {
            "outcome": outcome,
            "wall_time_sec": time.perf_counter() - wall0,
            "max_expansions": max_expansions,
            "max_wall_sec": max_wall_sec,
            "metric": metric_name,
            "applicability": "attempt-all",
            "attempt_mode": attempt_mode,
            "n_ground_actions": n_ground,
            "expansions": expansions,
            # The fair interaction unit: every action tried on GT, applicable or not.
            "gt_action_attempts": attempts,
            "attempts_applicable": applications,
            "attempts_failed": attempts - applications,
        }
        base.update(kw)
        if not return_plan and "plan" in base:
            del base["plan"]
        return base

    with SequentialSimulator(problem=problem) as sim:
        initial = sim.get_initial_state()
        g0 = _initial_g(sim, metric)

        if sim.is_goal(initial):
            return finish(
                "SOLVED",
                expansions=0,
                applications=0,
                optimal_cost=g0,
                iterations=0,
                nodes_generated=0,
                plan=[] if return_plan else None,
            )

        best_g: dict = {initial: g0}
        came_from: dict = {}
        tie = 0
        heap: list[tuple[float, int, object]] = [(g0, tie, initial)]
        tie += 1
        expansions = 0
        iterations = 0
        applications = 0  # successful attempts == successors generated
        nodes_generated = 1  # legacy counter: initial state + improving pushes

        def abort(outcome: str) -> dict[str, Any]:
            """Finish early with ``outcome``, preserving the counters gathered so far."""
            return finish(
                outcome,
                expansions=expansions,
                applications=applications,
                optimal_cost=None,
                iterations=iterations,
                nodes_generated=nodes_generated,
                plan=None,
            )

        while heap:
            if wall_exceeded():
                return abort("ABORT_WALL_TIMEOUT")
            g, _, s = heapq.heappop(heap)
            iterations += 1
            bg = best_g.get(s)
            if bg is None or g > bg:
                continue
            if sim.is_goal(s):
                plan = _reconstruct_plan(initial, s, came_from) if return_plan else None
                return finish(
                    "SOLVED",
                    expansions=expansions,
                    applications=applications,
                    optimal_cost=g,
                    iterations=iterations,
                    nodes_generated=nodes_generated,
                    plan=plan,
                )
            if max_expansions > 0 and expansions >= max_expansions:
                return abort("ABORT_MAX_EXPANSIONS")
            if wall_exceeded():
                return abort("ABORT_WALL_TIMEOUT")

            expansions += 1
            if attempt_mode == "execute":
                successors = [
                    (action, params)
                    for action, params in grounded
                    if sim.is_applicable(s, action, params)
                ]
            else:
                successors = sorted_applicable(sim, s)

            for action, params in successors:
                if wall_exceeded():
                    return abort("ABORT_WALL_TIMEOUT")
                ns = sim.apply(s, action, params)
                if ns is None:
                    raise RuntimeError(
                        f"simulator returned no successor for applicable "
                        f"{action.name}{tuple(str(p) for p in params)}"
                    )
                applications += 1
                g2 = _g_after_transition(sim, metric, g, s, action, params, ns)
                if g2 < best_g.get(ns, float("inf")):
                    best_g[ns] = g2
                    came_from[ns] = (s, action, params)
                    heapq.heappush(heap, (g2, tie, ns))
                    nodes_generated += 1
                    tie += 1

        return abort("UNSOLVED_EMPTY_FRONTIER")


def compare_attempt_modes(
    problem: up.model.Problem,
    *,
    max_expansions: int = 0,
    max_wall_sec: float | None = None,
) -> dict[str, Any]:
    """Run both attempt modes and check they agree.

    ``count`` bills ``expansions * |A_ground|`` instead of probing; this verifies
    that shortcut against real attempts on a problem small enough to afford it.
    Intended for small instances only -- ``execute`` is orders of magnitude slower.
    """
    counted = run_ucs_attempt_all(
        problem,
        max_expansions=max_expansions,
        max_wall_sec=max_wall_sec,
        attempt_mode="count",
    )
    executed = run_ucs_attempt_all(
        problem,
        max_expansions=max_expansions,
        max_wall_sec=max_wall_sec,
        attempt_mode="execute",
    )
    compared = (
        "outcome",
        "optimal_cost",
        "expansions",
        "iterations",
        "nodes_generated",
        "n_ground_actions",
        "gt_action_attempts",
        "attempts_applicable",
        "attempts_failed",
    )
    mismatches = {
        key: (counted.get(key), executed.get(key))
        for key in compared
        if counted.get(key) != executed.get(key)
    }
    return {
        "identical": not mismatches and counted.get("plan") == executed.get("plan"),
        "mismatches": mismatches,
        "plan_match": counted.get("plan") == executed.get("plan"),
        "count": {k: v for k, v in counted.items() if k != "plan"},
        "execute": {k: v for k, v in executed.items() if k != "plan"},
    }
