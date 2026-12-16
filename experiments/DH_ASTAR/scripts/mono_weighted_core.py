"""Model-guided interaction with weighted A* frontier ordering.

Server-ready driver: structured ``.log`` files with JSON tags, optional
``.trace.jsonl`` per-expansion series, and CLI for batch runs.

WA* priority: ``f_w(s) = g(s) + weight * h_M_C(s)``.
Incumbent pruning uses admissible ``g(s) + h_M_C(s)`` (not ``f_w``).

Experiment flags: ``use_g_cost=False`` drops ``g`` from the priority (greedy
best-first); ``suffix_planning=False`` ablates the M_S suffix incumbents
(Algorithm 3 lines 8-10); ``prune_by_incumbent=False`` disables pruning
(required for inadmissible heuristics such as ``hadd``/``hff``);
``deferred_heuristic=True`` evaluates h_M_C at extraction instead of
generation (one eval per expansion instead of per generated state). It is an
opt-in ablation: it relaxes the goal-pop bound and disables the live ``f_w``
ordering, so every reported result uses the eager (default) mode.
"""

from __future__ import annotations

import concurrent.futures
import gc
import heapq
import math
import sys
import time
from itertools import product as iproduct
from typing import Any, Callable

from unified_planning import shortcuts
shortcuts.get_environment().credits_stream = None

from unified_planning.shortcuts import OneshotPlanner, SequentialSimulator
from unified_planning.engines import PlanGenerationResultStatus
from unified_planning.engines.compilers import GrounderHelper

from up_pyperplan.engine import EngineImpl
from pyperplan.planner import _ground, HEURISTICS
from pyperplan.search import searchspace

# Optimized drop-in for HEURISTICS -- same algorithm, same h-values, faster
from ascal import Learner as ASCALLearner
from ascal.models import Action as VAction, Demonstration
from ascal.transitions import (
    build_literal_descriptors,
    lift_demonstrations,
    signature_to_state,
    state_to_signature,
)

# Defaults shared with the CLI driver (loop_mono_weighted.py).
DEFAULT_HEURISTIC = "lmcut"
DEFAULT_WEIGHT = 2.0
DEFAULT_MAX_ITERATIONS = 0  # <= 0 means no expansion cap: runs are time-bound

class LearnerModule:
    """ASCAL learning module for the guided-planning framework.

    Paper: Algorithm 1 — the ASCAL component. Provides ``Initialize ASCAL(F,A)``
    (``__init__``), ``ASCAL.Models()`` (:meth:`sound_model` / :meth:`complete_model`)
    and ``ASCAL.Update(D)`` (:meth:`ingest_probes`).

    Maintains sound (M_S) and complete (M_C) action-model approximations.
    Converts Unified Planning simulator states to ASCAL demonstrations,
    applies batch updates, and exports UP problems for the planner.

    Attributes:
        gt_problem: Ground-truth PDDL problem (fluent/action vocabulary).
        literal_descriptors: Ground atom descriptors for UP ↔ ASCAL conversion.
    """

    def __init__(self, gt_problem):
        """Initialize ASCAL from the ground-truth problem signature.

        Literal descriptors are built from the **full** ground fluent space
        (all objects × fluent signatures) rather than only the fluents that
        happen to be true in the initial state, so atoms that are false at t=0
        but become relevant during execution are covered.

        Args:
            gt_problem: Parsed UP problem used as the domain template.
        """
        self.gt_problem = gt_problem
        all_ground_literals = self._enumerate_ground_literals(gt_problem)
        self.literal_descriptors = build_literal_descriptors(all_ground_literals)
        self._learner = ASCALLearner(
            gt_problem.fluents,
            gt_problem.actions,
            gt_problem.get_static_fluents(),
        )
        # Diagnostic (audit F11): count probes whose (state, base action, params)
        # pair was already ingested in a previous batch. GT is deterministic, so
        # repeats carry no new information; a high repeat fraction would justify
        # a global probe memo instead of learner-side optimization.
        self._seen_probe_keys: set = set()
        self._probe_repeats = 0
        # Diagnostic: per-stage ingest wall time (UP→ASCAL demo conversion vs
        # ASCAL lifting vs border update) to attribute the ingest bottleneck.
        self._ingest_convert_sec = 0.0
        self._ingest_lift_sec = 0.0
        self._ingest_update_sec = 0.0

    @staticmethod
    def _enumerate_ground_literals(gt_problem):
        """Enumerate every ground fluent expression over the problem's object set.

        Args:
            gt_problem: Parsed UP problem.

        Returns:
            List of ground FNode fluent expressions covering the full state space.
        """
        result = []
        for fluent in gt_problem.fluents:
            sig = fluent.signature
            if not sig:
                result.append(fluent())
            else:
                type_lists = [list(gt_problem.objects(param.type)) for param in sig]
                for objs in iproduct(*type_lists):
                    result.append(fluent(*objs))
        return result

    def up_to_vstate(self, up_state):
        """Convert a UP simulator state to an ASCAL ``State``.

        Args:
            up_state: Unified Planning ``State`` from the GT simulator.

        Returns:
            ASCAL state vector used inside ``Demonstration`` objects.
        """
        sig = state_to_signature(up_state, self.literal_descriptors)
        return signature_to_state(sig)

    def make_demo(self, pre_state, action_name, params, post_state=None):
        """Build one grounded demonstration from UP states.

        Args:
            pre_state: UP state before the action.
            action_name: Ground PDDL action name (no ``_version`` suffix).
            params: Ground action parameters.
            post_state: UP state after a successful step; ``None`` for a
                negative demonstration.

        Returns:
            ASCAL ``Demonstration`` (positive or negative).
        """
        pre_v = self.up_to_vstate(pre_state)
        post_v = self.up_to_vstate(post_state) if post_state is not None else None
        act = VAction(action_name, tuple(str(p) for p in params))
        return Demonstration(pre_v, act, post_v)

    def ingest_probes(self, probes):
        """Convert raw simulator probes into demonstrations and update ASCAL.

        Paper: Algorithm 1 — ``ASCAL.Update(D)``.

        Args:
            probes: Iterable of ``(pre_state, action_name, params, post_state, gt_action)``
                tuples from ``Simulator.run_probes`` (``post_state`` is ``None`` on failure).
        """
        for pre, name, params, _post, _ in probes:
            key = (pre, name, params)
            if key in self._seen_probe_keys:
                self._probe_repeats += 1
            else:
                self._seen_probe_keys.add(key)
        t0 = time.perf_counter()
        demos = {
            self.make_demo(pre, name, params, post)
            for pre, name, params, post, _ in probes
        }
        t1 = time.perf_counter()
        lifted = lift_demonstrations(list(demos), list(self.gt_problem.actions))
        t2 = time.perf_counter()
        self._learner.update_batch(lifted)
        t3 = time.perf_counter()
        self._ingest_convert_sec += t1 - t0
        self._ingest_lift_sec += t2 - t1
        self._ingest_update_sec += t3 - t2

    def complete_model(self):
        """Export the current complete model M_C as a UP problem.

        Paper: Algorithm 1 — the M_C half of ``(M_S,M_C) <- ASCAL.Models()``.

        Returns:
            UP problem whose actions are the learned complete border.
        """
        return self._learner.upper_border_single()

    def sound_model(self):
        """Export the current sound model M_S as a UP problem.

        Paper: Algorithm 1 — the M_S half of ``(M_S,M_C) <- ASCAL.Models()``.

        Used by ``PlanningModule.submit_suffix_async`` to attempt safe
        exploitation at each expanded state (Algorithm 3, lines 8-10).

        Returns:
            UP problem whose actions are the learned sound border (under-approximation
            of the true model; every transition is guaranteed valid).
        """
        return self._learner.sound_model()

    def border_signature(self) -> tuple[dict[str, tuple[tuple[int, ...], tuple[int, ...]]], int]:
        """Cheap M_C-change signal read from the learner's upper borders.

        Avoids exporting M_C just to detect change: any U_pre/U_eff content
        change alters some per-action hypothesis-size multiset (audit F1 —
        hypotheses only vanish or grow by exactly one literal), and a drop in
        the total hypothesis count marks an upper-border removal, the paper's
        "significant refinement" criterion for frontier reordering.

        Returns:
            ``(fingerprint, total)``: per-action sorted size-multisets of the
            U_pre and U_eff hypothesis sets, and the total hypothesis count
            across both borders.
        """
        fingerprint: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        total = 0
        u_eff = self._learner.U_eff
        for name, pre_hyps in self._learner.U_pre.items():
            eff_hyps = u_eff.get(name, ())
            fingerprint[name] = (
                tuple(sorted(len(h) for h in pre_hyps)),
                tuple(sorted(len(h) for h in eff_hyps)),
            )
            total += len(pre_hyps) + len(eff_hyps)
        return fingerprint, total

# Pyperplan heuristics that are admissible and monotone non-decreasing under
# M_C refinement.  For these, the heap skip-invalidation optimisation in
# rebuild_heuristic is sound: if the top state's f is unchanged, no lower-
# ranked state can have gotten cheaper, so we can skip the generation bump.
# Inadmissible heuristics (hadd, hff, hsa) do not satisfy this guarantee;
# the optimisation must be disabled for them.
_MONOTONE_HEURISTICS = frozenset({"lmcut", "hmax", "blind"})

# Admissible Pyperplan heuristics: g + h is a valid lower bound, so incumbent
# pruning is sound and frontier exhaustion certifies the incumbent optimal
# ("incumbent_optimal").  Coincides with _MONOTONE_HEURISTICS today, but the
# properties are distinct (monotone = non-decreasing under M_C refinement).
_ADMISSIBLE_HEURISTICS = frozenset({"lmcut", "hmax", "blind"})


def _action_base_name(action) -> str:
    """Map a learned action name to its PDDL base name (strip ``_version`` suffix)."""
    return action.name.split("_version")[0]


class _SuffixJob:
    """Context captured when an async suffix-planning job is submitted.

    All fields are set at submission time and remain immutable while the
    background thread is running.  The main thread reads them when it
    collects the result via ``PlanningModule.collect_suffix_result()``.

    Attributes:
        state:        Frontier state for which suffix planning was requested.
        prefix:       GT-validated plan from s0 to ``state`` at submission time.
        g_at_submit:  Path cost g(state) at submission time.
        ms_gen:       ``_ms_generation`` counter at submission time (for caching).
        ms_size:      Number of M_S actions at submission time (telemetry).
        future:       ``concurrent.futures.Future`` holding the FD result.
        submit_time:  ``perf_counter`` timestamp at submission (FD wall time).
        suffix_mode:  ``"optimal"`` or ``"satisficing"`` FD configuration.
    """

    __slots__ = (
        "state",
        "prefix",
        "g_at_submit",
        "ms_gen",
        "ms_size",
        "future",
        "submit_time",
        "suffix_mode",
    )

    def __init__(
        self,
        state,
        prefix,
        g_at_submit,
        ms_gen,
        ms_size,
        future,
        *,
        submit_time: float,
        suffix_mode: str,
    ):
        """Record one in-flight M_S suffix job.

        Args:
            state: Frontier state the suffix was launched from.
            prefix: Validated GT prefix reaching ``state``, i.e. ``pi_s``.
            g_at_submit: ``g(state)`` at submission, used to score the joined plan.
            ms_gen: M_S generation counter; a result is stale if M_S has moved since.
            ms_size: Number of M_S actions at submission (recorded for diagnostics).
            future: ``concurrent.futures.Future`` running the planner call.
            submit_time: ``perf_counter`` at submission, for the timing breakdown.
            suffix_mode: Planner mode requested (``satisficing`` or ``optimal``).
        """
        self.state = state
        self.prefix = prefix
        self.g_at_submit = g_at_submit
        self.ms_gen = ms_gen
        self.ms_size = ms_size
        self.future = future
        self.submit_time = submit_time
        self.suffix_mode = suffix_mode


class PlanningModule:
    """Model-guided planner (Algorithm 3): best-first search on the GT state graph.

    Paper: Algorithm 3 (model-guided planner) — the Planner component, providing
    ``Step(M_S,M_C)`` (:meth:`step`) and ``Feedback(D)``
    (:meth:`feedback_from_probes`).

    Uses frontier ``g``-values from successful GT probes.  Frontier ordering
    follows weighted A*: ``f_w(s) = g(s) + weight * h_M_C(s)``.  Incumbent
    pruning uses the admissible lower bound ``g(s) + h_M_C(s)`` (not ``f_w``).

    Attributes:
        gt_problem: Ground-truth UP problem (goals, fluents, object names).
        heuristic: Pyperplan heuristic name (admissible: ``lmcut``/``hmax``/``blind``).
        weight: WA* inflation factor (``>= 1``; ``1.0`` is standard A*).
        use_g_cost: False orders the frontier by ``weight * h`` only (greedy).
        suffix_planning: False disables M_S suffix jobs (Alg. 3 lines 8-10).
        frontier: Set of UP states reachable under current ``g``.
        g: Best known GT path cost from the initial state.
        came_from: Predecessor map for plan reconstruction.
        h_eval: Callable Pyperplan heuristic on the grounded M_C task.
        _task_facts: Fact names in the grounded Pyperplan task (heuristic vocabulary).
        _ground_exp_facts: Ground fluent expressions whose Pyperplan name is in ``_task_facts``.
        _h_cache: Memoized ``h_M_C`` values keyed by filtered fact sets.
        _open_heap: Lazy priority queue of frontier states by ``f_w = g + weight * h``.
        _open_heap_lb: Lazy min-heap keyed by admissible ``g + h`` for ``current_f_min``.
        expansions: Number of states popped from the frontier.
        validated_goal_found: True if search terminated at a GT-validated goal state
            (Algorithm 3, lines 4-7: a popped frontier state satisfies G on the
            simulator). False if the run stopped early; the best plan may still
            be a certified M_S suffix incumbent.
    """

    @staticmethod
    def _inject_actions(base_problem, learned_problem):
        """Replace ``base_problem`` actions with those from ``learned_problem``.

        Injects the learned model's actions (M_C or M_S) so the resulting
        problem can be used with a simulator or planner.
        Called by ``_inject_model_problem``."""
        p = base_problem.clone()
        p.clear_actions()
        p.add_actions(learned_problem.actions)
        return p

    @staticmethod
    def _clone_with_up_initial(base_problem, up_state):
        """Clone a UP problem with initial values taken from ``up_state``.

        Moves the planning problem to the given state by toggling fluent values.
        Called by ``_inject_model_problem``."""
        p = base_problem.clone()
        for fl, _ in list(p.initial_values.items()):
            p.set_initial_value(fl, up_state.get_value(fl))
        return p

    @staticmethod
    def _inject_model_problem(gt_problem, model, up_state=None):
        """Build a planning problem using GT topology/goals with ``model`` actions.

        Works for both M_C (complete model, used in applicability and heuristic
        computation) and M_S (sound model, used in suffix planning).  Pass
        ``up_state`` to root the problem at a non-initial validated GT state.

        Args:
            gt_problem: Ground-truth UP problem (goals, fluent vocabulary, objects).
            model: Learned UP problem whose actions replace the GT actions.
            up_state: Optional GT state to use as the initial state of the result.
        """
        base = (
            PlanningModule._clone_with_up_initial(gt_problem, up_state)
            if up_state is not None
            else gt_problem
        )
        return PlanningModule._inject_actions(base, model)

    @staticmethod
    def _positive_precond_literals(fnode):
        """Yield positive fluent literals from a precondition FNode (for Pyperplan)."""
        stack = [fnode]
        while stack:
            x = stack.pop()
            if x.is_fluent_exp(): # imported from UP
                yield x
            elif x.is_and():
                stack.extend(x.args)

    # Applicability fast-path tags for cached M_C precondition metadata.
    _MC_PRECOND_NONE = 1
    _MC_PRECOND_LITERALS = 2
    _MC_PRECOND_COMPLEX = 3

    @staticmethod
    def _lifted_precond_templates(action) -> tuple[list, list, list, bool]:
        """Split lifted preconditions into literal templates and constraints.

        ASCAL-exported versions only ever carry fluent literals (either
        polarity) plus ``Not(Equals(?a, ?b))`` parameter-inequality
        constraints, so applicability can be decided from these templates
        without grounding the action.

        Returns:
            ``(pos, neg, neq_pairs, is_complex)`` — positive/negative fluent
            expression templates over the action's parameters, inequality
            parameter-name pairs, and a flag for any unclassifiable entry
            (routes the version to the simulator slow path).
        """
        pos: list = []
        neg: list = []
        neq: list[tuple[str, str]] = []
        is_complex = False
        flat: list = []
        for pre in action.preconditions:
            if pre.is_and():
                flat.extend(pre.args)
            else:
                flat.append(pre)
        for pre in flat:
            if pre.is_fluent_exp():
                pos.append(pre)
            elif pre.is_not():
                arg = pre.arg(0)
                if arg.is_fluent_exp():
                    neg.append(arg)
                elif arg.is_equals() and all(
                    x.is_parameter_exp() for x in arg.args
                ):
                    neq.append(
                        (arg.arg(0).parameter().name, arg.arg(1).parameter().name)
                    )
                else:
                    is_complex = True
            else:
                is_complex = True
        return pos, neg, neq, is_complex

    @staticmethod
    def _bind_literal(template, binding):
        """Ground a lifted fluent expression with a parameter-name binding."""
        args = [
            binding[a.parameter().name] if a.is_parameter_exp() else a
            for a in template.args
        ]
        return template.fluent()(*args)

    def _rebuild_mc_applicability_meta(self) -> None:
        """Precompute per-binding applicability metadata by lifted analysis.

        Replaces per-binding UP grounding: ``GrounderHelper.ground_action``
        substitutes and simplifies the full action (including the exported
        versions' near-total effect lists, which applicability never reads)
        and runs a linear ``get_fresh_name`` scan per grounding — quadratic
        in total groundings once ASCAL's U_pre splits multiply versions.
        Here only precondition literals are substituted; the parameter
        inequalities that UP's simplifier used to fold away are enforced by
        skipping bindings with equal objects on constrained pairs.
        """
        problem = self._mc_base_problem
        em = problem.environment.expression_manager
        type_objs: dict = {}

        def objs_for(ptype):
            """Objects of ``ptype`` as UP expressions, memoised per type for this grounding."""
            exps = type_objs.get(ptype)
            if exps is None:
                exps = [em.ObjectExp(o) for o in problem.objects(ptype)]
                type_objs[ptype] = exps
            return exps

        meta: list[tuple[Any, tuple, int, tuple, tuple]] = []
        for action in problem.actions:
            pos_t, neg_t, neq, is_complex = PlanningModule._lifted_precond_templates(
                action
            )
            if is_complex:
                kind = PlanningModule._MC_PRECOND_COMPLEX
            elif pos_t or neg_t:
                kind = PlanningModule._MC_PRECOND_LITERALS
            else:
                kind = PlanningModule._MC_PRECOND_NONE
            names = [p.name for p in action.parameters]
            neq_idx = [(names.index(a), names.index(b)) for a, b in neq]
            domains = [objs_for(p.type) for p in action.parameters]
            for combo in iproduct(*domains):
                if any(combo[i] is combo[j] for i, j in neq_idx):
                    continue
                binding = dict(zip(names, combo))
                pos = tuple(
                    PlanningModule._bind_literal(t, binding) for t in pos_t
                )
                neg = tuple(
                    PlanningModule._bind_literal(t, binding) for t in neg_t
                )
                meta.append((action, tuple(combo), kind, pos, neg))
        self._mc_applicability_meta = meta

    def _list_applicable_cached(
        self, state
    ) -> list[tuple[Any, tuple]]:
        """List applicable M_C instructions using cached precondition metadata."""
        if self._mc_applicability_meta is None or self._mc_sim is None:
            raise RuntimeError(
                "_list_applicable_cached: M_C ground cache not built — "
                "call _ensure_mc_ground_cache(complete_model) first"
            )

        result: list[tuple[Any, tuple]] = []
        sim = self._mc_sim
        for action, params, kind, pos_lits, neg_lits in self._mc_applicability_meta:
            rejected = False
            for lit in pos_lits:
                if not state.get_value(lit).bool_constant_value():
                    rejected = True
                    break
            if not rejected:
                for lit in neg_lits:
                    if state.get_value(lit).bool_constant_value():
                        rejected = True
                        break
            if rejected:
                self._step_counts["mc_applicable_prefilter_rejected"] += 1
                continue
            if kind != PlanningModule._MC_PRECOND_COMPLEX:
                result.append((action, params))
                self._step_counts["mc_applicable_fast_yield"] += 1
                continue
            self._step_counts["mc_applicable_slow_checks"] += 1
            if sim._is_applicable(state, action, params):
                result.append((action, params))
        return result

    @staticmethod
    def _mc_problem_for_pyperplan(gt_problem, complete_model, up_state=None):
        """M_C UP problem for Pyperplan with ``(not ...)`` preconditions removed."""
        mc = PlanningModule._inject_model_problem(gt_problem, complete_model, up_state=up_state)
        p = mc.clone()
        p.clear_actions()
        for a in mc.actions:
            na = a.clone()
            na.clear_preconditions()
            for pre in a.preconditions:
                for lit in PlanningModule._positive_precond_literals(pre):
                    na.add_precondition(lit)
            p.add_action(na)
        return p

    @staticmethod
    def _all_ground_fluent_exps(gt_problem):
        """List ground fluent expressions used to read/write UP states.

        Delegates to ``LearnerModule._enumerate_ground_literals`` so the
        heuristic fact vocabulary matches the ASCAL literal-descriptor space.
        """
        return LearnerModule._enumerate_ground_literals(gt_problem)

    @staticmethod
    def _fnode_to_pyperplan_fact(fnode) -> str:
        """Format one UP fluent expression as a Pyperplan fact string."""
        name = fnode.fluent().name
        args = [a.object().name for a in fnode.args]
        return "(" + " ".join([name] + args) + ")"


    @staticmethod
    def _pyperplan_task_from_mc(gt_problem, complete_model, heuristic):
        """Ground the current M_C into a Pyperplan ``Task``."""
        mc_problem = PlanningModule._mc_problem_for_pyperplan(gt_problem, complete_model)
        eng = EngineImpl(search="astar", heuristic=heuristic)
        eng.pyp_types = {}
        dom = eng._convert_domain(mc_problem)
        prob = eng._convert_problem(dom, mc_problem)
        return _ground(prob)

    @staticmethod
    def _build_h_mc_evaluator(gt_problem, complete_model, heuristic):
        """Build a Pyperplan heuristic and grounded task for the current M_C.

        Must be called again after every ASCAL update that changes M_C.

        Args:

        Returns:
            Tuple ``(h_eval, task)`` where ``task.facts`` is the heuristic vocabulary.
        """
        registry = HEURISTICS
        if heuristic not in registry:
            raise ValueError(
                f"Unknown heuristic {heuristic!r} for pyperplan registry. "
                f"Choose from {sorted(registry)}"
            )
        task = PlanningModule._pyperplan_task_from_mc(gt_problem, complete_model, heuristic)
        return registry[heuristic](task), task

    @staticmethod
    def _suffix_params(
        bound: int | None,
        *,
        optimal: bool,
        satisficing_bound: int = 15,
    ) -> dict:
        """Build UP Fast Downward params for M_S suffix planning.

        Optimal mode (A* + hmax): shortest suffix within ``bound`` when one exists.
        Satisficing mode uses the same planner with a capped cost bound so FD
        returns quickly when M_S cannot reach the goal (satellite early search).
        Config strings must not contain spaces — ``up_fast_downward`` splits on
        whitespace and breaks nested ``let(...)`` aliases.

        Note: ``up_fast_downward`` does not split config strings on commas, so
        ``astar(hmax(),bound=N)`` is safe (no spaces to confuse the UP wrapper).
        """
        cap = max(1, int(satisficing_bound))
        if optimal:
            if bound is None:
                return {"fast_downward_search_config": "astar(hmax())"}
            return {"fast_downward_search_config": f"astar(hmax(),bound={bound})"}
        effective = cap if bound is None else min(bound, cap)
        return {"fast_downward_search_config": f"astar(hmax(),bound={effective})"}

    @staticmethod
    def _run_suffix_fd(plan_problem, planner_name: str, planner_params: dict):
        """Execute one FD call and return its result (blocking).

        This is a plain static method with no ``self`` references so it can be
        safely submitted to ``concurrent.futures.ThreadPoolExecutor``.  The GIL
        is released while FD runs as a subprocess, allowing the main thread to
        continue the probe–learn–feedback cycle in parallel.

        Args:
            plan_problem: UP problem with M_S actions rooted at frontier state s.
            planner_name: UP engine name (e.g. ``"fast-downward"``).
            planner_params: Engine keyword params (from ``_suffix_params``).

        Returns:
            UP ``PlanGenerationResult`` — callers check ``.status`` and ``.plan``.
        """
        with OneshotPlanner(
            name=planner_name,
            problem_kind=plan_problem.kind,
            params=planner_params,
        ) as planner:
            return planner.solve(plan_problem)


    def __init__(
        self,
        gt_problem,
        *,
        heuristic="lmcut",
        weight=1.0,
        prune_by_incumbent=True,
        use_g_cost=True,
        suffix_planning=True,
        sound_planner_name="fast-downward",
        debug_progress=False,
        start_time=None,
        monotone_heuristic=None,
        suffix_fail_backoff: int = 3,
        suffix_satisficing_until_incumbent: bool = True,
        suffix_satisficing_bound: int = 15,
        deferred_heuristic: bool = False,
    ):
        """Create planner state; call ``init_from`` before the search loop.

        Args:
            gt_problem: Ground-truth UP problem.
            heuristic: Pyperplan heuristic name (must be in ``HEURISTICS``).
                Admissible monotone choices: ``lmcut``, ``hmax``, ``blind``.
                Inadmissible choices: ``hadd``, ``hff``, ``hsa``.
            weight: WA* inflation factor ``>= 1``.  Heap orders by
                ``g + weight * h_M_C``; pruning uses ``g + h_M_C``.
            prune_by_incumbent: If True, discard frontier states whose
                admissible lower bound exceeds the incumbent cost.
            use_g_cost: If False, order the frontier by ``weight * h_M_C``
                alone (greedy best-first search); ``g`` is still tracked for
                plan reconstruction and incumbent pruning.
            suffix_planning: If False, never submit M_S suffix jobs —
                ablation of Algorithm 3 lines 8-10 (no anytime incumbents
                from the sound model).
            sound_planner_name: UP engine for sound-model suffix planning.
            debug_progress: If True, log suffix-planning guard/FD details.
            suffix_fail_backoff: After this many consecutive unsolved suffix
                jobs at the same ``ms_gen`` with no incumbent, skip further
                suffix submissions until M_S changes (avoids FD storms).
            suffix_satisficing_until_incumbent: Use bounded A* + hmax for suffix
                planning until the first incumbent is published; then switch to
                optimal suffix search for improving incumbents.
            suffix_satisficing_bound: Cost cap for pre-incumbent suffix FD calls.
            start_time: Wall-clock reference for elapsed-time reporting.
                Defaults to ``time.time()`` at instantiation if not provided.
                (Do NOT use a mutable default here — it would be evaluated once
                at class-definition time, not at object-creation time.)
            monotone_heuristic: Controls the heap skip-invalidation optimisation
                in ``rebuild_heuristic``.

                - ``True``  — always apply the optimisation (skip generation
                  bump when top f_w is unchanged).  Use only when the heuristic
                  is admissible and monotone non-decreasing under M_C
                  refinement.  Violating this assumption can cause suboptimal
                  states to be expanded first.
                - ``False`` — always invalidate (bump ``_generation``) after
                  every ``rebuild_heuristic`` call.  Safe for any heuristic;
                  correct but slightly slower due to more lazy re-evaluations.
                - ``None`` (default) — auto-detect from ``heuristic``:
                  ``True`` for heuristics in ``_MONOTONE_HEURISTICS``,
                  ``False`` otherwise.
            deferred_heuristic: If True, defer h_M_C evaluation (FD-style
                deferred/lazy evaluation).  Successors are pushed with their
                *parent's* live ``f_w`` as a provisional key; a popped
                unevaluated entry is expanded directly on that key, and its
                own single h evaluation happens lazily at first use (children
                keys / pruning bound).  This cuts h evaluations from one per
                generated state to exactly one per expansion — the dominant
                cost on high-branching domains — at the price of a coarser
                expansion order.  Soundness, completeness, incumbent pruning
                (live admissible bound), and the exhaustion optimality
                certificate are preserved; the goal-pop bound weakens from
                ``w * C*`` to ``w * C* + c_max`` (unit costs: ``w * C* + 1``),
                and ``current_f_min`` telemetry (anytime gap certificates) is
                disabled.
        """
        if weight < 1.0:
            raise ValueError(f"WA* weight must be >= 1.0, got {weight}")
        self.gt_problem = gt_problem
        self.heuristic = heuristic
        self.weight = float(weight)
        self.use_g_cost = bool(use_g_cost)
        self.suffix_planning = bool(suffix_planning)
        self.prune_by_incumbent = bool(prune_by_incumbent)
        self.heuristic_name = heuristic
        self.sound_planner_name = sound_planner_name
        self.debug_progress = debug_progress
        self.suffix_fail_backoff = max(1, int(suffix_fail_backoff))
        self.suffix_satisficing_until_incumbent = bool(
            suffix_satisficing_until_incumbent
        )
        self.suffix_satisficing_bound = max(1, int(suffix_satisficing_bound))
        if monotone_heuristic is None:
            self.monotone_heuristic = heuristic in _MONOTONE_HEURISTICS
        else:
            self.monotone_heuristic = bool(monotone_heuristic)
        self.deferred_heuristic = bool(deferred_heuristic)
        self._h_evals = 0  # real (cache-miss) h_M_C evaluations, for stats
        self._last_rebuild_weight = self.weight
        self._last_rebuild_mc_fingerprint = None
        if debug_progress:
            print(
                f"  [init] heuristic={heuristic!r} weight={self.weight} "
                f"monotone_heuristic={self.monotone_heuristic}"
            )
        self.frontier = set()
        self.g = {}
        self.came_from = {}
        self.h_eval = None
        self._task_facts = frozenset()
        self._ground_exp_facts = []
        self._h_cache = {}
        self._open_heap = []
        self._open_heap_lb = []
        self._heap_seq = 0
        self._generation = 0          # bumped by _invalidate_heap when heap order may be stale
        self._ms_generation = 0       # incremented only when M_S fingerprint changes
        self._ms_fingerprint = None   # last seen sound-model snapshot
        self._mc_fingerprint = None   # last seen complete-model snapshot
        self._mc_base_problem = None  # GT topology + M_C actions (no state inject)
        self._mc_applicability_meta: list[
            tuple[Any, tuple, int, tuple, tuple]
        ] | None = None  # (action, params, precond_kind, pos_lits, neg_lits)
        self._mc_sim = None           # reused SequentialSimulator for warm applicability
        self._suffix_cache = {}       # (state, ms_generation) -> suffix list | None
        self._suffix_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="suffix_planner"
        )
        self._pending_suffix: _SuffixJob | None = None
        self.expansions = 0
        self.validated_goal_found = False
        self._best_incumbent = None         # best plan found so far (anytime)
        self._best_incumbent_cost = float("inf")
        self._best_incumbent_source = None  # "gt_search" | "ms_suffix"
        self._incumbents_published = 0
        self._cumulative_probes = 0
        self._heap_reorders = 0
        self._suffix_submissions = 0
        self._suffix_cache_hits = 0
        self._suffix_fd_wall_sec = 0.0
        self._suffix_skips: dict[str, int] = {}
        self._consecutive_suffix_failures = 0
        self._last_failed_suffix_ms_gen: int | None = None
        self._step_timing: dict[str, float] = {
            "pop_best_sec": 0.0,
            "pop_best_lazy_repush_sec": 0.0,
            "goal_test_sec": 0.0,
            "suffix_submit_sec": 0.0,
            "mc_inject_sec": 0.0,
            "mc_ground_sec": 0.0,
            "mc_applicable_sec": 0.0,
        }
        self._step_counts: dict[str, int] = {
            "pop_best_heap_pops": 0,
            "pop_best_lazy_repushes": 0,
            "pop_best_pruned": 0,
            "mc_instructions": 0,
            "mc_ground_events": 0,
            "mc_ground_full_events": 0,
            "mc_ground_incremental_events": 0,
            "mc_ground_actions_added": 0,
            "mc_ground_actions_changed": 0,
            "mc_ground_actions_kept": 0,
            "mc_grounded_actions": 0,
            "mc_applicable_prefilter_rejected": 0,
            "mc_applicable_fast_yield": 0,
            "mc_applicable_slow_checks": 0,
        }
        self.incumbent_history: list[dict[str, Any]] = []
        self.suffix_attempts: list[dict[str, Any]] = []
        self.lower_bound_history: list[dict[str, Any]] = []
        self._last_logged_f_min: float | None = None
        self._last_lb_probe = 0
        self.time_start_loop = start_time if start_time is not None else time.perf_counter()
        self._aux_timing: dict[str, float] = {
            "f_min_scan_sec": 0.0,
            # h_M_C cost, measured at its source.  Without these the eval time is
            # attributed to whichever caller happens to trigger it (e.g. Guard 1b
            # in submit_suffix_async bills full evaluations to suffix_submit_sec),
            # which makes the phase breakdown misleading.
            "h_eval_sec": 0.0,
            "h_task_build_sec": 0.0,
        }
        self._aux_counts: dict[str, int] = {
            "f_min_scan_calls": 0,
            "f_min_scan_states": 0,
            "f_min_heap_pops": 0,
            "f_min_fallback_scans": 0,
            "rebuild_h_skips": 0,
            # Size of the grounded Pyperplan task h_M_C runs on.  Distinct from
            # mc_grounded_actions, which counts applicable_mc's binding cache.
            "h_task_operators": 0,
            "h_task_facts": 0,
            "h_task_operators_max": 0,
            "h_task_builds": 0,
        }

    def _record_suffix_skip(self, reason: str) -> None:
        """Count a guarded suffix submission that was not enqueued."""
        self._suffix_skips[reason] = self._suffix_skips.get(reason, 0) + 1

    def suffix_timing_summary(self) -> dict[str, Any]:
        """Aggregate suffix-planning wall time and skip counts."""
        return {
            "fd_wall_sec": self._suffix_fd_wall_sec,
            "submissions": self._suffix_submissions,
            "cache_hits": self._suffix_cache_hits,
            "skips": dict(sorted(self._suffix_skips.items())),
            "skip_total": sum(self._suffix_skips.values()),
            "consecutive_failures_at_stop": self._consecutive_suffix_failures,
        }

    def step_timing_summary(self) -> dict[str, Any]:
        """Aggregate per-expansion ``step()`` sub-phase wall times and counters."""
        step_total = sum(self._step_timing.values())
        return {
            **dict(self._step_timing),
            "total_sec": step_total,
            **dict(self._step_counts),
        }

    def aux_timing_summary(self) -> dict[str, Any]:
        """Aggregate auxiliary wall times outside ``step()`` phase buckets."""
        calls = self._aux_counts["f_min_scan_calls"]
        states = self._aux_counts["f_min_scan_states"]
        heap_pops = self._aux_counts["f_min_heap_pops"]
        f_min_sec = self._aux_timing["f_min_scan_sec"]
        h_evals = self._h_evals
        return {
            **dict(self._aux_timing),
            **dict(self._aux_counts),
            "f_min_scan_states_per_call": (states / calls) if calls else 0.0,
            "f_min_heap_pops_per_call": (heap_pops / calls) if calls else 0.0,
            "f_min_scan_sec_per_call": (f_min_sec / calls) if calls else 0.0,
            "h_eval_sec_per_call": (
                self._aux_timing["h_eval_sec"] / h_evals if h_evals else 0.0
            ),
        }

    def _invalidate_heap(self) -> None:
        """Bump generation counter and record a heap reorder event."""
        self._generation += 1
        self._heap_reorders += 1

    def _refresh_ground_exp_facts(self):
        """Precompute ground expressions that map to Pyperplan task facts."""
        pairs = []
        for exp in PlanningModule._all_ground_fluent_exps(self.gt_problem):
            fact = PlanningModule._fnode_to_pyperplan_fact(exp)
            if fact in self._task_facts:
                pairs.append((exp, fact))
        self._ground_exp_facts = pairs

    def _facts_for_h(self, up_state) -> frozenset:
        """True facts in ``up_state`` restricted to the Pyperplan task vocabulary."""
        facts = set()
        for exp, fact in self._ground_exp_facts:
            if up_state.get_value(exp).bool_constant_value():
                facts.add(fact)
        return frozenset(facts)

    def _h_mc(self, up_state) -> float:
        """Evaluate h_M_C(up_state); cached and filtered to ``_task_facts``.

        Paper: Algorithm 3 ``Step`` — the ``h_{M_C}(s)`` term of ``f(s)``.
        """
        facts = self._facts_for_h(up_state)
        cached = self._h_cache.get(facts)
        if cached is not None:
            return cached
        node = searchspace.make_root_node(facts)
        t0 = time.perf_counter()
        value = float(self.h_eval(node))
        self._aux_timing["h_eval_sec"] += time.perf_counter() - t0
        self._h_cache[facts] = value
        self._h_evals += 1
        return value

    def lower_bound(self, state) -> float:
        """Admissible lower bound ``g(s) + h_M_C(s)`` for incumbent pruning."""
        return self.g[state] + self._h_mc(state)

    def f_score(self, state) -> float:
        """Frontier priority: ``g + weight * h_M_C``, or ``weight * h_M_C``

        Paper: Algorithm 3 ``Step`` — ``f(s) = g(s) + h_{M_C}(s)``.
        alone when ``use_g_cost`` is False (greedy best-first).  Ordering
        only — never a bound; incumbent pruning always uses ``lower_bound``."""
        weighted_h = self.weight * self._h_mc(state)
        if not self.use_g_cost:
            return weighted_h
        return self.g[state] + weighted_h

    def current_f_min(self) -> float | None:
        """Minimum ``g + h_M_C`` over the frontier (global lower bound on OPEN).

        Uses a lazy min-heap (``_open_heap_lb``) parallel to the WA* heap so
        logging does not scan the entire frontier on every call.
        """
        if not self.frontier or self.deferred_heuristic:
            # Deferred mode keeps no lower-bound heap (see _push_open_lb);
            # falling through would trigger a full-frontier h sweep.
            return None
        t0 = time.perf_counter()
        f_min = self._peek_f_min()
        self._aux_timing["f_min_scan_sec"] += time.perf_counter() - t0
        self._aux_counts["f_min_scan_calls"] += 1
        return f_min

    def _peek_f_min(self) -> float:
        """Return minimum ``g + h`` on OPEN via lazy heap peek (O(log n) amortized).

        Stored heap keys can become stale when ``h_cache`` is cleared after M_C
        refinement.  Each candidate is verified with a live ``lower_bound`` call
        (same lazy pattern as ``pop_best`` for ``f_w`` under monotone skip).
        """
        heap_pops = 0
        while self._open_heap_lb:
            heap_pops += 1
            f_lb, seq, state, g_snap = heapq.heappop(self._open_heap_lb)
            if state not in self.frontier:
                continue
            if g_snap != self.g.get(state):
                continue
            f_live = self.lower_bound(state)
            if not math.isclose(f_lb, f_live, rel_tol=0.0, abs_tol=1e-9):
                heapq.heappush(
                    self._open_heap_lb,
                    (f_live, self._heap_seq, state, self.g[state]),
                )
                self._heap_seq += 1
                continue
            heapq.heappush(
                self._open_heap_lb,
                (f_lb, seq, state, g_snap),
            )
            self._aux_counts["f_min_heap_pops"] += heap_pops
            return f_lb
        self._aux_counts["f_min_heap_pops"] += heap_pops
        self._aux_counts["f_min_fallback_scans"] += 1
        self._aux_counts["f_min_scan_states"] += len(self.frontier)
        return min(self.lower_bound(s) for s in self.frontier)

    def _push_open(self, state, *, deferred_key=None):
        """Push ``state`` onto the lazy heap.

        The heap tuple stores ``(key, seq, state, g_snapshot, generation,
        evaluated)`` so that ``pop_best`` can discard entries from previous
        heuristic generations without relying on fragile float equality.

        Args:
            deferred_key: When set (deferred-evaluation mode), push with this
                provisional key — the parent's ``f_w`` — instead of evaluating
                ``h_M_C(state)`` now; the entry is marked unevaluated and
                ``pop_best`` expands it directly on this provisional order.
                When ``None`` (default), the key is the state's own live
                ``f_w`` and the entry is final for the current generation.
        """
        if deferred_key is None:
            key, evaluated = self.f_score(state), True
        else:
            key, evaluated = deferred_key, False
        heapq.heappush(
            self._open_heap,
            (key, self._heap_seq, state, self.g[state], self._generation, evaluated),
        )
        self._heap_seq += 1 # Used for tie-breaking. FIFO among equal-f states: earlier pushes are popped first

    def _push_open_lb(self, state) -> None:
        """Push ``state`` onto the lazy lower-bound heap with current ``g + h``.

        No-op in deferred mode: keying this heap requires a live h evaluation
        per generated state — exactly the cost deferred evaluation removes —
        so the ``current_f_min`` telemetry is disabled instead.
        """
        if self.deferred_heuristic:
            return
        f_lb = self.lower_bound(state)
        heapq.heappush(
            self._open_heap_lb,
            (f_lb, self._heap_seq, state, self.g[state]),
        )
        self._heap_seq += 1

    def init_from(self, s0):
        """Reset search structures from the GT initial state.

        Paper: Algorithm 3 — the initial condition ``Q = {s_I}``, ``g(s_I) = 0``.

        Args:
            s0: UP initial state from the simulator.
        """
        self.frontier = {s0}
        self.g = {s0: 0.0}
        self.came_from = {}
        self._open_heap = []
        self._open_heap_lb = []
        self._heap_seq = 0
        self._generation = 0
        self.expansions = 0
        self.validated_goal_found = False
        self._best_incumbent = None
        self._best_incumbent_cost = float("inf")
        self._best_incumbent_source = None
        self._incumbents_published = 0
        self._ms_fingerprint = None
        # Heap is filled in rebuild_heuristic once h_eval exists.

    @staticmethod
    def _sound_model_fingerprint(ms_model) -> tuple:
        """Cheap snapshot of exported M_S for change detection after ASCAL updates."""
        return tuple(
            (a.name, len(a.preconditions), len(a.effects))
            for a in sorted(ms_model.actions, key=lambda action: action.name)
        )

    @staticmethod
    def _h_model_fingerprint(model) -> tuple:
        """M_C snapshot for h_MC invalidation: counts for preconditions, content for effects.

        Precondition counts suffice: ASCAL U_pre hypotheses only vanish or grow
        by one literal per refinement (RUP removes, UUP replaces with strict
        supersets), so any content change shifts the multiset of per-version
        sizes.  Effects do not have that property — an ambiguous atom can flip
        polarity under the positive tie-break with unchanged count — so effect
        literals are hashed by content (audit finding F1).
        """
        return tuple(
            (a.name, len(a.preconditions), tuple(str(e) for e in a.effects))
            for a in sorted(model.actions, key=lambda action: action.name)
        )

    def sync_ms_generation(self, ms_model) -> bool:
        """Bump ``_ms_generation`` only when the sound model actually changed.

        ASCAL updates can refine M_C without adding new certified M_S transitions.
        Previously we bumped (and cleared the suffix cache) on every
        ``ingest_probes`` call, forcing redundant FD re-queries at the same M_S
        snapshot (``ms_gen=6..16`` with ``M_S=4`` in the logs).

        Returns:
            True if M_S changed and the suffix cache was invalidated.
        """
        fingerprint = self._sound_model_fingerprint(ms_model)
        if fingerprint == self._ms_fingerprint:
            if self.debug_progress:
                print(
                    f"  [M_S] unchanged ms_gen={self._ms_generation} "
                    f"actions={len(fingerprint)}"
                )
            return False

        self._ms_fingerprint = fingerprint
        self._ms_generation += 1
        self._suffix_cache.clear()
        self._consecutive_suffix_failures = 0
        self._last_failed_suffix_ms_gen = None
        if self.debug_progress:
            print(
                f"  [M_S] changed -> ms_gen={self._ms_generation} "
                f"actions={len(fingerprint)}"
            )
        return True

    def rebuild_heuristic(self, complete_model):
        """Recompute ``h_eval`` after M_C changes (post ``ingest_probes``).

        Paper: Algorithm 1 — refreshes ``h_{M_C}`` after ``ASCAL.Update(D)`` moves M_C,
        so the next ``Step`` scores states under the current model.

        Exploits the **monotonicity** of h_MC: refining M_C can only raise
        heuristic values, never lower them.  With fixed ``weight >= 1``,
        ``f_w = g + weight * h`` is also non-decreasing, so heap ordering
        can only become more pessimistic over time.

        When ``self.monotone_heuristic`` is ``True`` (auto-set for ``lmcut``,
        ``hmax``, ``blind``), the method applies a skip-invalidation
        optimisation: it only bumps ``_generation`` when the top frontier
        state's ``f_w`` has actually changed under the new heuristic (checked
        with ``math.isclose`` for float safety).  If ``f_w`` is unchanged, no
        lower-ranked state can have overtaken it — all ``f_w`` scores are
        non-decreasing under monotone h_MC — so the heap ordering is still
        correct and the generation bump (and its lazy re-evaluation cascade)
        is skipped entirely.

        When ``self.weight`` changes mid-search, or ``self.monotone_heuristic``
        is ``False`` (inadmissible heuristics such as ``hadd`` or ``hff``),
        the generation is always bumped so ``pop_best`` re-evaluates every
        entry lazily on extraction.

        On the very first call (heap is empty after ``init_from``), all
        frontier states are pushed to establish the initial ordering.

        Args:
            complete_model: Current complete model from ``LearnerModule``.
        """
        fingerprint = self._h_model_fingerprint(complete_model)
        if (
            fingerprint == self._last_rebuild_mc_fingerprint
            and self.h_eval is not None
        ):
            self._aux_counts["rebuild_h_skips"] += 1
            return

        t_build = time.perf_counter()
        self.h_eval, task = PlanningModule._build_h_mc_evaluator(
            self.gt_problem, complete_model, self.heuristic,
        )
        self._aux_timing["h_task_build_sec"] += time.perf_counter() - t_build
        self._aux_counts["h_task_builds"] += 1
        self._aux_counts["h_task_operators"] = len(task.operators)
        self._aux_counts["h_task_facts"] = len(task.facts)
        self._aux_counts["h_task_operators_max"] = max(
            self._aux_counts["h_task_operators_max"], len(task.operators)
        )
        self._last_rebuild_mc_fingerprint = fingerprint
        self._task_facts = frozenset(task.facts)
        self._h_cache = {}
        self._refresh_ground_exp_facts()

        if self.weight != self._last_rebuild_weight:
            self._invalidate_heap()
            self._last_rebuild_weight = self.weight
            if self.debug_progress:
                print(
                    f"  [WA*] weight changed -> invalidating heap "
                    f"(weight={self.weight}, gen={self._generation})"
                )
            return

        if not self._open_heap:
            # First call: populate the heap so the search has an initial ordering.
            self._generation += 1
            for state in self.frontier:
                self._push_open(state)
                self._push_open_lb(state)
            return

        if not self.monotone_heuristic:
            self._invalidate_heap()
            if self.debug_progress:
                print(
                    f"  [h_MC] non-monotone heuristic — always invalidating "
                    f"(gen={self._generation})"
                )
            return

        # Monotone heuristic: peek at the current heap top without popping.
        # Walk past stale entries (already expanded, or g changed) to find
        # the first entry that still represents a live frontier state.
        # Note: _open_heap is a min-heap by stored f, but we walk it linearly
        # so the first live entry found may not be the true current minimum
        # (stale entries interleave with live ones in heap storage order).
        # Under monotonicity this is safe: if ANY live entry's f is unchanged,
        # all live entries' f are non-decreasing, so no reorder is needed.
        # The only risk is a false skip when the first-found entry is unchanged
        # but the true minimum increased — this is rare and causes at most
        # a single out-of-order expansion, not unsoundness.
        top_f_old = None
        for heap_entry in self._open_heap:
            f_old, _, s, g_snap, gen, evaluated = heap_entry
            if s not in self.frontier:
                continue
            if g_snap != self.g.get(s):
                continue
            if not evaluated:
                continue  # deferred key is the parent's f_w — not comparable
            # Found a live top entry.  Compute its f_w under the new heuristic.
            f_new = self.f_score(s)
            top_f_old = f_old
            top_f_new = f_new
            break

        if top_f_old is None:
            pass  # no live heap entry for a frontier state
        elif math.isclose(top_f_new, top_f_old, rel_tol=0.0, abs_tol=1e-9):
            # Top f_w unchanged — under monotone h_MC no lower-ranked state can
            # have gotten cheaper, so the heap ordering remains valid.
            # (math.isclose used instead of == to tolerate float rounding.)
            if self.debug_progress:
                print(
                    f"  [h_MC] monotone: top f_w unchanged "
                    f"({top_f_old:.1f}) — skipping heap invalidation"
                )
        else:
            # Top f_w increased (M_C refined → h_MC raised for this state).
            # Some previously lower-ranked state may now be cheaper than the
            # top.  Invalidate so pop_best lazily re-evaluates on extraction.
            # Under the monotonicity guarantee f_new < f_old cannot arise;
            # if it does (float noise), invalidating is conservative but safe.
            self._invalidate_heap()
            if self.debug_progress:
                print(
                    f"  [h_MC] top f_w changed {top_f_old:.1f} → {top_f_new:.1f}"
                    f" — invalidating heap (gen={self._generation})"
                )

    def pop_best(self):
        """Remove and return the frontier state with minimum ``f_score`` (``f_w``).

        Paper: Algorithm 3 ``Step`` — ``s <- argmin_{s in Q} f(s)``, followed by
        removing ``s`` from ``Q``.

        Uses a lazy heap: stale entries are handled on the fly.  An entry is
        stale when:

        - Its state was already expanded (removed from ``frontier``): discarded.
        - Its ``g_snapshot`` no longer matches ``g[state]`` (a cheaper path was
          found after this entry was pushed): discarded; ``relax_g`` already
          pushed a fresher entry.
        - Its ``generation`` is older than ``_generation`` (``rebuild_heuristic``
          was called since the entry was pushed) and it is an **evaluated**
          entry: **re-evaluated and re-pushed** under the current heuristic.
          This is the lazy h-recomputation step — only states near the top of
          the heap pay the re-evaluation cost, not the entire frontier.
          **Unevaluated (deferred) entries** are exempt: their key is the
          parent's ``f_w``, provisional by design, and they are expanded
          directly on it (see the in-loop comment for why re-keying them
          would defeat the deferral).

        Incumbent pruning: after staleness is resolved, prune when the
        **admissible lower bound** ``g + h_M_C`` exceeds the incumbent cost.
        Pruning must not use ``f_w = g + weight * h_M_C`` — that is only a
        priority key and is not a valid lower bound when ``weight > 1``.

        Correctness relies on two invariants:

        1. ``_best_incumbent_cost`` is a valid upper bound on the optimal GT plan
           cost: every incumbent comes either from M_S suffix planning (sound
           model guarantees all transitions are GT-valid) or from a directly
           expanded GT goal state.
        2. ``lower_bound(s) = g(s) + h_MC(s)`` is an admissible lower bound on
           the cost of any GT plan through ``s``.

        The pruning becomes more aggressive over time: as M_S finds better
        incumbents (UB decreases) and M_C tightens (h_MC increases), a growing
        fraction of the frontier satisfies the condition.

        Returns:
            UP state selected for expansion, or ``None`` when the heap is
            exhausted because every remaining frontier state was pruned by the
            incumbent bound or was stale (legitimate termination when the
            current incumbent is optimal).

        Raises:
            RuntimeError: if the heap is fully drained while ``frontier`` is
                still non-empty (indicates a missing push in
                ``rebuild_heuristic`` or ``relax_g``).
        """
        t_pop0 = time.perf_counter()
        heap_pops = 0
        lazy_repushes = 0
        lazy_repush_sec = 0.0
        pruned = 0
        while self._open_heap:
            heap_pops += 1
            f_w, _, state, g_snap, gen, evaluated = heapq.heappop(self._open_heap)
            if state not in self.frontier:
                continue
            if g_snap != self.g.get(state):
                continue  # superseded by a cheaper path; relax_g re-pushed
            if gen != self._generation and evaluated:
                # Lazy h-recomputation: evaluate under the current heuristic
                # before deciding whether to prune or expand.
                t_lazy = time.perf_counter()
                self._push_open(state)  # recompute f_w under new h_eval, re-push
                lazy_repush_sec += time.perf_counter() - t_lazy
                lazy_repushes += 1
                continue
            # Unevaluated (deferred) entries are expanded directly on their
            # provisional parent key — FD-style deferred evaluation.  Re-keying
            # them with a live f_w here would re-surface every sibling (they
            # all share the parent's key, which was the previous minimum) and
            # pay one h evaluation each, defeating the deferral (measured on
            # barman: re-push variant was slower than eager evaluation).  The
            # single h evaluation this state does need — to key its children
            # and for the pruning bound below — happens lazily via _h_mc's
            # cache at first use, so deferred mode costs exactly one
            # evaluation per expansion.
            # Incumbent pruning uses g + h (not f_w): no plan through this state
            # can beat the best known solution.
            if (
                self.prune_by_incumbent
                and self.lower_bound(state) > self._best_incumbent_cost
            ):
                self.frontier.discard(state)
                pruned += 1
                continue
            self.frontier.discard(state)
            self.expansions += 1
            self._step_timing["pop_best_sec"] += time.perf_counter() - t_pop0
            self._step_timing["pop_best_lazy_repush_sec"] += lazy_repush_sec
            self._step_counts["pop_best_heap_pops"] += heap_pops
            self._step_counts["pop_best_lazy_repushes"] += lazy_repushes
            self._step_counts["pop_best_pruned"] += pruned
            return state
        self._step_timing["pop_best_sec"] += time.perf_counter() - t_pop0
        self._step_timing["pop_best_lazy_repush_sec"] += lazy_repush_sec
        self._step_counts["pop_best_heap_pops"] += heap_pops
        self._step_counts["pop_best_lazy_repushes"] += lazy_repushes
        self._step_counts["pop_best_pruned"] += pruned
        if self.frontier:
            raise RuntimeError(
                "pop_best: heap drained while frontier is non-empty "
                "(missing push in rebuild_heuristic or relax_g)"
            )
        return None

    def _full_mc_ground(self, complete_model) -> None:
        """Rebuild the M_C applicability cache from the lifted model.

        The metadata comes from ``_rebuild_mc_applicability_meta`` (lifted
        precondition analysis); the simulator is kept only for the COMPLEX
        slow path, with a lazy grounder that grounds single bindings on
        demand.
        """
        self._mc_fingerprint = self._sound_model_fingerprint(complete_model)
        self._mc_base_problem = PlanningModule._inject_model_problem(
            self.gt_problem, complete_model
        )
        self._mc_sim = SequentialSimulator(problem=self._mc_base_problem)
        # prune_actions=False: UP's static pruning (_purge_items_list) raises
        # ValueError on actions with multiple static bool preconditions over
        # overlapping parameters (e.g. miconic origin+destin).
        self._mc_sim._grounder = GrounderHelper(
            self._mc_base_problem, prune_actions=False
        )
        self._mc_sim._grounded_actions = None
        self._step_counts["mc_ground_full_events"] += 1
        self._rebuild_mc_applicability_meta()

    def _ensure_mc_ground_cache(self, complete_model) -> None:
        """Rebuild the M_C applicability cache once per complete-model change.

        The rebuild is a lifted analysis (no per-binding UP grounding), cheap
        enough to run in full on every M_C change — the former incremental
        reground machinery is gone with the per-binding grounding cost that
        motivated it.
        """
        fingerprint = self._sound_model_fingerprint(complete_model)
        if (
            fingerprint == self._mc_fingerprint
            and self._mc_applicability_meta is not None
            and self._mc_sim is not None
        ):
            return

        t0 = time.perf_counter()
        self._full_mc_ground(complete_model)
        if self.debug_progress:
            print(
                f"  [M_C ground] lifted rebuild actions={len(list(complete_model.actions))} "
                f"bindings={len(self._mc_applicability_meta)}"
            )
        self._step_timing["mc_ground_sec"] += time.perf_counter() - t0
        self._step_counts["mc_ground_events"] += 1
        self._step_counts["mc_grounded_actions"] = len(self._mc_applicability_meta)

    def applicable_mc(self, state, complete_model):
        """Actions applicable in M_C at ``state`` (belief expansion set).

        Paper: Algorithm 3 ``Step`` — ``Applicable(M_C, s)``.

        Args:
            state: Current GT frontier state.
            complete_model: Current M_C UP problem from the learner.

        Returns:
            List of ``(learned_action, params)`` pairs to probe on GT.
        """
        self._ensure_mc_ground_cache(complete_model)

        t0 = time.perf_counter()
        instructions = self._list_applicable_cached(state)
        self._step_timing["mc_applicable_sec"] += time.perf_counter() - t0
        self._step_counts["mc_instructions"] += len(instructions)
        return instructions

    def relax_g(self, pre_state, post_state, action, params, cost=1.0):
        """FEEDBACK: relax path cost and enqueue ``post_state`` on success.

        Paper: Algorithm 3 ``Feedback`` — ``g(s') <- g(s)+1`` and ``Q <- Q U {s'}``.

        Args:
            pre_state: State before the GT step.
            post_state: State after a successful GT ``apply``.
            action: Ground-truth UP action that was applied.
            params: Parameters of that action.
            cost: Step cost (default 1).
        """
        new_g = self.g[pre_state] + cost
        if new_g < self.g.get(post_state, float("inf")):
            self.g[post_state] = new_g
            self.came_from[post_state] = (pre_state, action, params)
            self.frontier.add(post_state)
            if self.deferred_heuristic:
                # Provisional key: the parent's f_w.  The first call per
                # expansion evaluates h_M_C(pre_state) — the single deferred
                # evaluation this expansion pays — and every further probe of
                # the same expansion hits the _h_mc cache.
                self._push_open(post_state, deferred_key=self.f_score(pre_state))
            else:
                self._push_open(post_state)
            self._push_open_lb(post_state)

    def feedback_from_probes(self, probes, cost=1.0):
        """FEEDBACK: update frontier and path costs from successful probes.

        Paper: Algorithm 3 ``Feedback(D)`` — the loop over ``<s,a,s'> in D``.

        Args:
            probes: Iterable of ``(pre_state, action_name, params, post_state, gt_action)``
                tuples from ``Simulator.run_probes``.
            cost: Per-step cost for successful transitions (default 1).
        """
        for pre, _, params, post, gt_action in probes:
            if post is None:
                continue
            self.relax_g(pre, post, gt_action, params, cost=cost)

    def reconstruct_plan(self, goal_state):
        """Trace ``came_from`` from ``goal_state`` back to the initial state.

        Paper: Algorithm 3 ``Step`` — builds ``pi_s``, the argument of ``PublishPlan(pi_s)``.

        Args:
            goal_state: Goal UP state on the GT simulator.

        Returns:
            List of ``(action.name, params)`` steps from s0 to the goal.
        """
        steps = []
        s = goal_state
        while s in self.came_from:
            prev, action, params = self.came_from[s]
            steps.append((action.name, params))
            s = prev
        steps.reverse()
        return steps

    def _publish_incumbent(self, plan_steps, *, source: str) -> None:
        """Publish ``plan_steps`` if it strictly improves the current best cost.

        Paper: Algorithm 3 ``Step`` — ``PublishPlan(pi_s)`` and ``PublishPlan(pi_s . pi)``.

        Implements the anytime PUBLISHPLAN semantics: incumbents improve
        monotonically.  Prints a line for each improvement.

        Args:
            plan_steps: List of ``(action_name, params)`` tuples.
            source: Origin of the plan — ``"gt_search"`` or ``"ms_suffix"``.
        """
        cost = len(plan_steps)
        if cost < self._best_incumbent_cost:
            self._best_incumbent = plan_steps
            self._best_incumbent_cost = cost
            self._best_incumbent_source = source
            self._incumbents_published += 1
            self._suffix_cache.clear()
            f_min = self.current_f_min()
            self.incumbent_history.append(
                {
                    "probe": self._cumulative_probes,
                    "elapsed": time.perf_counter() - self.time_start_loop,
                    "cost": cost,
                    "expansion": self.expansions,
                    "source": source,
                    "ms_size": None,
                    "g_at_launch": None,
                    "f_min": f_min,
                }
            )
            if self.debug_progress:
                print(
                    f"  [Incumbent #{self._incumbents_published}] cost={cost} "
                    f"(expansions={self.expansions}) "
                    f"time={time.perf_counter() - self.time_start_loop:.1f}s "
                    f"source={source}"
                )

    def submit_suffix_async(self, ms_model, state) -> None:
        """Algorithm 3 lines 8-10: start PLAN(M_S, s, G) in a background thread.

        Paper: Algorithm 3 ``Step`` — ``pi <- Plan(F,A,M_S,s,G)``, run asynchronously.

        Returns immediately.  The driver loop harvests the result on the next
        iteration via ``collect_suffix_result()``.  At most one FD subprocess
        runs at a time; new submissions are skipped while a job is in flight.

        Uses an **optimal** planner (A* + hmax) instead of the previous
        satisficing LAMA:
        - Finds the *shortest* valid suffix under M_S, yielding better incumbents.
        - Returns UNSOLVABLE_PROVEN (not INCOMPLETELY) when no plan within the
          bound exists, eliminating wasted search time.

        Guards (checked in the main thread before submitting):

        1. **No M_S actions**: skip — nothing to plan with.
        1b. **h_MC(state) = inf**: skip — state is a dead-end in the M_C
            positive-precond relaxation; since M_S ⊆ M_C, the goal is also
            unreachable under M_S.  The h value is memoized (and already
            computed by ``pop_best()`` when incumbent pruning is enabled).
        2. **g + 1 >= UB**: even a 1-step suffix cannot improve — skip.
        3. **Suffix cache hit**: reuse a previously found suffix or skip if
           the (state, M_S version) pair was already proven unsolvable.
        4. **Job in flight**: skip — at most one FD process at a time.

        Args:
            ms_model: Current sound model M_S UP problem.
            state: Frontier state to plan from (GT-validated, in ``self.g``).

        """
        # Guard 1: M_S has no certified actions yet.
        if not list(ms_model.actions):
            self._record_suffix_skip("no_ms_actions")
            if self.debug_progress:
                print("  [suffix-async] skip: M_S has no actions")
            return

        # Guard 1b: h_MC(state) = ∞ — state is a dead-end in the complete-model
        # relaxation.  Since M_S ⊆ M_C, any action sequence valid in M_S is
        # also valid in M_C; if the M_C (positive-precond) relaxation cannot
        # reach the goal, neither can M_S.  FD's astar(hmax()) would immediately
        # dead-end and return UNSOLVABLE_INCOMPLETELY, wasting a subprocess.
        # _h_mc is memoized; pop_best() has already computed it for this state
        # when incumbent pruning is on (otherwise it is evaluated once here).
        if math.isinf(self._h_mc(state)):
            self._record_suffix_skip("h_mc_inf")
            if self.debug_progress:
                print(
                    "  [suffix-async] skip: h_MC(state)=inf "
                    "(M_C dead-end → M_S cannot reach goal either)"
                )
            return

        # Guard 1c: backoff after repeated unsolved suffix jobs at same M_S snapshot.
        if (
            math.isinf(self._best_incumbent_cost)
            and self._last_failed_suffix_ms_gen == self._ms_generation
            and self._consecutive_suffix_failures >= self.suffix_fail_backoff
        ):
            self._record_suffix_skip("fail_backoff")
            if self.debug_progress:
                print(
                    f"  [suffix-async] skip: fail backoff "
                    f"(failures={self._consecutive_suffix_failures}, "
                    f"ms_gen={self._ms_generation})"
                )
            return

        # Guard 2: even a 1-step suffix cannot improve the incumbent.
        if (
            not math.isinf(self._best_incumbent_cost)
            and self.g[state] + 1 >= self._best_incumbent_cost
        ):
            self._record_suffix_skip("g_plus_one_ge_ub")
            if self.debug_progress:
                print(
                    f"  [suffix-async] skip: g+1 >= UB "
                    f"(g={self.g[state]:.0f}, UB={self._best_incumbent_cost:.0f})"
                )
            return

        # Guard 3: suffix cache hit.
        cache_key = (state, self._ms_generation)
        if cache_key in self._suffix_cache:
            cached = self._suffix_cache[cache_key]
            self._suffix_cache_hits += 1
            self._record_suffix_skip("cache_hit")
            if cached is not None and self.g[state] + len(cached) < self._best_incumbent_cost:
                if self.debug_progress:
                    print(f"  [suffix-async] cache hit -> plan len={len(cached)}")
                self._publish_incumbent(self.reconstruct_plan(state) + cached, source="ms_suffix")
            elif self.debug_progress:
                print("  [suffix-async] cache hit -> no improvement")
            return

        # Guard 4: a job is already running — do not queue another.
        if self._pending_suffix is not None and not self._pending_suffix.future.done():
            self._record_suffix_skip("job_in_flight")
            if self.debug_progress:
                print("  [suffix-async] skip: job already in flight")
            return

        # Build the problem and the A* cost bound, then submit to background thread.
        bound = (
            None
            if math.isinf(self._best_incumbent_cost)
            else int(self._best_incumbent_cost - self.g[state])
        )
        use_optimal = (
            not self.suffix_satisficing_until_incumbent
            or not math.isinf(self._best_incumbent_cost)
        )
        suffix_mode = "optimal" if use_optimal else "satisficing"
        plan_problem = PlanningModule._inject_model_problem(
            self.gt_problem, ms_model, up_state=state
        )
        params = PlanningModule._suffix_params(
            bound,
            optimal=use_optimal,
            satisficing_bound=self.suffix_satisficing_bound,
        )
        submit_time = time.perf_counter()
        future = self._suffix_executor.submit(
            PlanningModule._run_suffix_fd,
            plan_problem,
            self.sound_planner_name,
            params,
        )
        ms_size = len(list(ms_model.actions))
        self._suffix_submissions += 1
        self._pending_suffix = _SuffixJob(
            state=state,
            prefix=self.reconstruct_plan(state),
            g_at_submit=self.g[state],
            ms_gen=self._ms_generation,
            ms_size=ms_size,
            future=future,
            submit_time=submit_time,
            suffix_mode=suffix_mode,
        )
        if self.debug_progress:
            print(
                f"  [suffix-async] submitted mode={suffix_mode} g={self.g[state]:.0f} "
                f"bound={bound} ms_gen={self._ms_generation}"
            )

    def collect_suffix_result(self) -> None:
        """Harvest a completed async suffix job and publish the plan if improving.

        Paper: Algorithm 3 ``Step`` — completes ``pi <- Plan(F,A,M_S,s,G)`` and performs
        the resulting ``PublishPlan(pi_s . pi)``.

        Call once per driver-loop iteration, **before** ``step()``.  Safe to
        call when no job is pending (returns immediately).

        Thread safety: the background thread only touches the ``Future`` object;
        all writes to shared state happen here in the main thread under the GIL.

        Uses ``job.g_at_submit`` and ``job.prefix`` captured at submission time.
        If a shorter path to the same state was found in the meantime, the
        published plan is still valid (all transitions are GT-validated or M_S
        certified) — just not the most optimal possible.
        """
        if self._pending_suffix is None or not self._pending_suffix.future.done():
            return

        job = self._pending_suffix
        self._pending_suffix = None
        result = job.future.result()
        fd_sec = time.perf_counter() - job.submit_time
        self._suffix_fd_wall_sec += fd_sec

        solved = result.status in (
            PlanGenerationResultStatus.SOLVED_SATISFICING,
            PlanGenerationResultStatus.SOLVED_OPTIMALLY,
        )
        cache_key = (job.state, job.ms_gen)

        if solved:
            self._consecutive_suffix_failures = 0
            self._last_failed_suffix_ms_gen = None
            suffix = [
                (_action_base_name(ai.action), tuple(ai.actual_parameters))
                for ai in result.plan.actions
            ]
            total_cost = job.g_at_submit + len(suffix)
            self.suffix_attempts.append(
                {
                    "probe": self._cumulative_probes,
                    "elapsed": time.perf_counter() - self.time_start_loop,
                    "expansion": self.expansions,
                    "ms_size": job.ms_size,
                    "g_at_launch": job.g_at_submit,
                    "result": "found",
                    "cost": total_cost,
                    "fd_sec": fd_sec,
                    "suffix_mode": job.suffix_mode,
                    "fd_status": result.status.name,
                }
            )
            if total_cost < self._best_incumbent_cost:
                self._suffix_cache[cache_key] = suffix
                self._publish_incumbent(job.prefix + suffix, source="ms_suffix")
                if self.incumbent_history:
                    self.incumbent_history[-1]["ms_size"] = job.ms_size
                    self.incumbent_history[-1]["g_at_launch"] = job.g_at_submit
                if self.debug_progress:
                    print(
                        f"  [suffix-async] collected: OPTIMAL suffix_len={len(suffix)} "
                        f"total={total_cost:.0f}"
                    )
            else:
                if self.debug_progress:
                    print(
                        f"  [suffix-async] collected: SOLVED but not improving "
                        f"(total={total_cost:.0f} >= UB={self._best_incumbent_cost:.0f})"
                    )
        else:
            if job.ms_gen == self._last_failed_suffix_ms_gen:
                self._consecutive_suffix_failures += 1
            else:
                self._last_failed_suffix_ms_gen = job.ms_gen
                self._consecutive_suffix_failures = 1
            self.suffix_attempts.append(
                {
                    "probe": self._cumulative_probes,
                    "elapsed": time.perf_counter() - self.time_start_loop,
                    "expansion": self.expansions,
                    "ms_size": job.ms_size,
                    "g_at_launch": job.g_at_submit,
                    "result": "unsolvable",
                    "fd_sec": fd_sec,
                    "suffix_mode": job.suffix_mode,
                    "fd_status": result.status.name,
                }
            )
            # Only cache UNSOLVABLE_PROVEN — a definitive result from FD.
            # UNSOLVABLE_INCOMPLETELY / TIMEOUT / MEMOUT means FD gave up
            # without a proof; do NOT cache so the next iteration can retry
            # with the same (state, ms_gen).
            if result.status == PlanGenerationResultStatus.UNSOLVABLE_PROVEN:
                self._suffix_cache[cache_key] = None
            if self.debug_progress:
                print(f"  [suffix-async] collected: {result.status.name}")

    def shutdown(self) -> None:
        """Cleanly shut down the background suffix-planning thread pool.

        Calls ``Future.cancel()`` on the pending job if one exists.  This is
        a no-op if FD has already started as a subprocess; such a job will run
        to completion regardless.  ``executor.shutdown(wait=True,
        cancel_futures=True)`` is then called to block until any running
        subprocess finishes.  Call once after the driver loop exits.
        """
        if self._pending_suffix is not None:
            self._pending_suffix.future.cancel()
        self._suffix_executor.shutdown(wait=True, cancel_futures=True)

    def print_incumbent_summary(self) -> None:
        """Print a readable report of the best incumbent plan found so far.

        Safe to call after the driver loop terminates, regardless of whether search
        found a GT-validated goal state or stopped early.  Incumbents from M_S
        suffix planning (Algorithm 3, lines 8-10) remain valid for M* even when
        ``validated_goal_found`` is False.

        Plan source is taken from ``_best_incumbent_source`` (set in
        ``_publish_incumbent``), not inferred from ``validated_goal_found``.
        """
        elapsed = time.perf_counter() - self.time_start_loop
        print("\n" + "=" * 70)
        print("Best incumbent plan")
        print("=" * 70)

        if self._best_incumbent is None:
            print("  No incumbent published during this run.")
            print(f"  Expansions: {self.expansions}")
            print(f"  Validated goal found: {self.validated_goal_found}")
            print(f"  Wall time: {elapsed:.1f}s")
            print("=" * 70)
            return

        plan = self._best_incumbent
        cost = self._best_incumbent_cost
        if self._best_incumbent_source == "gt_search":
            plan_source = (
                "GT simulator search — every step executed and validated on GT"
            )
        elif self._best_incumbent_source == "ms_suffix":
            plan_source = (
                "M_S suffix incumbent — GT-validated prefix + sound-model suffix "
                "(Proposition 1)"
            )
        else:
            plan_source = self._best_incumbent_source or "unknown"

        print(f"  Cost:                 {cost:.0f} steps")
        print(f"  Incumbents published: {self._incumbents_published}")
        print(f"  Expansions:           {self.expansions}")
        print(f"  Validated goal found: {self.validated_goal_found}")
        print(f"  Plan source:          {plan_source}")
        print(f"  Wall time:            {elapsed:.1f}s")
        print(f"\n  Plan ({len(plan)} steps):")
        for i, (action_name, params) in enumerate(plan, start=1):
            params_str = ", ".join(str(p) for p in params)
            print(f"    {i:3d}. {action_name}({params_str})")
        print("=" * 70)

    def maybe_log_lower_bound(self) -> None:
        """Append a sparse sample of the global OPEN lower bound ``min(g + h)``."""
        probe_delta = self._cumulative_probes - self._last_lb_probe
        if probe_delta < 50 and self._last_logged_f_min is not None:
            return
        f_min = self.current_f_min()
        if f_min is None or math.isinf(f_min):
            return
        improved = (
            self._last_logged_f_min is None
            or f_min >= self._last_logged_f_min + 1.0
        )
        if improved or probe_delta >= 50:
            self.lower_bound_history.append(
                {
                    "probe": self._cumulative_probes,
                    "elapsed": time.perf_counter() - self.time_start_loop,
                    "expansion": self.expansions,
                    "f_min": f_min,
                }
            )
            self._last_logged_f_min = f_min
            self._last_lb_probe = self._cumulative_probes

    def step(self, ms_model, mc_model, sim_obj):
        """Algorithm 3 STEP: pop best frontier state and return M_C probe instructions.

        Paper: Algorithm 3 ``Step(M_S,M_C)`` — returns the instruction set
        ``{(s,<a>) | a in Applicable(M_C,s)}``, or the empty set to halt.

        Implements lines 1-11 of Algorithm 3 from the paper:

        1. Extract ``s = argmin_{s in FRONTIER}(g(s) + weight * h_MC(s))`` (WA*).
        2. If ``s |= G``: publish the validated GT plan, signal termination.
        3. Submit async suffix planning ``PLAN(M_S, s, G)`` (lines 8-10).
           Returns immediately; the result is collected next iteration.
        4. Return ``{(s, <a>) | a in APPLICABLE(M_C, s)}`` for GT probing.

        Args:
            ms_model: Current sound model M_S (for safe suffix planning).
            mc_model: Current complete model M_C (for applicability and h_MC).
            sim_obj: ``Simulator`` instance used for the goal test.

        Returns:
            ``(state, instructions)`` — the expanded state and the list of
            ``(learned_action, params)`` pairs to execute on GT.
            ``(None, None)`` — signals termination (goal reached or frontier empty).
        """
        if not self.frontier:
            return None, None

        state = self.pop_best()
        if state is None:
            return None, None

        # Lines 4-7: goal test — state reached entirely via GT-validated probes.
        t0 = time.perf_counter()
        if sim_obj.is_goal(state):
            self.validated_goal_found = True
            self._publish_incumbent(self.reconstruct_plan(state), source="gt_search")
            self._step_timing["goal_test_sec"] += time.perf_counter() - t0
            return None, None
        self._step_timing["goal_test_sec"] += time.perf_counter() - t0

        # Lines 8-10: submit optimal suffix planning in the background (Proposition 1).
        # The result is harvested by collect_suffix_result() at the next iteration.
        if self.suffix_planning:
            t0 = time.perf_counter()
            self.submit_suffix_async(ms_model, state)
            self._step_timing["suffix_submit_sec"] += time.perf_counter() - t0

        # Line 11: one-step M_C probes for GT expansion.
        instructions = self.applicable_mc(state, mc_model)
        return state, instructions

class Simulator:
    """Ground-truth planning simulator (black-box oracle).

    Paper: Algorithm 1 — ``Query(i)``. This is the only component holding M*;
    every other class sees the world solely through its answers.

    Executes one-step probes and returns raw 5-tuples.
    Does not build demonstrations or update planner state.

    Attributes:
        gt_problem: Parsed ground-truth UP problem.
        _gt_sim: Reused UP ``SequentialSimulator`` for probes and goal tests.
    """

    def __init__(self, gt_problem):
        """Bind the simulator to a ground-truth problem.

        Args:
            gt_problem: Parsed UP problem with true dynamics and goals.
        """
        self.gt_problem = gt_problem
        self._gt_sim = SequentialSimulator(problem=gt_problem)

    def initial_state(self):
        """Return the GT initial UP state (PDDL :init).

        Returns:
            UP ``State`` at s0.
        """
        return self._gt_sim.get_initial_state()

    def is_goal(self, up_state) -> bool:
        """Check whether ``up_state`` satisfies the PDDL goal.

        Paper: Algorithm 3 ``Step`` — the ``s |= G`` test. Evaluated on the GT
        simulator, never on M_C.

        Args:
            up_state: Candidate goal state on the GT simulator.

        Returns:
            True if all goal fluents hold in ``up_state``.
        """
        return self._gt_sim.is_goal(up_state)

    def probe(self, state, learned_action, params):
        """Execute one M_C instruction on the GT simulator.

        Paper: Algorithm 1 — ``Query(i)`` for a single instruction ``i``.

        Args:
            state: Pre-state on GT.
            learned_action: Versioned action from M_C applicability.
            params: Ground parameters for the action.

        Returns:
            Tuple ``(pre_state, action_name, params, post_state, gt_action)``;
            ``post_state`` is ``None`` when the step fails on GT.
        """
        name = _action_base_name(learned_action)
        true_action = self.gt_problem.action(name)
        if self._gt_sim.is_applicable(state, true_action, params):
            post = self._gt_sim.apply(state, true_action, params)
            return state, name, params, post, true_action
        return state, name, params, None, true_action

    def run_probes(self, state, instructions):
        """Run all probe instructions at ``state``, deduplicating by GT identity.

        Paper: Algorithm 1 — ``D <- D U Query(i)`` over every ``i in I``.

        ASCAL's complete model M_C can contain multiple versioned copies of the
        same base action (e.g. ``stack_version0``, ``stack_version1``) that all
        map to the same GT action with the same parameters.  Executing duplicates
        would pass redundant demonstrations to the learner.  We deduplicate by
        ``(base_action_name, params)`` before probing.

        Args:
            state: Expanded frontier state.
            instructions: ``(learned_action, params)`` from ``applicable_mc``.

        Returns:
            List of probe tuples (positive and negative), one per unique GT action.
        """
        seen = set()
        results = []
        for learned_action, params in instructions:
            key = (_action_base_name(learned_action), params)
            if key in seen:
                continue
            seen.add(key)
            results.append(self.probe(state, learned_action, params))
        return results

    def validate_plan(
        self, plan_steps: list[tuple[str, Any]] | None
    ) -> dict[str, Any]:
        """Replay a published plan on the GT simulator (I8 certificate).

        Call **after** freezing search ``wall_time`` — this check is outside the
        time budget and must not inflate ``wall_time_sec``.

        Args:
            plan_steps: Incumbent as ``(action_name, params)`` tuples, or
                ``None`` if no plan was published.

        Returns:
            Dict with ``executable``, ``goal_reached``, ``steps_executed``,
            and ``reason`` (``None`` on success).
        """
        if plan_steps is None:
            return {
                "executable": False,
                "goal_reached": False,
                "steps_executed": 0,
                "reason": "no_plan",
            }
        state = self.initial_state()
        if not plan_steps:
            return {
                "executable": True,
                "goal_reached": bool(self.is_goal(state)),
                "steps_executed": 0,
                "reason": None,
            }
        for i, (name, params) in enumerate(plan_steps):
            try:
                true_action = self.gt_problem.action(name)
            except Exception as e:
                return {
                    "executable": False,
                    "goal_reached": False,
                    "steps_executed": i,
                    "reason": f"unknown_action:{name}:{e}",
                }
            if not self._gt_sim.is_applicable(state, true_action, params):
                return {
                    "executable": False,
                    "goal_reached": False,
                    "steps_executed": i,
                    "reason": f"not_applicable_at_step_{i}",
                }
            nxt = self._gt_sim.apply(state, true_action, params)
            if nxt is None:
                return {
                    "executable": False,
                    "goal_reached": False,
                    "steps_executed": i,
                    "reason": f"apply_failed_at_step_{i}",
                }
            state = nxt
        return {
            "executable": True,
            "goal_reached": bool(self.is_goal(state)),
            "steps_executed": len(plan_steps),
            "reason": None,
        }


def sound_complete_convergence_report(learner: ASCALLearner, gt_problem) -> dict[str, Any]:
    """Per-action version-space convergence snapshot."""
    actions = list(gt_problem.actions)
    rep = learner.version_space_size
    per_action: dict[str, dict[str, Any]] = {}
    n_conv = 0
    for action in actions:
        row = rep.get(action.name, {})
        converged = bool(row.get("converged", False))
        if converged:
            n_conv += 1
        per_action[action.name] = {
            "converged": converged,
            "n_pre_interval": row.get("n_pre"),
            "n_eff_proxy": row.get("n_eff"),
            "total": row.get("total"),
        }
    return {
        "domain_action_count": len(actions),
        "converged_action_count": n_conv,
        "per_action": per_action,
        "criterion": "version_space_size",
    }


def _version_space_totals(report: dict[str, Any]) -> tuple[int, int]:
    """Reduce a convergence report to ``(sum n_pre_interval, sum total)``.

    Sums the per-action version-space sizes into two scalars.  Uses the same
    aggregation as ``aggregate_results_mg_wa._version_space_sums`` so the
    time-series samples produced by ``track_version_space`` line up exactly
    with the ``vs_n_pre_*`` / ``vs_total_*`` summary columns.
    """
    per = report.get("per_action", {})
    n_pre = 0
    total = 0
    for row in per.values():
        if not isinstance(row, dict):
            continue
        try:
            n_pre += int(row.get("n_pre_interval", 0) or 0)
            total += int(row.get("total", 0) or 0)
        except (TypeError, ValueError):
            continue
    return n_pre, total


def _serialize_plan(plan_steps: list[tuple[str, tuple]] | None) -> list[dict[str, Any]] | None:
    """Plan steps as JSON-serialisable ``{action, params}`` records (``None`` passes through)."""
    if plan_steps is None:
        return None
    return [
        {"action": name, "params": [str(p) for p in params]}
        for name, params in plan_steps
    ]


def _progress(msg: str = "", *, enabled: bool) -> None:
    """Print a progress line when progress reporting is enabled; otherwise a no-op."""
    if enabled:
        print(msg, flush=True)


def run_model_guided(
    gt_problem,
    *,
    heuristic: str = DEFAULT_HEURISTIC,
    weight: float = DEFAULT_WEIGHT,
    monotone_heuristic: bool | None = None,
    prune_by_incumbent: bool = True,
    use_g_cost: bool = True,
    suffix_planning: bool = True,
    deferred_heuristic: bool = False,
    rebuild_debounce: int = 0,
    rebuild_warmup: int = 0,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_wall_sec: float | None = None,
    sound_planner_name: str = "fast-downward",
    suffix_fail_backoff: int = 3,
    suffix_satisficing_until_incumbent: bool = True,
    suffix_satisficing_bound: int = 15,
    verbose: bool = False,
    verbose_every: int = 1,
    trace_callback: Callable[[dict[str, Any]], None] | None = None,
    track_version_space: bool = False,
) -> dict[str, Any]:
    """Run weighted-A* model-guided interaction on one UP problem.

    Paper: Algorithm 1 — the driver loop itself:
    ``Models()`` -> ``Step()`` -> ``Query()`` -> ``Update()`` -> ``Feedback()``.

    When ``track_version_space`` is True, the ASCAL version-space size (sum of
    per-action hypothesis-interval totals) is sampled once per expansion and
    returned as ``version_space_history`` — a time series of
    ``{elapsed, iteration, expansions, probes, vs_n_pre, vs_total,
    converged_action_count}`` for plotting convergence against wall-clock time.
    It is **off by default**: each sample recomputes the per-action convergence
    report, a real per-iteration cost, so enable it only for debug/analysis
    runs and leave it off for speed.
    """
    wall0 = time.perf_counter()
    if verbose_every < 1:
        verbose_every = 1

    def wall_exceeded() -> bool:
        """True once this run's wall-clock budget is spent."""
        return (
            max_wall_sec is not None
            and max_wall_sec > 0
            and (time.perf_counter() - wall0) >= max_wall_sec
        )

    learner_mod = LearnerModule(gt_problem)
    sim = Simulator(gt_problem)
    version_space_at_start = sound_complete_convergence_report(
        learner_mod._learner, gt_problem
    )
    if prune_by_incumbent and heuristic not in _ADMISSIBLE_HEURISTICS:
        print(
            f"[WARN] incumbent pruning enabled with inadmissible heuristic "
            f"{heuristic!r}: states leading to better solutions may be pruned "
            f"(published incumbents remain GT-valid). Pass "
            f"prune_by_incumbent=False / --no-prune for pure guidance runs.",
            file=sys.stderr,
        )
    planning = PlanningModule(
        gt_problem,
        heuristic=heuristic,
        weight=weight,
        prune_by_incumbent=prune_by_incumbent,
        use_g_cost=use_g_cost,
        suffix_planning=suffix_planning,
        monotone_heuristic=monotone_heuristic,
        sound_planner_name=sound_planner_name,
        suffix_fail_backoff=suffix_fail_backoff,
        suffix_satisficing_until_incumbent=suffix_satisficing_until_incumbent,
        suffix_satisficing_bound=suffix_satisficing_bound,
        deferred_heuristic=deferred_heuristic,
        debug_progress=verbose,
        start_time=wall0,
    )

    phase_timing: dict[str, float] = {
        "init_complete_model_sec": 0.0,
        "init_rebuild_h_sec": 0.0,
        "suffix_collect_sec": 0.0,
        "step_sec": 0.0,
        "sound_model_sec": 0.0,
        "sound_model_after_ingest_sec": 0.0,
        "h_mc_aux_sec": 0.0,
        "trace_prep_sec": 0.0,
        "trace_sec": 0.0,
        "probes_sec": 0.0,
        "ingest_sec": 0.0,
        "feedback_sec": 0.0,
        "complete_model_sec": 0.0,
        "rebuild_h_sec": 0.0,
        "iter_elapsed_sec": 0.0,
    }

    s0 = sim.initial_state()
    planning.init_from(s0)

    _progress("Building initial M_C and h_MC heuristic...", enabled=verbose)
    t0 = time.perf_counter()
    mc = learner_mod.complete_model()
    t_complete_model = time.perf_counter() - t0
    phase_timing["init_complete_model_sec"] = t_complete_model
    t0 = time.perf_counter()
    planning.rebuild_heuristic(mc)
    t_rebuild = time.perf_counter() - t0
    phase_timing["init_rebuild_h_sec"] = t_rebuild

    _progress(
        f"Initial state: g={planning.g[s0]}, frontier_size=1",
        enabled=verbose,
    )
    _progress(
        f"[init] WA* weight={weight} heuristic={heuristic!r} "
        f"M_C actions={len(list(mc.actions))} "
        f"complete_model={t_complete_model:.2f}s rebuild_h={t_rebuild:.2f}s",
        enabled=verbose,
    )

    # Rebuild debounce (hybrid trigger): between rebuilds the search runs on
    # the stale M_C export — sound, because under refinement the stale h stays
    # admissible (paper's delayed-reordering observation) and the stale probe
    # set is a superset of the current one (I4 holds).  A rebuild fires on an
    # upper-border removal (significant refinement), during the warmup window
    # (first rebuild_warmup iterations, where refinement is fastest and stale
    # probe filters cost most), or once an unexported change has been pending
    # for rebuild_debounce iterations.  Staleness is bounded in *iterations*,
    # not change events: redundant probes under a stale filter cause no
    # further model changes, so a change-count trigger would starve itself.
    if rebuild_debounce > 0:
        border_fp_prev, border_total_prev = learner_mod.border_signature()
    else:
        border_fp_prev, border_total_prev = None, 0
    pending_model_changes = False
    iters_since_rebuild = 0
    rebuild_skips_debounce = 0
    rebuild_skips_no_change = 0
    rebuilds_on_warmup = 0
    rebuilds_on_border_removal = 0
    rebuilds_on_stale_limit = 0

    cumulative_probes = 0
    cumulative_pos = 0
    cumulative_neg = 0
    loop_i = 0
    probes_to_first_incumbent: int | None = None
    probes_to_goal: int | None = None
    first_incumbent_cost: float | None = None
    version_space_at_first_incumbent: dict[str, Any] | None = None
    stop_reason = "unknown"
    outcome = "UNSOLVED"

    def maybe_capture_first_incumbent_vs() -> None:
        """Snapshot the version space the first time an incumbent is published.

        The paper reports how much of the model had been pinned down at the moment a
        first solution appeared, so this must be captured exactly once, at that event,
        rather than recomputed at the end of the run.
        """
        nonlocal probes_to_first_incumbent, first_incumbent_cost
        nonlocal version_space_at_first_incumbent
        if (
            probes_to_first_incumbent is None
            and planning._incumbents_published > 0
        ):
            probes_to_first_incumbent = cumulative_probes
            first_incumbent_cost = planning._best_incumbent_cost
            version_space_at_first_incumbent = sound_complete_convergence_report(
                learner_mod._learner, gt_problem
            )

    version_space_history: list[dict[str, Any]] = []

    def sample_version_space(report: dict[str, Any] | None = None) -> None:
        """Append one ``(time, size)`` version-space sample (no-op if disabled).

        Reads the current learner state, so call it after ``ingest_probes`` to
        capture the effect of the latest probes.  Recomputes the per-action
        convergence report unless a precomputed ``report`` is supplied (reused
        for the t=0 seed).
        """
        if not track_version_space:
            return
        rep = report if report is not None else sound_complete_convergence_report(
            learner_mod._learner, gt_problem
        )
        n_pre, total = _version_space_totals(rep)
        version_space_history.append({
            "elapsed": time.perf_counter() - wall0,
            "iteration": loop_i,
            "expansions": planning.expansions,
            "probes": cumulative_probes,
            "vs_n_pre": n_pre,
            "vs_total": total,
            "converged_action_count": rep.get("converged_action_count"),
        })

    # t=0 seed: reuse the start-of-run report already computed above.
    sample_version_space(version_space_at_start)

    try:
        while planning.frontier and (
            max_iterations <= 0 or planning.expansions < max_iterations
        ):
            if wall_exceeded():
                stop_reason = "timeout"
                outcome = "ABORT_TIMEOUT"
                break

            t0 = time.perf_counter()
            planning.collect_suffix_result()
            phase_timing["suffix_collect_sec"] += time.perf_counter() - t0
            maybe_capture_first_incumbent_vs()

            loop_i += 1
            t_iter = time.perf_counter()

            if suffix_planning:
                t0 = time.perf_counter()
                ms = learner_mod.sound_model()
                phase_timing["sound_model_sec"] += time.perf_counter() - t0
                n_ms = len(list(ms.actions))
            else:
                # Suffix ablation: M_S exports feed only the suffix path.
                ms = None
                n_ms = None
            n_mc = len(list(mc.actions))

            t0 = time.perf_counter()
            state, instructions = planning.step(ms, mc, sim)
            t_step = time.perf_counter() - t0
            phase_timing["step_sec"] += t_step
            maybe_capture_first_incumbent_vs()

            if state is None:
                phase_timing["iter_elapsed_sec"] += time.perf_counter() - t_iter
                if planning.validated_goal_found:
                    stop_reason = "goal"
                    outcome = "SOLVED"
                    if probes_to_goal is None:
                        probes_to_goal = cumulative_probes
                elif not math.isinf(planning._best_incumbent_cost):
                    # Frontier exhausted while holding a GT-valid incumbent: with
                    # an admissible h the prune bound g + h_MC certifies it optimal
                    # (at any weight); an inadmissible h yields no certificate.
                    stop_reason = (
                        "incumbent_optimal"
                        if heuristic in _ADMISSIBLE_HEURISTICS
                        else "frontier_exhausted"
                    )
                else:
                    stop_reason = "empty_frontier"
                break

            t0 = time.perf_counter()
            h_expanded = planning._h_mc(state)
            phase_timing["h_mc_aux_sec"] += time.perf_counter() - t0

            if not instructions:
                phase_timing["iter_elapsed_sec"] += time.perf_counter() - t_iter
                if verbose and loop_i % verbose_every == 0:
                    _progress(
                        f"[iter {loop_i}] expansions={planning.expansions} "
                        f"frontier={len(planning.frontier)} "
                        f"M_S={n_ms} M_C={n_mc} probes=0 (M_C dead-end) "
                        f"step={t_step:.2f}s elapsed={time.perf_counter() - wall0:.1f}s",
                        enabled=True,
                    )
                continue

            t0 = time.perf_counter()
            probes = sim.run_probes(state, instructions)
            t_probes = time.perf_counter() - t0
            phase_timing["probes_sec"] += t_probes

            t0 = time.perf_counter()
            learner_mod.ingest_probes(probes)
            t_ingest = time.perf_counter() - t0
            phase_timing["ingest_sec"] += t_ingest

            if suffix_planning:
                t0 = time.perf_counter()
                ms_after = learner_mod.sound_model()
                planning.sync_ms_generation(ms_after)
                phase_timing["sound_model_after_ingest_sec"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            planning.feedback_from_probes(probes)
            t_feedback = time.perf_counter() - t0
            phase_timing["feedback_sec"] += t_feedback

            if rebuild_debounce > 0:
                border_fp, border_total = learner_mod.border_signature()
                border_shrunk = border_total < border_total_prev
                if border_fp != border_fp_prev:
                    pending_model_changes = True
                border_fp_prev, border_total_prev = border_fp, border_total
                iters_since_rebuild += 1
                in_warmup = loop_i <= rebuild_warmup
                do_rebuild = pending_model_changes and (
                    in_warmup
                    or border_shrunk
                    or iters_since_rebuild >= rebuild_debounce
                )
            else:
                border_shrunk = False
                in_warmup = False
                do_rebuild = True

            if do_rebuild:
                if rebuild_debounce > 0:
                    if in_warmup:
                        rebuilds_on_warmup += 1
                    elif border_shrunk:
                        rebuilds_on_border_removal += 1
                    else:
                        rebuilds_on_stale_limit += 1
                pending_model_changes = False
                iters_since_rebuild = 0

                t0 = time.perf_counter()
                mc = learner_mod.complete_model()
                t_complete_model = time.perf_counter() - t0
                phase_timing["complete_model_sec"] += t_complete_model

                t0 = time.perf_counter()
                gen_before = planning._generation
                planning.rebuild_heuristic(mc)
                t_rebuild = time.perf_counter() - t0
                phase_timing["rebuild_h_sec"] += t_rebuild
                generation_bumped = planning._generation > gen_before
            else:
                if pending_model_changes:
                    rebuild_skips_debounce += 1
                else:
                    rebuild_skips_no_change += 1
                t_complete_model = 0.0
                t_rebuild = 0.0
                generation_bumped = False

            n_probes = len(probes)
            n_pos = sum(1 for p in probes if p[3] is not None)
            n_neg = n_probes - n_pos
            cumulative_probes += n_probes
            cumulative_pos += n_pos
            cumulative_neg += n_neg
            planning._cumulative_probes = cumulative_probes

            f_lb = None
            f_w = None
            if trace_callback is not None or verbose:
                t0 = time.perf_counter()
                f_lb = planning.lower_bound(state)
                f_w = planning.f_score(state)
                phase_timing["trace_prep_sec"] += time.perf_counter() - t0
            ub = planning._best_incumbent_cost

            if trace_callback is not None:
                t0 = time.perf_counter()
                trace_callback(
                    {
                        "exp": planning.expansions,
                        "probe": cumulative_probes,
                        "elapsed": time.perf_counter() - wall0,
                        "g": planning.g[state],
                        "h": h_expanded,
                        "f_lb": f_lb,
                        "f_w": f_w,
                        "weight": weight,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "frontier": len(planning.frontier),
                        "ms": n_ms,
                        "mc": n_mc,
                        "reorder": generation_bumped,
                        "ub": None if math.isinf(ub) else ub,
                        "ms_gen": planning._ms_generation,
                    }
                )
                phase_timing["trace_sec"] += time.perf_counter() - t0

            planning.maybe_log_lower_bound()

            # Version-space evolution sample (post-ingest state); no-op unless
            # track_version_space is on.  Kept outside the trace_callback block
            # so it can be enabled independently of --trace.
            sample_version_space()

            t_iter_elapsed = time.perf_counter() - t_iter
            phase_timing["iter_elapsed_sec"] += t_iter_elapsed

            if verbose and loop_i % verbose_every == 0:
                st = planning.step_timing_summary()
                aux = planning.aux_timing_summary()
                _progress(
                    f"[iter {loop_i}] expansions={planning.expansions} "
                    f"frontier={len(planning.frontier)} heap={len(planning._open_heap)} "
                    f"g={planning.g[state]:.0f} f_lb={f_lb:.0f} f_w={f_w:.0f} "
                    f"M_S={n_ms} M_C={n_mc} probes={n_probes} (+{n_pos}) "
                    f"incumbents={planning._incumbents_published} UB={ub} "
                    f"step={t_step:.2f}s "
                    f"(pop={st['pop_best_sec']:.2f}s lazy={st['pop_best_lazy_repush_sec']:.2f}s "
                    f"mc_app={st['mc_applicable_sec']:.2f}s mc_inj={st['mc_inject_sec']:.2f}s "
                    f"suf_sub={st['suffix_submit_sec']:.2f}s) "
                    f"probes={t_probes:.2f}s ingest={t_ingest:.2f}s "
                    f"feedback={t_feedback:.2f}s complete_model={t_complete_model:.2f}s "
                    f"rebuild_h={t_rebuild:.2f}s "
                    f"f_min_total={aux['f_min_scan_sec']:.2f}s "
                    f"iter={t_iter_elapsed:.2f}s "
                    f"elapsed={time.perf_counter() - wall0:.1f}s",
                    enabled=True,
                )
        else:
            if wall_exceeded():
                stop_reason = "timeout"
                outcome = "ABORT_TIMEOUT"
            elif planning.validated_goal_found:
                stop_reason = "goal"
                outcome = "SOLVED"
                if probes_to_goal is None:
                    probes_to_goal = cumulative_probes
            elif not planning.frontier:
                if math.isinf(planning._best_incumbent_cost):
                    stop_reason = "empty_frontier"
                elif heuristic in _ADMISSIBLE_HEURISTICS:
                    stop_reason = "incumbent_optimal"
                else:
                    stop_reason = "frontier_exhausted"
            else:
                stop_reason = "max_iterations"

            if verbose and not planning.validated_goal_found:
                if stop_reason == "incumbent_optimal":
                    _progress(
                        "Stopped: frontier exhausted — incumbent proved optimal",
                        enabled=True,
                    )
                elif stop_reason == "frontier_exhausted":
                    _progress(
                        "Stopped: frontier exhausted with incumbent "
                        "(no optimality certificate under inadmissible h)",
                        enabled=True,
                    )
                elif not planning.frontier:
                    _progress(
                        "Stopped: empty frontier (problem unsolvable under current M_C)",
                        enabled=True,
                    )
                else:
                    _progress(f"Stopped: max_iterations={max_iterations}", enabled=True)
    except MemoryError:
        # Per-process rlimit breach (--mem-limit-gb): salvage the partial
        # record — outcome/stats/timing below reflect progress up to the
        # abort, so ABORT_MEMORY rows aggregate with real numbers instead
        # of nulls. The driver's outer MemoryError handler remains the
        # fallback if this recovery path itself exhausts memory.
        gc.collect()
        stop_reason = "memory_limit"
        outcome = "ABORT_MEMORY"

    t0 = time.perf_counter()
    planning.collect_suffix_result()
    phase_timing["suffix_collect_sec"] += time.perf_counter() - t0
    maybe_capture_first_incumbent_vs()
    planning.shutdown()

    if verbose and planning.validated_goal_found:
        _progress(
            f"\nValidated goal found after {planning.expansions} expansions.",
            enabled=True,
        )
    if verbose:
        planning.print_incumbent_summary()

    if outcome == "UNSOLVED" and planning.validated_goal_found:
        outcome = "SOLVED"
        stop_reason = "goal"
    elif outcome == "UNSOLVED" and not math.isinf(planning._best_incumbent_cost):
        outcome = "SOLVED"
        if stop_reason == "unknown":
            stop_reason = "incumbent"
    elif outcome == "ABORT_TIMEOUT" and not math.isinf(planning._best_incumbent_cost):
        # Anytime semantics: a GT-valid incumbent exists at the time limit, so
        # the run is solved; stop_reason keeps recording the timeout.
        outcome = "SOLVED"

    # Freeze search wall clock BEFORE post-hoc plan validation. Validation is an
    # I8 certificate outside --time-limit / wall_time_sec (must not inflate either).
    wall_time = time.perf_counter() - wall0
    waste_fraction = (
        cumulative_neg / cumulative_probes if cumulative_probes > 0 else 0.0
    )
    plan_steps = planning._best_incumbent
    plan_cost = None if plan_steps is None else len(plan_steps)

    t_val0 = time.perf_counter()
    gt_replay = sim.validate_plan(plan_steps)
    plan_validation_sec = time.perf_counter() - t_val0
    if (
        plan_steps is not None
        and not (gt_replay.get("executable") and gt_replay.get("goal_reached"))
    ):
        print(
            f"[WARN] post-search GT plan validation failed: {gt_replay}",
            file=sys.stderr,
        )

    suffix_improvements = sum(
        1 for row in planning.incumbent_history if row.get("source") == "ms_suffix"
    )
    suffix_timing = planning.suffix_timing_summary()
    step_timing = planning.step_timing_summary()
    aux_timing = planning.aux_timing_summary()
    iter_elapsed_sec = phase_timing["iter_elapsed_sec"]
    tracked_main = sum(
        v for k, v in phase_timing.items() if k != "iter_elapsed_sec"
    )
    f_min_scan_sec = aux_timing["f_min_scan_sec"]
    accounted_sec = tracked_main + f_min_scan_sec
    iter_accounted_sec = (
        phase_timing["suffix_collect_sec"]
        + phase_timing["sound_model_sec"]
        + phase_timing["sound_model_after_ingest_sec"]
        + phase_timing["step_sec"]
        + phase_timing["h_mc_aux_sec"]
        + phase_timing["trace_prep_sec"]
        + phase_timing["trace_sec"]
        + phase_timing["probes_sec"]
        + phase_timing["ingest_sec"]
        + phase_timing["feedback_sec"]
        + phase_timing["complete_model_sec"]
        + phase_timing["rebuild_h_sec"]
        + f_min_scan_sec
    )
    iter_residual_sec = max(0.0, iter_elapsed_sec - iter_accounted_sec)
    residual_sec = max(0.0, wall_time - accounted_sec)
    timing = {
        **{k: round(v, 6) for k, v in phase_timing.items()},
        **{f"aux_{k}": round(v, 6) if isinstance(v, float) else v
           for k, v in aux_timing.items()},
        **{f"step_{k}": round(v, 6) if isinstance(v, float) else v
           for k, v in step_timing.items()},
        **{f"suffix_{k}": v for k, v in suffix_timing.items() if k != "skips"},
        "suffix_skips": suffix_timing["skips"],
        "wall_time_sec": wall_time,
        "tracked_main_loop_sec": round(tracked_main, 6),
        "accounted_sec": round(accounted_sec, 6),
        "residual_sec": round(residual_sec, 6),
        "iter_accounted_sec": round(iter_accounted_sec, 6),
        "iter_residual_sec": round(iter_residual_sec, 6),
        # Outside the search budget (not part of wall_time_sec / accounted_sec).
        "plan_validation_sec": round(plan_validation_sec, 6),
    }
    if wall_time > 0:
        timing["accounted_fraction"] = round(accounted_sec / wall_time, 6)
        timing["residual_fraction"] = round(residual_sec / wall_time, 6)
        timing["aux_f_min_scan_fraction"] = round(f_min_scan_sec / wall_time, 6)
        timing["iter_elapsed_fraction"] = round(iter_elapsed_sec / wall_time, 6)
        timing["suffix_fd_fraction"] = round(
            suffix_timing["fd_wall_sec"] / wall_time, 6
        )
        timing["rebuild_h_fraction"] = round(
            phase_timing["rebuild_h_sec"] / wall_time, 6
        )
        timing["probes_fraction"] = round(
            phase_timing["probes_sec"] / wall_time, 6
        )
        timing["step_fraction"] = round(
            phase_timing["step_sec"] / wall_time, 6
        )
        step_total = step_timing.get("total_sec", 0.0)
        if step_total > 0:
            timing["step_pop_best_fraction_of_step"] = round(
                step_timing["pop_best_sec"] / step_total, 6
            )
            timing["step_mc_applicable_fraction_of_step"] = round(
                step_timing["mc_applicable_sec"] / step_total, 6
            )
            timing["step_mc_ground_fraction_of_step"] = round(
                step_timing.get("mc_ground_sec", 0.0) / step_total, 6
            )
            timing["step_mc_inject_fraction_of_step"] = round(
                step_timing["mc_inject_sec"] / step_total, 6
            )
            timing["step_suffix_submit_fraction_of_step"] = round(
                step_timing["suffix_submit_sec"] / step_total, 6
            )

    return {
        "outcome": outcome,
        "stop_reason": stop_reason,
        "goal_reached": bool(planning.validated_goal_found),
        "plan": _serialize_plan(plan_steps),
        "plan_cost": plan_cost,
        "gt_replay": gt_replay,
        "wall_time_sec": wall_time,
        "expansions": planning.expansions,
        "incumbents_published": planning._incumbents_published,
        "stats": {
            "method": "model_guided_wa",
            "iterations": loop_i,
            "expansions": planning.expansions,
            "simulator_probes": cumulative_probes,
            "demos_positive": cumulative_pos,
            "demos_negative": cumulative_neg,
            "ingest_probes_repeated": learner_mod._probe_repeats,
            "ingest_unique_pairs": len(learner_mod._seen_probe_keys),
            "ingest_convert_sec": round(learner_mod._ingest_convert_sec, 3),
            "ingest_lift_sec": round(learner_mod._ingest_lift_sec, 3),
            "ingest_update_sec": round(learner_mod._ingest_update_sec, 3),
            "probes_to_first_incumbent": probes_to_first_incumbent,
            "probes_to_goal": probes_to_goal,
            "first_incumbent_cost": first_incumbent_cost,
            "best_incumbent_cost": plan_cost,
            "waste_fraction": waste_fraction,
            "heap_reorders": planning._heap_reorders,
            "heuristic": planning.heuristic_name,
            "weight": weight,
            "prune_by_incumbent": prune_by_incumbent,
            "use_g_cost": use_g_cost,
            "suffix_planning": suffix_planning,
            "deferred_heuristic": deferred_heuristic,
            "h_mc_evals": planning._h_evals,
            "rebuild_debounce": rebuild_debounce,
            "rebuild_warmup": rebuild_warmup,
            "rebuild_skips_debounce": rebuild_skips_debounce,
            "rebuild_skips_no_change": rebuild_skips_no_change,
            "rebuilds_on_warmup": rebuilds_on_warmup,
            "rebuilds_on_border_removal": rebuilds_on_border_removal,
            "rebuilds_on_stale_limit": rebuilds_on_stale_limit,
            "gt_replay_ok": bool(
                gt_replay.get("executable") and gt_replay.get("goal_reached")
            ),
        },
        "suffix_stats": {
            "submissions": planning._suffix_submissions,
            "cache_hits": planning._suffix_cache_hits,
            "improvements": suffix_improvements,
            **suffix_timing,
        },
        "timing": timing,
        "incumbent_history": planning.incumbent_history,
        "suffix_attempts": planning.suffix_attempts,
        "lower_bound_history": planning.lower_bound_history,
        "version_space_at_start": version_space_at_start,
        "version_space_at_first_incumbent": version_space_at_first_incumbent,
        "version_space_history": version_space_history,
        "learner": learner_mod._learner,
    }
