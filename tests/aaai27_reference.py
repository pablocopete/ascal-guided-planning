"""Frozen reference: the AAAI-27 ``LearnerModule``, copied verbatim (code
unchanged) from ``experiments/DH_ASTAR/scripts/mono_weighted_core.py`` of the
AAAI-27 release. Used only by ``test_learner_equivalence.py`` to check that the
library's ``ASCALLearner`` learns exactly the same models. Do not edit.
"""
# ruff: noqa
from __future__ import annotations

import time
from itertools import product as iproduct
from typing import Any

from ascal import Learner as ASCALLearner
from ascal.models import Action as VAction, Demonstration
from ascal.transitions import (
    build_literal_descriptors,
    lift_demonstrations,
    signature_to_state,
    state_to_signature,
)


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

