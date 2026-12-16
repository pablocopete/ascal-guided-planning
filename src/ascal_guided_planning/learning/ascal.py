"""ASCAL: sound and complete action-model learning for classical planning.

Wraps the ``ascal`` package (pinned to the release used in AAAI-27). The logic
is the AAAI-27 ``LearnerModule`` (``experiments/DH_ASTAR/scripts/
mono_weighted_core.py``), with one change: it is built from a
``TaskSignature`` instead of the ground-truth
problem, so the learner provably never sees the true action dynamics.
"""

from __future__ import annotations

import copy
import time
from typing import Iterable

from ascal import Learner as _ASCAL
from ascal.models import Action as _VAction, Demonstration as _Demonstration
from ascal.transitions import (
    build_literal_descriptors,
    lift_demonstrations,
    signature_to_state,
    state_to_signature,
)

from ..environment import StateCodec
from ..task import TaskSignature
from ..types import Transition


class ASCALLearner:
    """Learner for classical planning tasks.

    Models (all Unified Planning problems over the task's vocabulary):

    - ``sound_model``: ``M_S``, the lower border.
    - ``complete_model``: ``M_C``, the full version space (ascal's
      ``complete_model``): every transition still possible under the
      observations is allowed. DMPV's "complete" tier plans in it. It can be
      large (exponential in the number of undecided effects).
    - ``upper_border``: a compact model with one action per precondition
      hypothesis and one maximal non-contradictory guess of its effects
      (ascal's ``upper_border_single``). It allows every action wherever the
      true action may be applicable, but its effects can be wrong, so it is not
      transition-complete. DH-A* uses it as ``M_C`` (applicability and
      heuristic only; successor states come from the environment).
    - ``border_model``: the model DMPV's middle ("border") tier plans in.
      By default ``upper_border``, which is what every AAAI-27 DMPV run used
      (``--border-export single``). With ``split=True`` it splits ambiguous
      effect polarities into versions (``upper_border_split``); this can grow
      very large (it does not finish on gold-miner), so pass ``cap`` to bound
      it.

    Example::

        learner = ASCALLearner(task)
        learner.update([Transition(pre, GroundAction("pick-up", ("a",)), post)])
        m_s, m_c = learner.sound_model(), learner.complete_model()

    What ASCAL learns is *lifted* (about action schemas, not objects), so it
    carries over to other problems of the same domain: see ``for_task``.
    """

    def __init__(self, task: TaskSignature):
        self.task = task
        problem = task.problem
        self._descriptors = build_literal_descriptors(task.ground_fluents)
        self._ascal = _ASCAL(
            problem.fluents,
            problem.actions,
            [problem.fluent(n) for n in sorted(task.static_fluents)],
        )
        self._codec: StateCodec | None = None
        # Diagnostics, as in AAAI-27 LearnerModule (reported in Result.stats).
        self._seen_probe_keys: set = set()
        self._probe_repeats = 0
        self._ingest_convert_sec = 0.0
        self._ingest_lift_sec = 0.0
        self._ingest_update_sec = 0.0

    # ------------------------------------------------------------ learning
    def update(self, transitions: Iterable[Transition]) -> None:
        """Learn from transitions expressed with atoms (see ``types``)."""
        codec = self._state_codec()
        probes = []
        for t in transitions:
            pre = codec.to_up(t.pre)
            post = None if t.post is None else codec.to_up(t.post)
            probes.append((pre, t.action.name, t.action.args, post))
        self.update_up(probes)

    def update_up(self, probes) -> None:
        """Learn from ``(pre, action_name, params, post_or_None, ...)`` UP tuples.

        Internal fast path used by the algorithms (no atom conversion).
        Identical to AAAI-27 ``LearnerModule.ingest_probes``.
        """
        probes = list(probes)
        for p in probes:
            key = (p[0], p[1], p[2])
            if key in self._seen_probe_keys:
                self._probe_repeats += 1
            else:
                self._seen_probe_keys.add(key)
        t0 = time.perf_counter()
        demos = {self._make_demo(p[0], p[1], p[2], p[3]) for p in probes}
        t1 = time.perf_counter()
        lifted = lift_demonstrations(list(demos), list(self.task.problem.actions))
        t2 = time.perf_counter()
        self._ascal.update_batch(lifted)
        t3 = time.perf_counter()
        self._ingest_convert_sec += t1 - t0
        self._ingest_lift_sec += t2 - t1
        self._ingest_update_sec += t3 - t2

    def _make_demo(self, pre_state, action_name, params, post_state):
        pre_v = self._to_vstate(pre_state)
        post_v = self._to_vstate(post_state) if post_state is not None else None
        return _Demonstration(pre_v, _VAction(action_name, tuple(str(p) for p in params)), post_v)

    def _to_vstate(self, up_state):
        return signature_to_state(state_to_signature(up_state, self._descriptors))

    def for_task(self, task: TaskSignature) -> "ASCALLearner":
        """A learner for another problem of the same domain, starting from
        everything this learner has learned.

        The learned version space is about action schemas, so it is valid for
        any problem with the same actions and predicates (other objects,
        initial state or goal). This learner is not modified.

        Raises:
            ValueError: if ``task`` has a different domain (actions, their
                parameters, predicates or static predicates).
        """
        problems = _domain_differences(self.task, task)
        if problems:
            raise ValueError("the learner's domain differs from the task's: " + "; ".join(problems))
        new = ASCALLearner(task)
        src, dst = self._ascal, new._ascal
        for name in ("L_pre", "U_pre", "L_eff", "U_eff"):
            setattr(dst, name, copy.deepcopy(getattr(src, name)))
        dst._demo_count = src._demo_count
        dst.collapsed_actions = set(src.collapsed_actions)
        return new

    # -------------------------------------------------------------- models
    def sound_model(self):
        return self._ascal.sound_model()

    def complete_model(self):
        return self._ascal.complete_model()

    def upper_border(self):
        return self._ascal.upper_border_single()

    def border_model(self, split: bool = False, cap: int | None = None):
        if not split:
            return self._ascal.upper_border_single()
        if cap is None:
            return self._ascal.upper_border_split()
        return self._ascal.upper_border_split(max_completions_per_hp=cap)

    def converged(self) -> bool:
        """True once the sound and complete models coincide for every action
        (the true model is learned)."""
        return bool(self._ascal.converged)

    def version_space_size(self) -> dict:
        """Per action: how many models are still possible (``total``), and
        whether the action is learned (``converged``)."""
        return self._ascal.version_space_size

    def border_signature(self) -> tuple[dict, int]:
        """Cheap change signal for ``M_C`` (see AAAI-27 ``LearnerModule.border_signature``)."""
        fingerprint, total = {}, 0
        u_eff = self._ascal.U_eff
        for name, pre_hyps in self._ascal.U_pre.items():
            eff_hyps = u_eff.get(name, ())
            fingerprint[name] = (
                tuple(sorted(len(h) for h in pre_hyps)),
                tuple(sorted(len(h) for h in eff_hyps)),
            )
            total += len(pre_hyps) + len(eff_hyps)
        return fingerprint, total

    @property
    def ascal(self):
        """The underlying ``ascal.Learner`` (advanced use)."""
        return self._ascal

    def _state_codec(self) -> StateCodec:
        if self._codec is None:
            self._codec = StateCodec(self.task)
        return self._codec


def _domain_differences(a: TaskSignature, b: TaskSignature) -> list[str]:
    """What differs between the domains of two tasks (empty if they match)."""
    def actions(t):
        return {x.name: tuple((p.name, str(p.type)) for p in x.parameters) for x in t.problem.actions}

    def fluents(t):
        return {f.name: tuple((p.name, str(p.type)) for p in f.signature) for f in t.problem.fluents}

    out = []
    if actions(a) != actions(b):
        out.append(f"actions {actions(a)} vs {actions(b)}")
    if fluents(a) != fluents(b):
        out.append(f"predicates {sorted(fluents(a))} vs {sorted(fluents(b))}")
    if a.static_fluents != b.static_fluents:
        out.append(f"static predicates {sorted(a.static_fluents)} vs {sorted(b.static_fluents)}")
    return out


def learner_for(task: TaskSignature, learner: "ASCALLearner | None") -> "ASCALLearner":
    """The learner an algorithm should use for ``task``.

    ``None`` gives a fresh learner; a learner built for ``task`` is used as is
    (and keeps learning); a learner built for another problem of the same
    domain is copied with ``ASCALLearner.for_task``.
    """
    if learner is None:
        return ASCALLearner(task)
    if not isinstance(learner, ASCALLearner):
        raise TypeError(f"learner must be an ASCALLearner, got {type(learner).__name__}")
    return learner if learner.task is task else learner.for_task(task)
