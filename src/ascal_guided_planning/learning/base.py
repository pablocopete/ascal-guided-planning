"""The interface every action-model learner implements.

A learner maintains two approximations of the true action model:

- a **sound** model ``M_S``: every transition it allows is truly possible, so a
  plan found in it is guaranteed to work;
- a **complete** model ``M_C``: it allows every truly possible transition, so
  if a plan exists, one exists in it, and its optimal plan costs are lower bounds.

ASCAL (``ASCALLearner``) is the
learner for classical (Boolean) planning. Numeric learners (NASCAL) will
implement the same interface.
"""

from __future__ import annotations

from typing import Iterable, Protocol, runtime_checkable

from ..types import Transition


@runtime_checkable
class Learner(Protocol):
    def update(self, transitions: Iterable[Transition]) -> None:
        """Learn from observed transitions (successful and failed actions)."""

    def sound_model(self):
        """Current sound model ``M_S`` as a Unified Planning problem."""

    def complete_model(self):
        """Current complete model ``M_C`` as a Unified Planning problem."""

    def upper_border(self):
        """A compact model that allows every action wherever the true action may
        be applicable (effects need not be complete). DH-A* uses it as ``M_C``:
        it only needs applicability and a heuristic, since successor states come
        from the environment. A learner may return ``complete_model``."""

    def converged(self) -> bool:
        """True once sound and complete models coincide (the model is learned)."""
