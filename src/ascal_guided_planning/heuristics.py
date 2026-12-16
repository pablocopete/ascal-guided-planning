"""Custom heuristics for DH-A*.

DH-A* orders its search with a heuristic computed on the learned complete model
``M_C``. Built-in heuristics are named by string (``"lmcut"``, ``"hff"``, ...;
see ``ascal_guided_planning.algorithms.dh_astar.HEURISTICS``). To use your
own, subclass ``Heuristic`` and pass an instance as
``DHAStarConfig.heuristic``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Callable

from .types import Atom

if TYPE_CHECKING:
    from unified_planning.model import Problem


class Heuristic(ABC):
    """A DH-A* heuristic, rebuilt every time the learned model ``M_C`` changes.

    Attributes:
        admissible: ``h`` never overestimates the cost to the goal in ``M_C``.
            Only then does DH-A* prune with ``g + h`` and claim optimality.
            Declaring an inadmissible heuristic admissible voids those claims.
        monotone: ``h`` of a state never decreases when ``M_C`` is refined
            (enables a faster frontier update). If unsure, leave ``False``.

    Example (number of goal atoms not yet true; not admissible)::

        class GoalCount(Heuristic):
            def build(self, model):
                goal = goal_atoms(model)
                return lambda state: len(goal - state)
    """

    admissible: bool = False
    monotone: bool = False

    @abstractmethod
    def build(self, model: Problem) -> Callable[[frozenset], float]:
        """Prepare the heuristic for the current ``M_C``.

        Args:
            model: The task with ``M_C``'s actions: a Unified Planning
                ``Problem`` with the task's objects, initial state and goal.

        Returns:
            A function from a state (``frozenset`` of
            ``Atom``) to its estimated cost
            to the goal. Return ``math.inf`` only when the goal is certainly
            unreachable from the state in ``model``: such states are never
            expanded, and DH-A* reports the task unsolvable when nothing else
            is left.
        """

    def __repr__(self) -> str:
        return type(self).__name__ + "()"


def goal_atoms(model: Problem) -> frozenset:
    """The atoms of a conjunctive goal of a Unified Planning problem."""
    atoms = set()
    for goal in model.goals:
        for g in (goal.args if goal.is_and() else (goal,)):
            if not g.is_fluent_exp():
                raise ValueError(f"goal_atoms supports conjunctions of atoms, got {g}")
            atoms.add(Atom(g.fluent().name, tuple(a.object().name for a in g.args)))
    return frozenset(atoms)
