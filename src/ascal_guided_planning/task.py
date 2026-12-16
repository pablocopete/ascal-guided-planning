"""What the learner is allowed to know about a task.

A ``TaskSignature`` holds the vocabulary of a planning task (types, objects,
fluents, action names with their parameters), its initial state and goal, and
which fluents are *static* (never changed by any action). It holds **no action
preconditions or effects**: those are exactly what is being learned, and only
the ``Environment`` knows them.
"""

from __future__ import annotations

from functools import cached_property
from itertools import product
from pathlib import Path
from typing import Iterable

from unified_planning.io import PDDLReader
from unified_planning.model import Problem

from .types import Atom


class TaskSignature:
    """Vocabulary, initial state and goal of a task, without action dynamics.

    Build it with ``from_pddl`` (a PDDL domain + problem) or
    ``from_up_problem`` (a Unified Planning problem).

    Attributes:
        problem: Unified Planning problem with every action's preconditions and
            effects removed. Planners use it as the template that learned
            models are written into.
        static_fluents: Names of fluents that no action changes.
    """

    def __init__(self, problem: Problem, static_fluents: Iterable[str] = ()):
        for action in problem.actions:
            if action.preconditions or action.effects:
                raise ValueError(
                    "TaskSignature.problem must not contain action dynamics; "
                    "use TaskSignature.from_up_problem() to strip them."
                )
        names = {f.name for f in problem.fluents}
        static = frozenset(static_fluents)
        unknown = static - names
        if unknown:
            raise ValueError(f"unknown static fluents: {sorted(unknown)}")
        self.problem = problem
        self.static_fluents = static

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_up_problem(
        cls, problem: Problem, static_fluents: Iterable[str] | None = None
    ) -> "TaskSignature":
        """Build a signature from a Unified Planning problem.

        Args:
            problem: Any UP problem. It is cloned; its action preconditions and
                effects are dropped from the clone.
            static_fluents: Names of static fluents. If ``None``, they are
                inferred from the problem's action effects when it has any
                (a fluent no effect mentions is static); a problem whose actions
                have no effects at all (an action *header* file) gets none.
        """
        if static_fluents is None:
            has_dynamics = any(a.effects for a in problem.actions)
            static_fluents = (
                [f.name for f in problem.get_static_fluents()] if has_dynamics else []
            )
        stripped = problem.clone()
        for action in stripped.actions:
            action.clear_preconditions()
            action.clear_effects()
        return cls(stripped, static_fluents)

    @classmethod
    def from_pddl(
        cls,
        domain: str | Path,
        problem: str | Path,
        static_fluents: Iterable[str] | None = None,
    ) -> "TaskSignature":
        """Build a signature from PDDL files.

        The domain may be a full domain (benchmarks: static fluents are then
        inferred from it) or a *header* listing only predicates and action
        parameters (your own system: pass ``static_fluents`` if some predicates
        never change, e.g. a road map).
        """
        up_problem = PDDLReader().parse_problem(str(domain), str(problem))
        return cls.from_up_problem(up_problem, static_fluents)

    @classmethod
    def from_pddl_text(
        cls,
        domain: str,
        problem: str,
        static_fluents: Iterable[str] | None = None,
    ) -> "TaskSignature":
        """Like ``from_pddl``, from PDDL text instead of files."""
        up_problem = PDDLReader().parse_problem_string(domain, problem)
        return cls.from_up_problem(up_problem, static_fluents)

    # ------------------------------------------------------------------ queries
    @property
    def name(self) -> str:
        return self.problem.name

    @property
    def action_names(self) -> list[str]:
        return [a.name for a in self.problem.actions]

    @cached_property
    def ground_fluents(self) -> list:
        """Every ground fluent expression over the task's objects (UP ``FNode``s).

        Same enumeration order as the AAAI-27 code (fluent order × object
        product), which the learner's state encoding depends on.
        """
        result = []
        for fluent in self.problem.fluents:
            sig = fluent.signature
            if not sig:
                result.append(fluent())
            else:
                type_lists = [list(self.problem.objects(p.type)) for p in sig]
                for objs in product(*type_lists):
                    result.append(fluent(*objs))
        return result

    @cached_property
    def initial_state(self) -> frozenset:
        """Atoms true in the initial state."""
        init = self.problem.initial_values
        return frozenset(
            _fnode_to_atom(f) for f in self.ground_fluents
            if init.get(f) is not None and init[f].is_true()
        )

    def __repr__(self) -> str:
        return (
            f"TaskSignature({self.name!r}, actions={self.action_names}, "
            f"objects={len(list(self.problem.all_objects))}, "
            f"static_fluents={sorted(self.static_fluents)})"
        )


def _fnode_to_atom(fnode) -> Atom:
    return Atom(fnode.fluent().name, tuple(str(a) for a in fnode.args))
