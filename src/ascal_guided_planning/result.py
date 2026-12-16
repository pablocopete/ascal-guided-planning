"""What an algorithm returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import GroundAction


@dataclass
class Result:
    """Outcome of one run of an algorithm on one task.

    Attributes:
        solved: A plan valid in the environment was found.
        plan: That plan, as a list of ground actions (``None`` if not solved).
        cost: Plan cost (number of actions in AAAI-27 tasks).
        optimal: The plan is proved optimal (optimal presets only).
        proved_unsolvable: The task is proved to have no solution.
        stop_reason: Why the run ended. DH-A*: ``"goal"``, ``"incumbent_optimal"``
            (frontier exhausted, plan proved optimal), ``"frontier_exhausted"``
            (same, inadmissible heuristic: no proof), ``"empty_frontier"``
            (no plan exists), ``"incumbent"``, ``"timeout"``, ``"max_iterations"``,
            ``"memory_limit"``. DMPV: ``"goal"``, ``"timeout"``,
            ``"max_iterations"``, ``"no_plan_complete"`` (the last tier has no
            plan: no plan exists if that tier is ``"complete"``),
            ``"no_plan_unavailable"`` (the planner gave up without an answer,
            e.g. its own time limit). A run can be
            ``solved`` with ``"timeout"``: a plan was found before the limit.
        interactions: Actions attempted in the environment, including failed
            ones (the AAAI-27 measure). DMPV reuses the answer when an attempt
            repeats the previous one exactly, so the environment may be called
            slightly fewer times.
        failed_interactions: Executed actions that turned out not to be applicable.
        plan_source: Where the plan came from. DMPV: the model it was planned
            in (``"sound"``, ``"border"``, ``"complete"``). DH-A*: ``"search"``
            (every step executed during the search) or ``"sound"`` (ends with a
            plan of the sound model).
        wall_time: Seconds from start to end of the run.
        learner: The learner at the end of the run. Its models are built on
            request: ``sound_model``, ``complete_model``,
            ``learner.upper_border()``; pass it to another run to continue
            learning.
        stats: Algorithm-specific statistics (timings, expansions, iterations, ...).
    """

    solved: bool
    plan: list[GroundAction] | None = None
    cost: float | None = None
    optimal: bool = False
    proved_unsolvable: bool = False
    stop_reason: str = ""
    interactions: int = 0
    failed_interactions: int = 0
    plan_source: str | None = None
    wall_time: float = 0.0
    learner: Any = field(default=None, repr=False)
    stats: dict[str, Any] = field(default_factory=dict, repr=False)

    def summary(self) -> str:
        """One line: outcome, cost, guarantee, interactions, time."""
        if self.solved:
            what = f"solved, cost {self.cost:g}" + (" (optimal)" if self.optimal else "")
        elif self.proved_unsolvable:
            what = "proved unsolvable"
        else:
            what = "not solved"
        return (f"{what}; {self.interactions} interactions "
                f"({self.failed_interactions} failed); {self.wall_time:.1f} s; "
                f"stop: {self.stop_reason}")

    def to_dict(self) -> dict[str, Any]:
        """The outcome as plain JSON-serialisable data (no learner, no stats)."""
        return {
            "solved": self.solved,
            "plan": None if self.plan is None else
                [f"({' '.join((a.name, *a.args))})" for a in self.plan],
            "cost": self.cost,
            "optimal": self.optimal,
            "proved_unsolvable": self.proved_unsolvable,
            "stop_reason": self.stop_reason,
            "interactions": self.interactions,
            "failed_interactions": self.failed_interactions,
            "plan_source": self.plan_source,
            "wall_time": self.wall_time,
        }

    def save_plan(self, path: str | Path) -> None:
        """Write the plan in PDDL plan format, one action per line: ``(stack a b)``."""
        from .io import write_plan
        if self.plan is None:
            raise ValueError("no plan to save (the run did not solve the task)")
        write_plan(self.plan, path)

    def save_model(self, path: str | Path, which: str = "sound") -> None:
        """Write a learned model as a PDDL domain file.

        Args:
            which: ``"sound"`` (``M_S``: only what is certain),
                ``"upper_border"`` (compact optimistic model) or
                ``"complete"`` (``M_C``: every model still possible; can be
                very large).
        """
        from .io import write_domain
        if self.learner is None:
            raise ValueError("this result has no learner")
        models = {"sound": self.learner.sound_model, "complete": self.learner.complete_model,
                  "upper_border": self.learner.upper_border}
        if which not in models:
            raise ValueError(f"which must be one of {sorted(models)}, got {which!r}")
        write_domain(models[which](), path)

    def sound_model(self):
        """Final sound model ``M_S`` (Unified Planning problem)."""
        return None if self.learner is None else self.learner.sound_model()

    def complete_model(self):
        """Final complete model ``M_C`` (Unified Planning problem; can be large)."""
        return None if self.learner is None else self.learner.complete_model()
