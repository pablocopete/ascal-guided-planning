"""Reading and writing plans and learned models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .types import GroundAction


def plan_to_text(plan: Iterable[GroundAction]) -> str:
    """A plan in PDDL plan format: one ``(name arg1 arg2)`` per line."""
    return "".join(f"({' '.join((a.name, *a.args))})\n" for a in plan)


def write_plan(plan: Iterable[GroundAction], path: str | Path) -> None:
    """Write a plan in PDDL plan format (see ``plan_to_text``)."""
    Path(path).write_text(plan_to_text(plan), encoding="utf-8")


def read_plan(path: str | Path) -> list[GroundAction]:
    """Read a plan in PDDL plan format (``;`` comments and blank lines ignored)."""
    plan = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split(";", 1)[0].strip()
        if line:
            name, *args = line.strip("()").split()
            plan.append(GroundAction(name, tuple(args)))
    return plan


def write_domain(model, path: str | Path) -> None:
    """Write a learned model (a Unified Planning problem) as a PDDL domain file."""
    from unified_planning.io import PDDLWriter
    PDDLWriter(model).write_domain(str(path))
