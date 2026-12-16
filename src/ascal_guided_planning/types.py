"""Plain Python types used at the boundary between the library and your system.

States are sets of true ground atoms, actions are a name plus object names. These
types deliberately avoid Unified Planning objects so that connecting your own
system (see ``Environment``) needs no
planning-library knowledge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple


class Atom(NamedTuple):
    """A ground atom such as ``on(a, b)``: a predicate applied to object names."""

    predicate: str
    args: tuple[str, ...] = ()

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(self.args)})" if self.args else self.predicate

    @classmethod
    def parse(cls, text: str) -> "Atom":
        """Parse ``"on(a, b)"``, ``"on a b"`` or ``"arm_empty"`` into an ``Atom``."""
        text = text.strip()
        if "(" in text:
            name, _, rest = text.partition("(")
            args = [a.strip() for a in rest.rstrip(")").split(",") if a.strip()]
        else:
            name, *args = text.split()
        return cls(name.strip(), tuple(args))


class GroundAction(NamedTuple):
    """An action applied to concrete objects, such as ``stack(a, b)``."""

    name: str
    args: tuple[str, ...] = ()

    def __str__(self) -> str:
        return f"{self.name}({', '.join(self.args)})"


State = frozenset  # frozenset[Atom]: the atoms that are true; every other atom is false.
"""A state is the ``frozenset`` of atoms that hold (closed-world assumption)."""


@dataclass(frozen=True)
class Transition:
    """One interaction with the environment.

    ``post`` is the resulting state, or ``None`` when the action was not
    applicable in ``pre`` (a *negative* demonstration).
    """

    pre: frozenset
    action: GroundAction
    post: frozenset | None

    @property
    def succeeded(self) -> bool:
        return self.post is not None
