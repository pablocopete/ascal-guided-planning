"""The system the planner interacts with.

The library learns action models by *interacting* with an environment: it asks
"what happens if I do action ``a`` in state ``s``?" and observes the answer. The
environment is the only component that knows the true dynamics.

Two ways to provide one:

- ``PDDLEnvironment``: simulate a PDDL domain whose true model you have
  (benchmarks, experiments, testing).
- Subclass ``Environment`` and implement three methods that call your own
  simulator, robot or software system.

Note: the algorithms may ask for an action in *any* previously observed state
(DH-A* does; DMPV restarts from the initial state). Your environment must be
able to execute an action from a given state, as a simulator can.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from unified_planning.io import PDDLReader
from unified_planning.model import UPState
from unified_planning.shortcuts import SequentialSimulator

from .task import TaskSignature, _fnode_to_atom
from .types import GroundAction


class Environment(ABC):
    """Your system. Implement these three methods.

    States are ``frozenset`` objects of ``Atom``
    (the atoms that are true); actions are
    ``GroundAction``.
    """

    @abstractmethod
    def initial_state(self) -> frozenset:
        """Return the state the task starts in."""

    @abstractmethod
    def is_goal(self, state: frozenset) -> bool:
        """Return whether ``state`` achieves the task's goal."""

    @abstractmethod
    def apply(self, state: frozenset, action: GroundAction) -> frozenset | None:
        """Execute ``action`` in ``state``.

        Return the resulting state, or ``None`` if the action cannot be
        executed there (the library learns from failures too).
        """


class PDDLEnvironment(Environment):
    """Simulates a PDDL domain + problem whose true model is known.

    Example::

        env = PDDLEnvironment("benchmarks/blocks/domain.pddl",
                              "benchmarks/blocks/problems/problem-00.pddl")
        task = env.signature()   # what the learner may see (no dynamics)
    """

    def __init__(self, domain: str | Path, problem: str | Path):
        self.domain_path = Path(domain)
        self.problem_path = Path(problem)
        self._gt = PDDLReader().parse_problem(str(domain), str(problem))
        self._sim = SequentialSimulator(problem=self._gt)
        self._signature: TaskSignature | None = None
        self._codec: StateCodec | None = None

    def signature(self) -> TaskSignature:
        """The task signature (vocabulary, initial state, goal, static fluents)."""
        if self._signature is None:
            self._signature = TaskSignature.from_up_problem(self._gt)
        return self._signature

    # ------------------------------------------------- user-facing (atom) API
    def initial_state(self) -> frozenset:
        return self._state_codec().to_atoms(self.up_initial_state())

    def is_goal(self, state: frozenset) -> bool:
        return self.up_is_goal(self._state_codec().to_up(state))

    def apply(self, state: frozenset, action: GroundAction) -> frozenset | None:
        codec = self._state_codec()
        params = codec.objects(action.args)
        _, _, _, post, _ = self.up_probe(codec.to_up(state), action.name, params)
        return None if post is None else codec.to_atoms(post)

    # ------------------------------------------- internal (Unified Planning) API
    # Used by the algorithms. Same behaviour as the AAAI-27 ``Simulator`` class.
    def up_initial_state(self):
        return self._sim.get_initial_state()

    def up_is_goal(self, up_state) -> bool:
        return self._sim.is_goal(up_state)

    def up_probe(self, up_state, action_name: str, params):
        """Return ``(pre, action_name, params, post_or_None, true_action)``."""
        true_action = self._gt.action(action_name)
        if self._sim.is_applicable(up_state, true_action, params):
            post = self._sim.apply(up_state, true_action, params)
            return up_state, action_name, params, post, true_action
        return up_state, action_name, params, None, true_action

    @property
    def ground_truth(self):
        """The true UP problem. For evaluation only; never give it to a learner."""
        return self._gt

    def _state_codec(self) -> "StateCodec":
        if self._codec is None:
            self._codec = StateCodec(self.signature())
        return self._codec


class StateCodec:
    """Converts between atom sets and Unified Planning states for one task."""

    def __init__(self, task: TaskSignature):
        self.task = task
        problem = task.problem
        em = problem.environment.expression_manager
        self._true, self._false = em.TRUE(), em.FALSE()
        self._atom_to_fnode = {_fnode_to_atom(f): f for f in task.ground_fluents}
        self._problem = problem

    def to_atoms(self, up_state) -> frozenset:
        return frozenset(
            atom for atom, f in self._atom_to_fnode.items()
            if up_state.get_value(f).is_true()
        )

    def to_up(self, atoms: frozenset) -> UPState:
        unknown = set(atoms) - self._atom_to_fnode.keys()
        if unknown:
            raise ValueError(f"atoms not in the task vocabulary: {sorted(map(str, unknown))}")
        values = {
            f: (self._true if atom in atoms else self._false)
            for atom, f in self._atom_to_fnode.items()
        }
        return UPState(values, self._problem)

    def objects(self, names) -> tuple:
        em = self._problem.environment.expression_manager
        return tuple(em.ObjectExp(self._problem.object(n)) for n in names)


class UPEnvironmentAdapter:
    """Gives a user ``Environment`` the internal UP API the algorithms use."""

    def __init__(self, env: Environment, task: TaskSignature):
        self.env = env
        self.task = task
        self.codec = StateCodec(task)

    def up_initial_state(self):
        return self.codec.to_up(self.env.initial_state())

    def up_is_goal(self, up_state) -> bool:
        return self.env.is_goal(self.codec.to_atoms(up_state))

    def up_probe(self, up_state, action_name: str, params):
        action = GroundAction(action_name, tuple(str(p) for p in params))
        post = self.env.apply(self.codec.to_atoms(up_state), action)
        post_up = None if post is None else self.codec.to_up(post)
        return up_state, action_name, params, post_up, self.task.problem.action(action_name)


def as_up_environment(env: Environment, task: TaskSignature):
    """Return an object with the internal UP API for ``env``.

    A ``PDDLEnvironment`` is used directly (no conversion, identical
    behaviour to the AAAI-27 code); any other environment is wrapped.
    """
    if isinstance(env, PDDLEnvironment):
        return env
    return UPEnvironmentAdapter(env, task)
