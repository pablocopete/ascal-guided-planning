"""One-call entry point for PDDL tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .algorithms import DHAStar, DMPV
from .environment import PDDLEnvironment
from .learning import ASCALLearner
from .result import Result

#: Algorithm names accepted by ``solve`` and the command line.
ALGORITHMS = {"dmpv": DMPV, "dh-astar": DHAStar}
#: Preset names accepted by ``solve`` and the command line.
PRESETS = ("satisficing", "optimal")


def make_algorithm(algorithm: str = "dmpv", preset: str = "satisficing",
                   **options: Any) -> DMPV | DHAStar:
    """Build an algorithm from its name and preset, e.g. ``("dh-astar", "optimal")``.

    ``options`` override fields of the preset's configuration
    (``DMPVConfig`` or
    ``DHAStarConfig``).
    """
    key = algorithm.lower().replace("_", "-").replace("*", "star")
    if key == "dhastar":
        key = "dh-astar"
    if key not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {sorted(ALGORITHMS)}, got {algorithm!r}")
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}, got {preset!r}")
    return getattr(ALGORITHMS[key], preset)(**options)


def solve(
    domain: str | Path,
    problem: str | Path,
    algorithm: str = "dmpv",
    preset: str = "satisficing",
    *,
    time_limit: float | None = None,
    learner: ASCALLearner | None = None,
    log_file: str | Path | None = None,
    verbose: bool = False,
    **options: Any,
) -> Result:
    """Learn and plan on a PDDL task whose true model simulates the environment.

    The algorithm never reads the domain's preconditions and effects: it only
    sees the task's vocabulary, initial state and goal, and learns the action
    model by executing actions in a simulator built from the domain file.

    Args:
        domain: PDDL domain file (the true model, used only by the simulator).
        problem: PDDL problem file.
        algorithm: ``"dmpv"`` or ``"dh-astar"``.
        preset: ``"satisficing"`` or ``"optimal"``.
        time_limit: Wall-clock limit in seconds (``None`` = no limit).
        learner: Start from an earlier run's learner (``result.learner``),
            possibly from another problem of the same domain.
        log_file: Also write a detailed run log to this file.
        verbose: Print progress.
        **options: Configuration overrides, e.g. ``heuristic="hff"``.

    Example::

        result = solve("domain.pddl", "problem.pddl", "dh-astar", "optimal",
                       time_limit=600)
        print(result.summary())
    """
    algo = make_algorithm(algorithm, preset, **options)
    env = PDDLEnvironment(domain, problem)
    return algo.solve(env.signature(), env, learner, time_limit=time_limit,
                      log_file=log_file, verbose=verbose)
