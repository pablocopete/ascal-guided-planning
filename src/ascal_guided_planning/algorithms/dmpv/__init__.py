"""DMPV: plan in the learned models, validate in the environment, repeat.

Each iteration exports the learned models, asks an off-the-shelf planner for a
plan in them (a *cascade* of tiers: the sound model first, then more permissive
models), executes the plan in the environment, and learns from what happened.

- In the **sound** tier, a plan is guaranteed to work.
- In the **border** and **complete** tiers, a plan is optimistic: executing it
  either reaches the goal or reveals where the model was wrong.

Optimal mode (``terminate_on="hybrid-optimal"``): DMPV explores with a fast
planner until it reaches the goal once, then switches to an optimal planner
(A* with LM-cut, falling back to h^max if LM-cut refuses the model) on the
complete model; a plan from that stage that reaches the goal is optimal. If the
time runs out before that, the plan found while exploring is returned
(``solved=True``, ``optimal=False``). Note: the AAAI-27 coverage of DMPV-opt
counts only certified runs, i.e. ``optimal=True``.

Example::

    from ascal_guided_planning import PDDLEnvironment, DMPV

    env = PDDLEnvironment("domain.pddl", "problem.pddl")
    result = DMPV.satisficing().solve(env.signature(), env, time_limit=600)
"""

from __future__ import annotations

import dataclasses
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from ...environment import Environment, as_up_environment
from ...learning import ASCALLearner
from ...learning.ascal import learner_for
from ...result import Result
from ...task import TaskSignature
from ...types import GroundAction
from . import _core

TIERS = tuple(_core.TIERS)
PLANNER_PRESETS = tuple(_core.FD_MODES)


@dataclass(frozen=True)
class DMPVExperimental:
    """Options never used in the AAAI-27 experiments. Enabling one warns.

    Attributes:
        carry_state: Continue each iteration from the last state reached
            instead of restarting from the initial state (useful for systems
            that cannot be reset). The returned plan is then only the last
            segment, not a full plan from the initial state.
        ms_suffix: After each optimistic rollout, try to finish with a
            sound-model plan from the last state reached.
        parallel: Plan in the sound and border tiers at the same time and
            execute every plan found.
    """

    carry_state: bool = False
    ms_suffix: bool = False
    parallel: bool = False

    def enabled(self) -> list[str]:
        return [f.name for f in dataclasses.fields(self) if getattr(self, f.name)]


@dataclass(frozen=True)
class DMPVConfig:
    """Configuration of DMPV. Defaults equal the satisficing preset (DMPV-sat).

    Attributes:
        tiers: Models to plan in, tried in this order each iteration:
            ``"sound"``, ``"border"``, ``"complete"``.
        terminate_on: ``"first-goal"`` (stop at the first plan that reaches the
            goal) or ``"hybrid-optimal"`` (then certify optimality with A* and
            LM-cut on the complete model; see ``DMPV.optimal``).
        planner: Fast Downward preset for the tiers: one of
            ``PLANNER_PRESETS`` (``"lama-first"``, ``"lama"``, ``"hff"``,
            ``"fdss-2023"``, ``"lmcut"``, ``"bjolp"``, ...).
        planner_alias: A raw Fast Downward alias instead of a preset (advanced).
        planner_search: A raw Fast Downward search string, e.g.
            ``"astar(lmcut())"`` (advanced; no spaces).
        planner_time_limit: Per-call search time limit, e.g. ``"30s"``.
        planner_engine: Plan in the tiers with another installed Unified
            Planning engine instead of the Fast Downward presets, e.g.
            ``"fast-downward-opt"``. Learned models use negative and equality
            preconditions, so the engine must support them (pyperplan does
            not). The Fast Downward options above must then be left unset. The
            certification stage of ``"hybrid-optimal"`` still uses Fast
            Downward (A* with LM-cut).
        planner_engine_params: Parameters passed to that engine.
        certify_time_limit: Per-call search time limit for the certification
            stage of ``"hybrid-optimal"``, e.g. ``"900s"`` (``None`` = no limit).
        border_export: How the border tier is exported: ``"single"`` (the
            compact upper border, as in AAAI-27) or ``"split"`` (splits
            ambiguous effects; can be very large).
        border_cap: Size cap for ``"split"``.
        max_iterations: Maximum number of plan–execute–learn iterations.
        track_version_space: Record how the learner's version space shrinks.
        post_run_checks: After the run, replay the returned plan from the
            initial state to double-check it, and run a plan of the final
            sound model once (a diagnostic line in the log). Both execute
            extra actions in the environment that are not counted in
            ``Result.interactions``. Turn off when actions are expensive.
        experimental: See ``DMPVExperimental``.
    """

    tiers: tuple[str, ...] = ("sound", "border", "complete")
    terminate_on: str = "first-goal"
    planner: str = "lama-first"
    planner_alias: str | None = None
    planner_search: str | None = None
    planner_time_limit: str | None = None
    planner_engine: str | None = None
    planner_engine_params: dict | None = None
    certify_time_limit: str | None = None
    border_export: str = "single"
    border_cap: int | None = None
    max_iterations: int = 500
    track_version_space: bool = False
    post_run_checks: bool = True
    experimental: DMPVExperimental = field(default_factory=DMPVExperimental)

    def __post_init__(self):
        bad = [t for t in self.tiers if t not in TIERS]
        if bad or not self.tiers:
            raise ValueError(f"tiers must be a non-empty subset of {TIERS}, got {self.tiers}")
        if self.terminate_on not in ("first-goal", "hybrid-optimal"):
            raise ValueError("terminate_on must be 'first-goal' or 'hybrid-optimal', "
                             f"got {self.terminate_on!r}")
        if self.terminate_on == "hybrid-optimal" and "complete" not in self.tiers:
            raise ValueError("terminate_on='hybrid-optimal' needs 'complete' in tiers")
        if self.terminate_on == "hybrid-optimal" and self.experimental.parallel:
            raise ValueError("terminate_on='hybrid-optimal' does not support experimental.parallel")
        if self.planner not in PLANNER_PRESETS:
            raise ValueError(f"planner must be one of {PLANNER_PRESETS}, got {self.planner!r}")
        if self.planner_engine is not None and (
                self.planner_alias or self.planner_search or self.planner_time_limit):
            raise ValueError("planner_alias, planner_search and planner_time_limit are Fast "
                             "Downward options; with planner_engine use planner_engine_params")
        if self.planner_engine_params is not None and self.planner_engine is None:
            raise ValueError("planner_engine_params needs planner_engine")
        if self.planner_search is not None and " " in self.planner_search:
            raise ValueError("planner_search must not contain spaces")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if self.border_export not in ("single", "split"):
            raise ValueError("border_export must be 'single' or 'split'")


class DMPV:
    """DMPV: plan in the learned models, execute the plan, learn, repeat.

    Each iteration plans in a cascade of models (the sound model first, then
    more permissive ones), executes the plan from the initial state and learns
    from every step. A plan from the sound model always works; a plan from the
    others either works or shows where the model was wrong.

    Create it from a preset (``DMPV.satisficing()``, ``DMPV.optimal()``),
    optionally with overrides, or from a ``DMPVConfig``::

        result = DMPV.satisficing(planner="lama").solve(task, env, time_limit=600)
    """

    def __init__(self, config: DMPVConfig | None = None, **options):
        config = config or DMPVConfig()
        self.config = dataclasses.replace(config, **options) if options else config

    @classmethod
    def satisficing(cls, **options) -> "DMPV":
        """DMPV-sat (AAAI-27): tiers sound → border → complete, LAMA, first goal."""
        return cls(DMPVConfig(), **options)

    @classmethod
    def optimal(cls, **options) -> "DMPV":
        """DMPV-opt (AAAI-27): tiers border → complete, h_FF exploration, then LM-cut certification."""
        return cls(DMPVConfig(tiers=("border", "complete"), terminate_on="hybrid-optimal",
                              planner="hff"), **options)

    def solve(
        self,
        task: TaskSignature,
        env: Environment,
        learner: ASCALLearner | None = None,
        *,
        time_limit: float | None = None,
        log_file: str | Path | None = None,
        verbose: bool = False,
    ) -> Result:
        """Run DMPV on ``task``, interacting with ``env``.

        Args:
            task: What the learner may know (see ``TaskSignature``).
            env: The system to interact with.
            learner: Start from what an existing learner already knows. A
                learner built for this ``task`` keeps learning in place; one
                built for another problem of the same domain is copied first
                (``ASCALLearner.for_task``). ``Result.learner`` is the
                learner that was used. A fresh learner by default.
            time_limit: Wall-clock limit in seconds (``None`` = no limit). It
                is checked between iterations, so one long planner call can
                overrun it; bound each call with ``planner_time_limit`` and
                ``certify_time_limit`` if that matters.
            log_file: Also write the run log (AAAI-27 format) to this file,
                plus ``<log>.plan`` (the plan, one action per line),
                ``<log>.feasible.plan`` (optimal mode, plan not yet certified)
                and, with ``track_version_space``, ``<log>.vshist.jsonl``.
            verbose: Print the log to the console while running.
        """
        c = self.config
        exp = c.experimental.enabled()
        if exp:
            warnings.warn(f"DMPV experimental options enabled: {exp} "
                          "(not validated in the AAAI-27 experiments)", stacklevel=2)
        args = _core.build_arg_parser(interaction_mode="cascade").parse_args([])
        args.tiers = ",".join(c.tiers)
        args.terminate_on = c.terminate_on
        args.fd_mode = c.planner
        args.fd_alias = c.planner_alias
        args.fd_search_config = c.planner_search
        args.fd_search_time_limit = c.planner_time_limit
        args.planner_engine = c.planner_engine
        args.planner_engine_params = c.planner_engine_params
        if c.planner_engine is not None:
            _check_engine(c.planner_engine, task)
        args.fd_mode_certify = "lmcut"  # logged only; certification is fixed (see module doc)
        args.certify_search_time_limit = c.certify_time_limit
        args.border_export = c.border_export
        args.border_cap = c.border_cap
        args.max_outer = c.max_iterations
        args.time_limit = time_limit if time_limit is not None else float("inf")
        args.track_version_space = c.track_version_space
        args.carry_state = c.experimental.carry_state
        args.ms_suffix = c.experimental.ms_suffix
        args.post_run_checks = c.post_run_checks
        mode = "parallel" if c.experimental.parallel else "cascade"

        log_path = Path(log_file).expanduser().resolve() if log_file is not None else None
        header = None
        if log_path is not None:
            from ... import __version__
            header = [f"# library: ascal-guided-planning {__version__} DMPV",
                      "# config: " + json.dumps(dataclasses.asdict(c), sort_keys=True, default=repr)]
        up_env = as_up_environment(env, task)
        t0 = time.perf_counter()
        raw = _core.run_dmpv(
            args, task, up_env, interaction_mode=mode, console=verbose,
            log_file_path=log_path, header_lines=header,
            learner=learner_for(task, learner),
        )
        wall = time.perf_counter() - t0
        # hybrid-optimal stopped before certifying: fall back to the plan that
        # already reached the goal while exploring (as the AAAI-27 collector does).
        feasible_valid = None
        if (raw["winning_plan"] is None and raw.get("feasible_plan") is not None
                and not c.experimental.carry_state):
            feasible_valid = True
            if c.post_run_checks:
                feasible_valid = _core.replay_validate_plan(
                    raw["feasible_plan"], task.problem, up_env)[0]
        return _to_result(raw, c, wall, feasible_valid)


def _to_actions(plan) -> list[GroundAction]:
    return [GroundAction(ai.action.name.split("_version")[0],
                         tuple(str(p) for p in ai.actual_parameters))
            for ai in plan.actions]


def _to_result(raw: dict, config: DMPVConfig, wall: float,
               feasible_valid: bool | None = None) -> Result:
    plan = raw["winning_plan"]
    plan_source = raw["plan_source"]
    # valid is None when the replay was skipped (post_run_checks off, or a
    # carry_state plan); the rollout that ended the run already reached the goal.
    validation = _last_json(raw["log_lines"], "[plan_validation] ") or {}
    solved = raw["stop_reason"] == "goal" and plan is not None and \
        validation.get("valid") is not False
    # In hybrid-optimal mode the run only stops with "goal" in the
    # certification stage (optimal planner on the complete model).
    optimal = solved and config.terminate_on == "hybrid-optimal"
    if not solved and feasible_valid:
        plan, plan_source, solved = raw["feasible_plan"], raw.get("feasible_plan_source"), True
    actions = _to_actions(plan) if (plan is not None and solved) else None
    return Result(
        solved=solved,
        plan=actions,
        cost=None if actions is None else len(actions),
        optimal=optimal,
        # The core reports no_plan_complete when the *last* tier proves there
        # is no plan; only the complete model makes that a proof (Prop. 2).
        proved_unsolvable=(raw["stop_reason"] == "no_plan_complete"
                           and config.tiers[-1] == "complete"),
        stop_reason=raw["stop_reason"] or "",
        interactions=raw["interactions"],
        failed_interactions=_failed(raw["log_lines"]),
        plan_source=plan_source if solved else None,
        wall_time=wall,
        learner=raw["learner"],
        stats={"iterations": raw["iterations"], "log": raw["log_lines"], "raw": raw},
    )


def _last_json(lines, prefix):
    for line in reversed(lines):
        if line.startswith(prefix):
            try:
                return json.loads(line[len(prefix):])
            except ValueError:
                return None
    return None


def _failed(lines) -> int:
    v = _last_json(lines, "[demos_processed] ")
    return int(v.get("negative_total", 0)) if isinstance(v, dict) else 0


def _check_engine(name: str, task: TaskSignature) -> None:
    """Fail early, with a clear message, if ``name`` cannot plan in learned models."""
    from unified_planning.shortcuts import get_environment
    factory = get_environment().factory
    installed = sorted(e for e in factory.engines)
    if name not in installed:
        raise ValueError(f"planner_engine {name!r} is not an installed Unified Planning "
                         f"engine; installed: {installed}")
    # Learned models use negative and equality preconditions; their initial
    # state is filled in before planning (so UNDEFINED_INITIAL_* is irrelevant).
    kind = ASCALLearner(task).upper_border().kind
    supported = factory.engine(name).supported_kind().features
    missing = sorted(f for f in kind.features
                     if f not in supported and not f.startswith("UNDEFINED_INITIAL"))
    if missing:
        raise ValueError(f"planner_engine {name!r} does not support features the learned "
                         f"models use: {missing}")
