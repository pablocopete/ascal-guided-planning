"""DH-A*: model-guided search over states validated in the environment.

DH-A* runs a best-first search directly on the states it has actually reached in
the environment. The learned *complete* model ``M_C`` tells it which actions are
worth trying in a state and provides the heuristic; the learned *sound* model
``M_S`` is used in parallel to find plans to the goal early (suffix planning).

Guarantees (with an admissible heuristic and ``weight=1``): the returned plan is
optimal, and an exhausted frontier proves the task unsolvable.

Example::

    from ascal_guided_planning import PDDLEnvironment, DHAStar

    env = PDDLEnvironment("domain.pddl", "problem.pddl")
    result = DHAStar.optimal().solve(env.signature(), env, time_limit=600)
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ...environment import Environment, as_up_environment
from ...learning import ASCALLearner
from ...learning.ascal import learner_for
from ...result import Result
from ...task import TaskSignature
from ...heuristics import Heuristic
from ...types import GroundAction
from . import _core

#: Heuristics for which ``g + h`` is a valid lower bound (optimality and pruning).
ADMISSIBLE_HEURISTICS = frozenset(_core._ADMISSIBLE_HEURISTICS)
#: Heuristic names accepted by ``DHAStarConfig.heuristic``.
HEURISTICS = tuple(sorted(_core.HEURISTICS))


@dataclass(frozen=True)
class DHAStarConfig:
    """Configuration of DH-A*. Defaults equal the optimal preset (DH-A*-opt).

    Attributes:
        heuristic: Heuristic computed on ``M_C``: a name from
            ``HEURISTICS`` (``"lmcut"``, ``"hmax"`` and ``"blind"`` are
            admissible; ``"hff"``, ``"hadd"``, ``"hsa"`` and ``"landmark"`` are not), or
            your own ``Heuristic``.
        weight: Weighted-A* factor ``w`` in ``f = g + w·h`` (1 = A*).
        use_g_cost: Include the path cost ``g``; ``False`` gives greedy
            best-first search on ``h`` alone.
        prune_by_incumbent: Prune states whose ``g + h`` cannot beat the best
            plan found. ``None`` (default) enables it exactly when the heuristic
            is admissible, as in the paper.
        suffix_planning: Plan with the sound model ``M_S`` in parallel to
            publish valid plans early.
        sound_planner: Planner for suffix planning. Only ``"fast-downward"``
            is supported (the suffix searches use Fast Downward search
            strings).
        suffix_fail_backoff: After this many consecutive failed suffix attempts,
            wait for ``M_S`` to change before trying again.
        suffix_satisficing_until_incumbent: Use a satisficing suffix planner
            until the first plan is found, then an optimal one.
        suffix_satisficing_bound: Plan-length cap for those satisficing calls.
        monotone_heuristic: Whether ``h`` only grows as ``M_C`` is refined
            (enables a faster frontier update). ``None`` = known from the heuristic.
        max_iterations: Stop after this many expansions (0 = no limit).
        track_version_space: Record how the learner's version space shrinks over
            time (slower; for analysis).
        post_run_checks: After the run, replay the returned plan from the
            initial state to double-check it. This executes extra actions in
            the environment that are not counted in ``Result.interactions``.
            Turn off when actions are expensive.
    """

    heuristic: str | Heuristic = "lmcut"
    weight: float = 1.0
    use_g_cost: bool = True
    prune_by_incumbent: bool | None = None
    suffix_planning: bool = True
    sound_planner: str = "fast-downward"
    suffix_fail_backoff: int = 3
    suffix_satisficing_until_incumbent: bool = True
    suffix_satisficing_bound: int = 15
    monotone_heuristic: bool | None = None
    max_iterations: int = 0
    track_version_space: bool = False
    post_run_checks: bool = True

    def __post_init__(self):
        if isinstance(self.heuristic, str):
            if self.heuristic not in HEURISTICS:
                raise ValueError(f"heuristic must be one of {HEURISTICS} or a Heuristic "
                                 f"object, got {self.heuristic!r}")
        elif not callable(getattr(self.heuristic, "build", None)):
            raise TypeError("heuristic must be a name or an object with a build(model) "
                            "method (see ascal_guided_planning.heuristics.Heuristic)")
        if self.sound_planner != "fast-downward":
            raise ValueError("sound_planner: only 'fast-downward' is supported")
        if self.weight < 1.0:
            raise ValueError("weight must be >= 1")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be >= 0")
        if self.suffix_satisficing_bound < 1 or self.suffix_fail_backoff < 1:
            raise ValueError("suffix_satisficing_bound and suffix_fail_backoff must be >= 1")

    @property
    def admissible(self) -> bool:
        return _core._is_admissible(self.heuristic)

    def resolved_prune(self) -> bool:
        return self.admissible if self.prune_by_incumbent is None else self.prune_by_incumbent


class DHAStar:
    """DH-A*: A* search over states reached in the environment, guided by the
    learned complete model.

    The complete model ``M_C`` decides which actions are worth trying in a
    state and provides the heuristic, which is rebuilt as ``M_C`` is learned;
    the sound model ``M_S`` is used in parallel to publish valid plans early.
    With an admissible heuristic and ``weight=1`` the returned plan is optimal.

    Create it from a preset (``DHAStar.optimal()``, ``DHAStar.satisficing()``),
    optionally with overrides, or from a ``DHAStarConfig``::

        result = DHAStar.optimal(heuristic="hmax").solve(task, env, time_limit=600)
    """

    def __init__(self, config: DHAStarConfig | None = None, **options):
        config = config or DHAStarConfig()
        self.config = dataclasses.replace(config, **options) if options else config

    @classmethod
    def optimal(cls, **options) -> "DHAStar":
        """DH-A*-opt (AAAI-27): A* with LM-cut, incumbent pruning, suffix planning."""
        return cls(DHAStarConfig(heuristic="lmcut", weight=1.0, use_g_cost=True), **options)

    @classmethod
    def satisficing(cls, **options) -> "DHAStar":
        """DH-A*-sat (AAAI-27): greedy best-first on h_FF, suffix planning."""
        return cls(DHAStarConfig(heuristic="hff", weight=1.0, use_g_cost=False), **options)

    def solve(
        self,
        task: TaskSignature,
        env: Environment,
        learner: ASCALLearner | None = None,
        *,
        time_limit: float | None = None,
        verbose: bool = False,
        trace_callback: Callable[[dict], None] | None = None,
        log_file: str | Path | None = None,
    ) -> Result:
        """Run DH-A* on ``task``, interacting with ``env``.

        Args:
            task: What the learner may know (see ``TaskSignature``).
            env: The system to interact with.
            learner: Start from what an existing learner already knows. A
                learner built for this ``task`` keeps learning in place; one
                built for another problem of the same domain is copied first
                (``ASCALLearner.for_task``). ``Result.learner`` is the
                learner that was used. A fresh learner by default.
            time_limit: Wall-clock limit in seconds (``None`` = no limit).
            verbose: Print progress.
            trace_callback: Called with one dict per expansion (advanced).
            log_file: Also write the run log (AAAI-27 format) to this file,
                plus ``<log>.plan.json`` and, with ``track_version_space``,
                ``<log>.vshist.jsonl``.
        """
        c = self.config
        learner = learner_for(task, learner)
        log = _Aaai27Log(log_file, c, task) if log_file is not None else None
        try:
            raw = self._run(task, env, learner, time_limit, verbose, trace_callback)
        except BaseException as exc:
            if log is not None:
                log.error(exc)
            raise
        if log is not None:
            log.finish(raw)
        return _to_result(raw, c, learner)

    def _run(self, task, env, learner, time_limit, verbose, trace_callback):
        c = self.config
        return _core.run_model_guided(
            task,
            as_up_environment(env, task),
            learner,
            heuristic=c.heuristic,
            weight=c.weight,
            monotone_heuristic=c.monotone_heuristic,
            prune_by_incumbent=c.resolved_prune(),
            use_g_cost=c.use_g_cost,
            suffix_planning=c.suffix_planning,
            max_iterations=c.max_iterations,
            max_wall_sec=time_limit,
            sound_planner_name=c.sound_planner,
            suffix_fail_backoff=c.suffix_fail_backoff,
            suffix_satisficing_until_incumbent=c.suffix_satisficing_until_incumbent,
            suffix_satisficing_bound=c.suffix_satisficing_bound,
            verbose=verbose,
            trace_callback=trace_callback,
            track_version_space=c.track_version_space,
            post_run_checks=c.post_run_checks,
        )


def _to_result(raw: dict, config: DHAStarConfig, learner: ASCALLearner) -> Result:
    replay = raw.get("gt_replay") or {}
    # Without post_run_checks the replay is skipped: every step of a DH-A*
    # plan was already executed in the environment or comes from M_S (sound).
    checked = config.post_run_checks
    solved = raw["outcome"] == "SOLVED" and raw.get("plan") is not None and (
        not checked or bool(replay.get("executable") and replay.get("goal_reached")))
    stop = raw["stop_reason"]
    # "incumbent_optimal" is only reported with an admissible heuristic: the
    # frontier ran out under the g + h bound, which proves optimality at any
    # weight. Reaching the goal first proves it only for A* (w = 1, g used).
    optimal = solved and (stop == "incumbent_optimal" or (
        stop == "goal" and config.admissible and config.weight == 1.0 and config.use_g_cost))
    plan = raw.get("plan")
    history = raw.get("incumbent_history") or []
    source = history[-1].get("source") if history else None
    stats = dict(raw["stats"])
    stats.update(
        expansions=raw["expansions"],
        incumbents_published=raw["incumbents_published"],
        suffix=raw["suffix_stats"],
        timing=raw["timing"],
        incumbent_history=history,
        lower_bound_history=raw["lower_bound_history"],
        version_space_history=raw["version_space_history"],
        raw=raw,
    )
    return Result(
        solved=solved,
        plan=None if plan is None else [GroundAction(s["action"], tuple(s["params"])) for s in plan],
        cost=raw["plan_cost"],
        optimal=optimal,
        proved_unsolvable=stop == "empty_frontier",
        stop_reason=stop,
        interactions=stats["simulator_probes"],
        failed_interactions=stats["demos_negative"],
        plan_source={"gt_search": "search", "ms_suffix": "sound"}.get(source, source),
        wall_time=raw["wall_time_sec"],
        learner=learner,
        stats=stats,
    )


class _Aaai27Log:
    """Writes the log format of the AAAI-27 driver (``loop_mono_weighted.py``),
    which the AAAI-27 figure scripts read."""

    def __init__(self, path, config: DHAStarConfig, task: TaskSignature):
        from ... import __version__
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.task = task
        self.fp = open(self.path, "w", encoding="utf-8", buffering=1)
        self.emit(f"# library: ascal-guided-planning {__version__} DHAStar")
        self.emit(f"# start_utc: {_utc()}")
        self.emit("# config: " + _config_json(config))
        self.emit(f"method: model_guided_wa heuristic={config.heuristic} "
                  f"weight={config.weight} prune_by_incumbent={config.resolved_prune()} "
                  f"greedy={not config.use_g_cost} suffix_planning={config.suffix_planning} "
                  f"max_iterations={config.max_iterations}")
        self.emit(f"Loaded: {task.name}")

    def emit(self, line: str = "") -> None:
        self.fp.write(line + "\n")

    def _close(self) -> None:
        self.emit(f"# end_utc: {_utc()}")
        self.fp.close()

    def error(self, exc: BaseException) -> None:
        self.emit("")
        if isinstance(exc, MemoryError):
            self.emit("[model_guided] " + json.dumps({
                "expansions": None, "goal_reached": False, "incumbents_published": None,
                "outcome": "ABORT_MEMORY", "plan_cost": None, "stop_reason": "memory_limit",
                "wall_time_sec": None}, sort_keys=True))
            self.emit("[error] MemoryError: per-process memory limit reached")
        else:
            self.emit(f"[error] {type(exc).__name__}: {exc}")
        self._close()

    def finish(self, r: dict) -> None:
        d = lambda v: json.dumps(v, sort_keys=True, default=repr)  # noqa: E731
        self.emit("")
        self.emit("[model_guided] " + d({k: r[k] for k in (
            "outcome", "stop_reason", "goal_reached", "plan_cost", "wall_time_sec",
            "expansions", "incumbents_published")}))
        self.emit("[stats] " + d(r["stats"]))
        self.emit("[timing] " + d(r["timing"]))
        self.emit("[suffix_stats] " + d(r["suffix_stats"]))
        self.emit("[incumbent_history] " + d(r["incumbent_history"]))
        self.emit("[suffix_attempts] " + d(r["suffix_attempts"]))
        self.emit("[lower_bound_history] " + d(r["lower_bound_history"]))
        self.emit("[gt_replay] " + d(r.get("gt_replay") or {}))
        if r.get("plan"):
            self.emit("[final_plan] " + d(r["plan"]))
            plan_path = self.path.with_suffix(".plan.json")
            plan_path.write_text(json.dumps(r["plan"], indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
            self.emit(f"# plan_file: {plan_path.name}")
        if r.get("version_space_at_start"):
            self.emit("[version_space_at_start] " + d(r["version_space_at_start"]))
        if r.get("incumbents_published", 0) > 0 and r.get("version_space_at_first_incumbent"):
            self.emit("[version_space_first_incumbent] " + d(r["version_space_at_first_incumbent"]))
        self.emit("[sound_complete_convergence] " + d(
            _core.sound_complete_convergence_report(r["learner"], self.task.problem)))
        if self.config.track_version_space:
            history = r.get("version_space_history") or []
            vs_path = self.path.with_suffix(".vshist.jsonl")
            with open(vs_path, "w", encoding="utf-8") as f:
                for sample in history:
                    f.write(json.dumps(sample, sort_keys=True) + "\n")
            self.emit(f"# version_space_history_file: {vs_path.name} ({len(history)} samples)")
        self._close()


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _config_json(config) -> str:
    """The configuration as JSON (a custom heuristic is written as its repr)."""
    fields = {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
    return json.dumps(fields, sort_keys=True, default=repr)
