"""AbstractSolver adapter: back NOAM's internal planning with Fast Downward via
Unified Planning (up_fast_downward) -- the SAME engine/stack used by the OLAM and
ASCAL arms, so cross-baseline planning is identical and no Metric-FF/ENHSP is needed.

NOAM's solver seam (``_use_solvers_to_solve_problem``) is file-based: it hands us the
(learned) domain + problem PDDL paths, expects the plan written one action-call per
line into ``<problem_stem>.solution`` (parsed by NOAM's ``create_plan_actions``), and
returns a ``SolutionOutputTypes`` status.

The seam is also where the driver bounds NOAM's *internal* planner. NOAM hardcodes
``PROBLEM_SOLVING_TIMEOUT = 300`` (``semi_online_learning_algorithm.py:49``) and passes
it to every ``solve_problem`` call; ``timeout_cap`` lowers that without touching NOAM's
source, and ``deadline`` clamps it further to the run's remaining wall budget so a
single FD call cannot overrun the protocol time limit (see ``run_noam_baseline.py``,
``--internal-planner-timeout`` / ``--time-limit``).
"""
import logging
import time
from pathlib import Path
from typing import Any

from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, get_environment
from unified_planning.engines import PlanGenerationResultStatus as St

from solvers.abstract_solver import AbstractSolver, SolutionOutputTypes

get_environment().credits_stream = None  # silence per-solve engine credits

_SOLVED = {St.SOLVED_SATISFICING, St.SOLVED_OPTIMALLY}
_UNSOLVABLE = {St.UNSOLVABLE_PROVEN, St.UNSOLVABLE_INCOMPLETELY}


class UPFastDownwardSolver(AbstractSolver):
    """Fast Downward (via UP) as a NOAM solver.

    :param engine: UP engine name -- 'fast-downward' (satisficing, for the learning
        loop's internal planning) or 'fast-downward-opt' (astar(lmcut), for the final
        optimal plan / fair cost comparison).
    :param timeout_cap: upper bound (s) on the timeout NOAM asks for. ``None`` keeps
        NOAM's hardcoded ``PROBLEM_SOLVING_TIMEOUT``.
    :param deadline: absolute ``time.perf_counter()`` value the run must not pass.
        Mutable after construction; ``None`` disables the clamp. A call made with no
        budget left returns ``timeout`` without invoking FD.
    """

    def __init__(self, engine: str = "fast-downward", timeout_cap: int | None = None,
                 deadline: float | None = None):
        """Configure the adapter.

        Args:
            engine: Unified-Planning engine name to invoke.
            timeout_cap: Upper bound applied to NOAM's own per-problem timeout, so a
                single hard instance cannot consume the whole run budget.
        """
        self.name = f"UP-{engine}"
        self._engine = engine
        self._timeout_cap = timeout_cap
        self.deadline = deadline
        self.logger = logging.getLogger(__name__)

    def _effective_timeout(self, solving_timeout: int | None) -> float | None:
        """Tightest of NOAM's request, our static cap, and the remaining wall budget."""
        bounds = [float(t) for t in (solving_timeout, self._timeout_cap) if t]
        if self.deadline is not None:
            bounds.append(self.deadline - time.perf_counter())
        return min(bounds) if bounds else None

    def solve_problem(
        self,
        domain_file_path: Path,
        problem_file_path: Path,
        problems_directory_path: Path,
        solving_timeout: int,
        **kwargs: Any,
    ) -> SolutionOutputTypes:
        """Solve one problem with Fast Downward through Unified Planning.

        Replaces NOAM's external-solver call, so both NOAM and the ASCAL arms plan with
        the same Fast Downward build. Returns the solution path, or ``None`` if the
        model could not be parsed or the engine found no plan.
        """
        solution_path = Path(problems_directory_path) / f"{Path(problem_file_path).stem}.solution"
        solution_path.unlink(missing_ok=True)
        timeout = self._effective_timeout(solving_timeout)
        if timeout is not None and timeout <= 0:  # budget already spent: do not start FD
            return SolutionOutputTypes.timeout
        try:
            problem = PDDLReader().parse_problem(str(domain_file_path), str(problem_file_path))
        except Exception as exc:  # a partial/ill-formed learned model is a non-solve, not a crash
            self.logger.warning(f"UP could not parse the learned model {Path(domain_file_path).name}: {exc}")
            return SolutionOutputTypes.solver_error
        try:
            with OneshotPlanner(name=self._engine) as planner:
                result = planner.solve(problem, timeout=timeout)
        except Exception as exc:
            self.logger.warning(f"UP {self._engine} raised on {Path(problem_file_path).stem}: {exc}")
            return SolutionOutputTypes.solver_error

        if result.status == St.TIMEOUT:
            return SolutionOutputTypes.timeout
        if result.plan is None or result.status in _UNSOLVABLE or result.status not in _SOLVED:
            return SolutionOutputTypes.no_solution

        lines = []
        for action_instance in result.plan.actions:
            args = " ".join(p.object().name for p in action_instance.actual_parameters)
            lines.append(f"({action_instance.action.name}{(' ' + args) if args else ''})")
        solution_path.write_text("\n".join(lines) + "\n")
        return SolutionOutputTypes.ok

    def execute_solver(self, *args: Any, **kwargs: Any):
        """Not supported: this adapter solves one problem at a time.

        Raises:
            NotImplementedError: always; use :meth:`solve_problem`.
        """
        raise NotImplementedError("UPFastDownwardSolver solves one problem at a time; use solve_problem().")
