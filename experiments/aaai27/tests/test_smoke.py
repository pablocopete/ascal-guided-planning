"""Smoke tests for the artifact: environment, entry points, data inventory.

These answer "is my checkout and environment sound?" before anything is run.
They execute no planner and take under a second.

Run with:  python -m pytest experiments/aaai27/tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]   # project root
EXPERIMENTS = REPO / "experiments"
AAAI27 = EXPERIMENTS / "aaai27"
BLIND_SCRIPTS = REPO / "baselines" / "blind" / "scripts"
BENCH = REPO / "benchmarks"

DOMAINS = (
    "blocks", "driverlog", "miconic", "satellite",
    "floortile", "gold-miner", "n-puzzle", "sokoban",
)

# Result roots the figure script reads, and how many logs each must hold.
# 8 domains x 20 instances = 160; arms carrying an extra domain's logs are
# asserted with `>=` so surplus evidence does not fail the suite.
ARMS = {
    "experiments/aaai27/results/dh_astar_opt": 160,
    "experiments/aaai27/results/dh_astar_sat": 160,
    "experiments/aaai27/results/dmpv_sat": 160,
    "experiments/aaai27/results/dmpv_opt": 160,
    "experiments/aaai27/results/dmpv_sat_hff_submission": 160,
    "baselines/blind/results": 160,
}

CSVS = (
    "baselines/olam_plus/results/olam_plus_summary.csv",
    "baselines/noam/noam_new_suite_summary.csv",
    "baselines/noam/noam_ipc_summary.csv",
)


def test_ascal_importable() -> None:
    """The ascal package must be importable in the active environment."""
    import ascal  # noqa: F401
    from ascal import Learner  # noqa: F401
    from ascal.evaluation import compute_version_space_size  # noqa: F401


def test_shared_resolver_importable() -> None:
    """``experiments/common`` must be importable the way the drivers reach it."""
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        from common.benchmarks import resolve_benchmark_problem

        # All three accepted --problem spellings must resolve to one file.
        d = BENCH / "miconic"
        resolved = {
            str(resolve_benchmark_problem(d, a))
            for a in ("problems/problem-00.pddl", "problem-00", "problem-00.pddl")
        }
        assert len(resolved) == 1, f"spellings disagree: {resolved}"
    finally:
        sys.path.pop(0)


def test_planner_cores_importable() -> None:
    """The library runner and the blind baseline core must import cleanly."""
    for p in (EXPERIMENTS, BLIND_SCRIPTS, AAAI27):
        sys.path.insert(0, str(p))
    try:
        import blind_attempt_all_core  # noqa: F401
        import run  # experiments/aaai27/run.py
        import ucs_baseline_core  # noqa: F401

        assert set(run.ARMS) == {"dh-astar-opt", "dh-astar-sat", "dmpv-opt", "dmpv-sat"}
    finally:
        for _ in range(3):
            sys.path.pop(0)
        sys.modules.pop("run", None)


def test_runner_arms_match_paper_settings() -> None:
    """run.py arms = the settings in the published logs' `# config` headers."""
    sys.path.insert(0, str(AAAI27))
    try:
        import run

        opt, sat = run.ARMS["dh-astar-opt"]().config, run.ARMS["dh-astar-sat"]().config
        assert (opt.heuristic, opt.weight, opt.use_g_cost, opt.resolved_prune(),
                opt.suffix_planning, opt.suffix_fail_backoff, opt.max_iterations) == (
            "lmcut", 1.0, True, True, True, 3, 0)
        assert (sat.heuristic, sat.weight, sat.use_g_cost, sat.resolved_prune(),
                sat.suffix_planning, sat.suffix_fail_backoff, sat.max_iterations) == (
            "hff", 1.0, False, False, True, 3, 0)
        dopt, dsat = run.ARMS["dmpv-opt"]().config, run.ARMS["dmpv-sat"]().config
        assert (dopt.tiers, dopt.terminate_on, dopt.planner, dopt.certify_time_limit,
                dopt.border_export, dopt.track_version_space) == (
            ("border", "complete"), "hybrid-optimal", "hff", "900", "single", True)
        assert (dsat.tiers, dsat.terminate_on, dsat.planner, dsat.border_export,
                dsat.track_version_space) == (
            ("sound", "border", "complete"), "first-goal", "lama-first", "single", True)
    finally:
        sys.path.pop(0)
        sys.modules.pop("run", None)


def test_benchmark_suite_complete() -> None:
    """Every domain must ship a ground-truth domain file and 20 instances."""
    for dom in DOMAINS:
        ddir = BENCH / dom
        assert (ddir / "domain.pddl").is_file(), f"{dom}: missing domain.pddl"
        n = len(list((ddir / "problems").glob("*.pddl")))
        assert n == 20, f"{dom}: expected 20 instances, found {n}"


def test_published_logs_present() -> None:
    """Each published arm must carry at least one log per paper instance."""
    for rel, expected in ARMS.items():
        n = len(list((REPO / rel).rglob("*.log")))
        assert n >= expected, f"{rel}: expected >= {expected} logs, found {n}"


def test_baseline_summaries_present() -> None:
    """The figure script reads OLAM+ and NOAM from CSV, not from logs."""
    for rel in CSVS:
        assert (REPO / rel).is_file(), f"missing summary CSV: {rel}"
