"""Smoke tests for the artifact: environment, entry points, data inventory.

These answer "is my checkout and environment sound?" before anything is run.
They execute no planner and take under a second.

Run with:  python -m pytest experiments/tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent   # project root
EXPERIMENTS = REPO / "experiments"
DH_SCRIPTS = EXPERIMENTS / "DH_ASTAR" / "scripts"
DMVP_SCRIPTS = EXPERIMENTS / "DMVP" / "scripts"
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
    "experiments/DH_ASTAR/results/h=lmcut__w=1": 160,
    "experiments/DH_ASTAR/results/h=hff__w=1__g=0": 160,
    "experiments/DMVP/results/dmpv_sat": 160,
    "experiments/DMVP/results/dmpv_opt": 160,
    "experiments/DMVP/results/dmpv_sat_hff_submission": 160,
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
    """Every planner core must import cleanly, including the shared resolver."""
    for p in (EXPERIMENTS, DH_SCRIPTS, DMVP_SCRIPTS, BLIND_SCRIPTS):
        sys.path.insert(0, str(p))
    try:
        import blind_attempt_all_core  # noqa: F401
        import loop_ascal_core  # noqa: F401
        import mono_weighted_core  # noqa: F401
        import ucs_baseline_core  # noqa: F401

        assert hasattr(mono_weighted_core, "run_model_guided")
        assert hasattr(loop_ascal_core, "TierExporter")
        assert hasattr(loop_ascal_core, "resolve_benchmark_problem")
    finally:
        for _ in range(4):
            sys.path.pop(0)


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
