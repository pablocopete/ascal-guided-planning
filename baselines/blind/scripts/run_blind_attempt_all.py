#!/usr/bin/env python3
"""
Blind UCS on ground-truth PDDL *without* an applicability oracle, one problem per run.

Companion to ``run_ucs_baseline.py``: same search, same log format, but the agent
must attempt every type-consistent ground action instead of being handed the
applicable set, so its interaction count uses the same unit as the ASCAL arms
(one GT action attempt, applicable or not). See ``blind_attempt_all_core`` for
why the two protocols explore an identical search space.

The ``[ucs]`` JSON adds ``n_ground_actions``, ``gt_action_attempts`` (the fair
unit), ``attempts_applicable`` and ``attempts_failed``. ``nodes_generated`` is
still emitted so existing notebooks keep parsing, but note it counts only
improving heap pushes -- it is a lower bound on interactions, not the metric.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from unified_planning.io import PDDLReader

experiment_root = Path(__file__).resolve().parent.parent
project_root = experiment_root.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
# <repo>/experiments, so `common` (the shared benchmark-path resolver) imports.
if str(project_root / "experiments") not in sys.path:
    sys.path.insert(0, str(project_root / "experiments"))

from ucs_baseline_core import replay_plan_on_gt  # noqa: E402

from common.benchmarks import resolve_benchmark_problem  # noqa: E402


def _resolve_domain_file(bench_dir: Path) -> Path:
    """Prefer ``domain.pddl``, fall back to legacy ``domain_original.pddl``."""
    domain_plain = bench_dir / "domain.pddl"
    domain_original = bench_dir / "domain_original.pddl"  # legacy suites only
    if domain_plain.is_file():
        return domain_plain
    if domain_original.is_file():
        return domain_original
    print(f"error: no domain file in {bench_dir}", file=sys.stderr)
    raise SystemExit(2)


def main() -> None:
    """CLI entry point: run the blind baseline on one benchmark instance.

    Blind uniform-cost search over the GT simulator with no learned model and no
    heuristic: the optimal-regime reference point the paper compares against.
    """
    ap = argparse.ArgumentParser(
        description="Blind UCS with no applicability oracle (GT simulator), one PDDL problem."
    )
    ap.add_argument("--domain", required=True, help="Benchmark folder name under benchmarks root")
    ap.add_argument(
        "--problem",
        required=True,
        help="Problem path under domain, e.g. problems/problem-00.pddl",
    )
    ap.add_argument(
        "--benchmarks-root",
        type=Path,
        default=None,
        help="Root with <domain>/domain_*.pddl (default: <repo>/benchmarks)",
    )
    ap.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help=(
            "Logs go to <results-root>/<domain>/<problem-stem>.log "
            "(default: <exp_root>/results/results_blind_attempt_all)"
        ),
    )
    ap.add_argument(
        "--attempt-mode",
        choices=("count", "execute"),
        default="count",
        help=(
            "count: bill expansions*|A_ground| using the simulator's applicable set "
            "(same search, batch-speed; default). "
            "execute: really probe every ground action (slow; ground truth for the identity)."
        ),
    )
    ap.add_argument(
        "--max-expansions",
        type=int,
        default=0,
        help="UCS expansion cap. Use 0 for no cap (default; wall time still applies).",
    )
    ap.add_argument(
        "--max-wall-sec",
        type=float,
        default=3600.0,
        help="Wall-clock limit in seconds (default 3600 = 1h). Use 0 to disable.",
    )
    ap.add_argument(
        "--mem-limit-gb",
        type=float,
        default=None,
        help=(
            "Per-process address-space cap (RLIMIT_AS) in GiB. Default: uncapped. "
            "A breach surfaces as outcome=ABORT_MEMORY in the [ucs] block, matching "
            "the MG and NOAM arms (both 8 GiB) rather than an opaque scheduler kill."
        ),
    )
    ap.add_argument(
        "--verify-identity",
        action="store_true",
        help="Run both attempt modes and report whether they agree (small problems only).",
    )
    ap.add_argument("--console", action="store_true", help="Echo log lines to stdout as well")
    args = ap.parse_args()

    from blind_attempt_all_core import (  # noqa: E402
        compare_attempt_modes,
        run_ucs_attempt_all,
    )

    bench_root = (
        args.benchmarks_root.expanduser().resolve()
        if args.benchmarks_root is not None
        else project_root / "benchmarks"
    )
    bench_dir = bench_root / args.domain
    if not bench_dir.is_dir():
        print(f"error: missing benchmark dir {bench_dir}", file=sys.stderr)
        raise SystemExit(2)
    domain_file = _resolve_domain_file(bench_dir)
    problem_file = resolve_benchmark_problem(bench_dir, args.problem)

    results_root = (
        args.results_root.expanduser().resolve()
        if args.results_root is not None
        else experiment_root / "results" / "results_blind_attempt_all"
    )
    prob_rel = Path(args.problem)
    log_path = (results_root / args.domain / f"{prob_rel.stem}.log").resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(msg: str = "") -> None:
        """Write one line to the run log and, when enabled, echo it to the console."""
        log_fp.write(msg + "\n")
        log_fp.flush()
        if args.console:
            print(msg)

    log_fp = open(log_path, "w", encoding="utf-8", buffering=1)
    print(f"[run_blind_attempt_all] log: {log_path}", file=sys.stderr)
    try:
        emit(f"# argv: {sys.argv}")
        emit(f"# log_file: {log_path}")
        emit(f"# start_utc: {(datetime.now(timezone.utc)).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'}")
        max_wall = None if args.max_wall_sec <= 0 else float(args.max_wall_sec)
        wall_note = "unlimited" if max_wall is None else str(max_wall)
        exp_note = "unlimited" if args.max_expansions <= 0 else str(args.max_expansions)
        mem_note = "unlimited" if args.mem_limit_gb is None else f"{args.mem_limit_gb}"
        emit(
            f"method: blind_ucs_attempt_all attempt_mode={args.attempt_mode} "
            f"max_expansions={exp_note} max_wall_sec={wall_note} mem_limit_gb={mem_note}"
        )
        if args.mem_limit_gb is not None:
            # Same enforcement as the NOAM baseline (run_noam_baseline.py): a hard
            # OS-level cap on virtual address space, so an over-budget run fails
            # loudly and reproducibly instead of depending on scheduler policy.
            mem_bytes = int(float(args.mem_limit_gb) * 1024**3)
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            emit(f"mem_limit: RLIMIT_AS = {mem_bytes} bytes ({args.mem_limit_gb} GiB)")
        emit(f"domain_file: {domain_file}")
        emit(f"problem_file: {problem_file}")

        t_start = time.perf_counter()
        reader = PDDLReader()
        gt = reader.parse_problem(str(domain_file), str(problem_file))
        emit(f"Loaded: {domain_file.name} + {problem_file.name}")

        ucs = run_ucs_attempt_all(
            gt,
            max_expansions=args.max_expansions,
            max_wall_sec=max_wall,
            attempt_mode=args.attempt_mode,
            return_plan=True,
        )
        replay = replay_plan_on_gt(gt, ucs.get("plan"))

        emit("")
        emit("[ucs]")
        emit(json.dumps({k: v for k, v in ucs.items() if k != "plan"}, indent=2))
        emit("")
        emit("[gt_replay]")
        emit(json.dumps(replay, indent=2))

        if args.verify_identity:
            check = compare_attempt_modes(
                gt, max_expansions=args.max_expansions, max_wall_sec=max_wall
            )
            emit("")
            emit("[attempt_mode_identity]")
            emit(
                json.dumps(
                    {
                        "identical": check["identical"],
                        "plan_match": check["plan_match"],
                        "mismatches": check["mismatches"],
                    },
                    indent=2,
                )
            )

        outcome = ucs.get("outcome")
        plan_found = outcome == "SOLVED"
        goal_gt = bool(replay.get("goal_reached"))
        wall = float(ucs.get("wall_time_sec", 0.0))

        emit("")
        emit(f"[sound model post-loop] plan_found={plan_found} goal_on_gt={goal_gt}")
        emit(
            f"[online loop] wall {wall:.3f}s  "
            f"(outer iterations=0, stop_reason={repr('ucs')}, "
            f"goal_reached={goal_gt})"
        )
        emit(
            f"[stop] ucs: outcome={outcome!r} executable={replay.get('executable')} "
            f"reason={replay.get('reason')!r}"
        )
    except MemoryError:
        # Deliberately minimal: no traceback formatting, which would itself need
        # memory we have just been denied. Emits the same [ucs]/[online loop]
        # shape as a normal abort so log parsers keep the row.
        elapsed = round(time.perf_counter() - t_start, 3)
        emit("")
        emit("[ucs]")
        emit(
            json.dumps(
                {
                    "outcome": "ABORT_MEMORY",
                    "wall_time_sec": elapsed,
                    "mem_limit_gb": args.mem_limit_gb,
                },
                indent=2,
            )
        )
        emit("")
        emit("[sound model post-loop] plan_found=False goal_on_gt=False")
        emit(
            f"[online loop] wall {elapsed:.3f}s  "
            f"(outer iterations=0, stop_reason={repr('memory_limit')}, goal_reached=False)"
        )
        emit(f"[stop] memory_limit: RLIMIT_AS {args.mem_limit_gb} GiB exceeded")
        raise SystemExit(3)
    except Exception as e:
        emit("")
        emit(f"[error] {type(e).__name__}: {e}")
        emit(traceback.format_exc())
        emit("[sound model post-loop] plan_found=False goal_on_gt=False")
        emit(
            "[online loop] wall 0.000s  "
            f"(outer iterations=0, stop_reason={repr('ucs_error')}, goal_reached=False)"
        )
        raise
    finally:
        end = f"# end_utc: {(datetime.now(timezone.utc)).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'}"
        log_fp.write(end + "\n")
        log_fp.flush()
        if args.console:
            print(end)
        log_fp.close()


if __name__ == "__main__":
    main()
