#!/usr/bin/env python3
"""CLI runner for weighted-A* model-guided interaction.

Writes structured logs under ``results/results_model_guided_wa/<domain>/``.
Optional ``--trace`` emits per-expansion ``.trace.jsonl`` for dashboard plots.

Smoke test::

    python loop_mono_weighted.py --domain blocksworld --problem instance-1 --console --verbose
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from unified_planning.io import PDDLReader

experiment_root = Path(__file__).resolve().parent.parent
project_root = experiment_root.parent.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))
# <repo>/experiments, so `common` (the shared benchmark-path resolver) imports.
if str(project_root / "experiments") not in sys.path:
    sys.path.insert(0, str(project_root / "experiments"))

from mono_weighted_core import (  # noqa: E402
    DEFAULT_HEURISTIC,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_WEIGHT,
    run_model_guided,
    sound_complete_convergence_report,
)
from run_layout import RunConfig  # noqa: E402

from common.benchmarks import resolve_benchmark_problem  # noqa: E402


def _log_is_complete(path: Path) -> bool:
    """True when ``path`` holds a finished run.

    Backs ``--skip-if-done``: a log counts as complete only if it carries both the
    end-of-run stamp and the summary tag, so a run killed mid-write is re-run
    rather than silently accepted.
    """
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return "# end_utc:" in text and "[model_guided]" in text


def main() -> None:
    """CLI entry point: run DH-A* on one benchmark instance and write its log.

    Paper: Algorithm 1 driving Algorithm 3. This wrapper only parses flags,
    resolves paths and sets resource limits; the algorithm itself is
    :func:`mono_weighted_core.run_model_guided`.
    """
    ap = argparse.ArgumentParser(
        description="Weighted-A* model-guided interaction with structured logging.",
    )
    ap.add_argument("--domain", default="blocksworld")
    ap.add_argument(
        "--problem",
        default="instances/instance-1.pddl",
        help="Path under <domains-root>/<domain>/ or shorthand like instance-1 or p01.",
    )
    ap.add_argument("--heuristic", default=DEFAULT_HEURISTIC)
    ap.add_argument("--weight", type=float, default=DEFAULT_WEIGHT)
    ap.add_argument(
        "--no-prune",
        action="store_true",
        help="Disable incumbent pruning (for inadmissible heuristics).",
    )
    ap.add_argument(
        "--greedy",
        action="store_true",
        help="Greedy best-first: order frontier by weight*h only (drop g).",
    )
    ap.add_argument(
        "--no-suffix",
        action="store_true",
        help="Ablation: disable M_S suffix planning (Algorithm 3 lines 8-10).",
    )
    ap.add_argument(
        "--deferred-h",
        action="store_true",
        help="Opt-in ablation: defer h_M_C evaluation to pop time (one eval per "
        "expansion instead of per generated state). Relaxes the goal-pop bound "
        "and disables live f_w ordering; reported results use the eager default.",
    )
    ap.add_argument(
        "--rebuild-debounce",
        type=int,
        default=0,
        metavar="K",
        help="Debounce M_C re-export + heuristic rebuild: rebuild on an "
        "upper-border removal (significant refinement) or once an unexported "
        "model change has been pending for K iterations; 0 (default) "
        "rebuilds on every change. Stale h stays admissible; stale probe "
        "sets stay complete (I4). Recorded as rdb=<K> in batch paths.",
    )
    ap.add_argument(
        "--rebuild-warmup",
        type=int,
        default=0,
        metavar="W",
        help="With --rebuild-debounce: rebuild on every model change during "
        "the first W iterations, where refinement is fastest and a stale "
        "probe filter costs most. Recorded as rwu=<W> in batch paths.",
    )
    ap.add_argument(
        "--mem-limit-gb",
        type=float,
        default=None,
        metavar="GB",
        help="Virtual-memory cap (RLIMIT_AS) for this run and its FD "
        "subprocesses; exceeding it logs outcome=ABORT_MEMORY. Recorded in "
        "the run-batch subdirectory name (mem=<GB>).",
    )
    ap.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help="Expansion cap; <= 0 (default) disables it — the time limit is "
        "the only budget.",
    )
    ap.add_argument("--time-limit", type=float, default=None, metavar="SEC")
    ap.add_argument(
        "--trace",
        action="store_true",
        help="Write per-expansion .trace.jsonl alongside the log file.",
    )
    ap.add_argument(
        "--track-version-space",
        action="store_true",
        help="Debug: sample the ASCAL version-space size (sum of per-action "
        "hypothesis-interval totals) every expansion and write a "
        "<log>.vshist.jsonl time series (elapsed, expansions, probes, "
        "vs_n_pre, vs_total, converged_action_count). Off by default — each "
        "sample recomputes the convergence report, a real per-iteration cost, "
        "so enable it for analysis and leave it off for speed runs.",
    )
    ap.add_argument(
        "--skip-if-done",
        action="store_true",
        help="Exit 0 if the target log already contains # end_utc:.",
    )
    ap.add_argument("--domains-root", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--log-file", type=Path, default=None)
    ap.add_argument("--no-log-file", action="store_true")
    ap.add_argument("--console", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument(
        "--verbose-every",
        type=int,
        default=1,
        help="Print progress every N iterations when --verbose.",
    )
    ap.add_argument(
        "--monotone-heuristic",
        choices=("true", "false", "auto"),
        default="auto",
        help="Heap skip-invalidation for monotone h_MC (default: auto).",
    )
    ap.add_argument(
        "--suffix-fail-backoff",
        type=int,
        default=3,
        help="Skip suffix FD after N consecutive failures at same M_S (default: 3).",
    )
    ap.add_argument(
        "--no-suffix-satisficing",
        action="store_true",
        help="Always use optimal A*+hmax for suffix planning (default: bounded until incumbent).",
    )
    ap.add_argument(
        "--suffix-satisficing-bound",
        type=int,
        default=15,
        help="FD cost cap for pre-incumbent suffix calls (default: 15).",
    )
    args = ap.parse_args()

    if args.mem_limit_gb is not None:
        # Applied after imports (numpy/OpenBLAS allocate freely at import
        # time) and inherited by FD suffix subprocesses.  Exceeding the cap
        # raises MemoryError, logged below as outcome=ABORT_MEMORY.
        limit = int(args.mem_limit_gb * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    if args.verbose:
        args.console = True

    if args.monotone_heuristic == "auto":
        monotone_heuristic = None
    elif args.monotone_heuristic == "true":
        monotone_heuristic = True
    else:
        monotone_heuristic = False

    domains_root = (
        args.domains_root.expanduser().resolve()
        if args.domains_root is not None
        else project_root / "benchmarks"
    )
    bench_dir = domains_root / args.domain
    domain_plain = bench_dir / "domain.pddl"
    domain_original = bench_dir / "domain_original.pddl"  # legacy suites only
    if domain_plain.is_file():
        domain_file = domain_plain
    elif domain_original.is_file():
        domain_file = domain_original
    else:
        print(f"error: no domain file in {bench_dir}", file=sys.stderr)
        raise SystemExit(2)

    problem_file = resolve_benchmark_problem(bench_dir, args.problem)
    prob_rel = Path(args.problem)
    instance_layout = prob_rel.parts[0] if len(prob_rel.parts) > 1 else "instances"
    results_root = (
        args.results_root.expanduser().resolve()
        if args.results_root is not None
        else experiment_root / "results" / "results_model_guided_wa"
    )
    default_log = (results_root / args.domain / f"{prob_rel.stem}.log").resolve()
    log_file_path = None if args.no_log_file else (
        args.log_file.expanduser().resolve() if args.log_file else default_log
    )

    if args.skip_if_done and log_file_path is not None and _log_is_complete(log_file_path):
        print(
            f"[loop_mono_weighted] skip (complete log exists): {log_file_path}",
            file=sys.stderr,
        )
        raise SystemExit(0)

    console_out = log_file_path is None or args.console
    fd_workdir = tempfile.mkdtemp(prefix="mg_wa_")
    orig_cwd = os.getcwd()
    os.chdir(fd_workdir)

    log_fp = None
    trace_fp = None
    trace_path: Path | None = None
    vshist_fp = None
    vshist_path: Path | None = None

    def emit(msg: str = "") -> None:
        """Write one line to the run log and, when enabled, echo it to the console."""
        if log_fp is not None:
            log_fp.write(msg + "\n")
            log_fp.flush()
        if console_out:
            print(msg, flush=True)

    try:
        if log_file_path is not None:
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            log_fp = open(log_file_path, "w", encoding="utf-8", buffering=1)
            print(f"[loop_mono_weighted] log file: {log_file_path}", file=sys.stderr)
            emit(f"# argv: {json.dumps(sys.argv)}")
            emit(f"# log_file: {log_file_path}")
            emit(f"# start_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
            run_config = RunConfig.from_domains_root(
                domains_root,
                heuristic=args.heuristic,
                weight=args.weight,
                suffix_planning=not args.no_suffix,
                prune_by_incumbent=not args.no_prune,
                use_g_cost=not args.greedy,
                suffix_satisficing=not args.no_suffix_satisficing,
                suffix_fail_backoff=args.suffix_fail_backoff,
                suffix_satisficing_bound=args.suffix_satisficing_bound,
                max_iterations=args.max_iterations,
                time_limit_sec=args.time_limit,
                monotone_heuristic=args.monotone_heuristic,
                deferred_heuristic=args.deferred_h,
                rebuild_debounce=args.rebuild_debounce,
                rebuild_warmup=args.rebuild_warmup,
                mem_limit_gb=args.mem_limit_gb,
                trace=args.trace,
            )
            emit(
                "# config: "
                + json.dumps(
                    {
                        "method": "model_guided_wa",
                        "domains_root": str(domains_root),
                        "src": run_config.src,
                        "instance_layout": instance_layout,
                        "domain": args.domain,
                        "problem": prob_rel.name,
                        "heuristic": args.heuristic,
                        "weight": args.weight,
                        "prune_by_incumbent": not args.no_prune,
                        "use_g_cost": not args.greedy,
                        "suffix_planning": not args.no_suffix,
                        "max_iterations": args.max_iterations,
                        "time_limit_sec": args.time_limit,
                        "suffix_fail_backoff": args.suffix_fail_backoff,
                        "suffix_satisficing_until_incumbent": not args.no_suffix_satisficing,
                        "suffix_satisficing_bound": args.suffix_satisficing_bound,
                        "monotone_heuristic": args.monotone_heuristic,
                        "deferred_heuristic": args.deferred_h,
                        "rebuild_debounce": args.rebuild_debounce,
                        "rebuild_warmup": args.rebuild_warmup,
                        "mem_limit_gb": args.mem_limit_gb,
                        "track_version_space": args.track_version_space,
                        "run_batch_subdir": run_config.subdir(),
                    },
                    sort_keys=True,
                )
            )

        if args.trace and log_file_path is not None:
            trace_path = log_file_path.with_suffix(".trace.jsonl")
            trace_fp = open(trace_path, "w", encoding="utf-8", buffering=1)

        if args.track_version_space and log_file_path is not None:
            vshist_path = log_file_path.with_suffix(".vshist.jsonl")
            vshist_fp = open(vshist_path, "w", encoding="utf-8", buffering=1)

        reader = PDDLReader()
        gt_problem = reader.parse_problem(str(domain_file), str(problem_file))

        emit(
            f"method: model_guided_wa heuristic={args.heuristic} "
            f"weight={args.weight} prune_by_incumbent={not args.no_prune} "
            f"greedy={args.greedy} suffix_planning={not args.no_suffix} "
            f"deferred_h={args.deferred_h} "
            f"max_iterations={args.max_iterations}"
        )
        emit(f"domain_file: {domain_file.resolve()}")
        emit(f"problem_file: {problem_file.resolve()}")
        emit(f"Loaded: {domain_file.name} + {problem_file.name}")

        def trace_callback(row: dict[str, Any]) -> None:
            """Append one per-iteration trace row to the ``.trace.jsonl`` sidecar."""
            if trace_fp is not None:
                trace_fp.write(json.dumps(row, sort_keys=True) + "\n")
                trace_fp.flush()

        result = run_model_guided(
            gt_problem,
            heuristic=args.heuristic,
            weight=args.weight,
            monotone_heuristic=monotone_heuristic,
            prune_by_incumbent=not args.no_prune,
            use_g_cost=not args.greedy,
            suffix_planning=not args.no_suffix,
            deferred_heuristic=args.deferred_h,
            rebuild_debounce=args.rebuild_debounce,
            rebuild_warmup=args.rebuild_warmup,
            max_iterations=args.max_iterations,
            max_wall_sec=args.time_limit,
            suffix_fail_backoff=args.suffix_fail_backoff,
            suffix_satisficing_until_incumbent=not args.no_suffix_satisficing,
            suffix_satisficing_bound=args.suffix_satisficing_bound,
            verbose=args.verbose,
            verbose_every=args.verbose_every,
            trace_callback=trace_callback if trace_fp is not None else None,
            track_version_space=args.track_version_space,
        )

        gt_replay = result.get("gt_replay") or {
            "executable": False,
            "goal_reached": False,
            "steps_executed": 0,
            "reason": "missing_gt_replay",
        }
        convergence = sound_complete_convergence_report(result["learner"], gt_problem)

        emit("")
        emit(
            "[model_guided] "
            + json.dumps(
                {
                    "outcome": result["outcome"],
                    "stop_reason": result["stop_reason"],
                    "goal_reached": result["goal_reached"],
                    "plan_cost": result["plan_cost"],
                    "wall_time_sec": result["wall_time_sec"],
                    "expansions": result["expansions"],
                    "incumbents_published": result["incumbents_published"],
                },
                sort_keys=True,
            )
        )
        emit("[stats] " + json.dumps(result["stats"], sort_keys=True))
        emit("[timing] " + json.dumps(result["timing"], sort_keys=True))
        emit("[suffix_stats] " + json.dumps(result["suffix_stats"], sort_keys=True))
        emit("[incumbent_history] " + json.dumps(result["incumbent_history"], sort_keys=True))
        emit("[suffix_attempts] " + json.dumps(result["suffix_attempts"], sort_keys=True))
        emit(
            "[lower_bound_history] "
            + json.dumps(result["lower_bound_history"], sort_keys=True)
        )
        emit("[gt_replay] " + json.dumps(gt_replay, sort_keys=True))
        plan_steps = result.get("plan")
        if plan_steps:
            emit("[final_plan] " + json.dumps(plan_steps, sort_keys=True))
            if log_file_path is not None:
                plan_path = log_file_path.with_suffix(".plan.json")
                plan_path.write_text(
                    json.dumps(plan_steps, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                emit(f"# plan_file: {plan_path}")
        if result.get("version_space_at_start"):
            emit(
                "[version_space_at_start] "
                + json.dumps(result["version_space_at_start"], sort_keys=True)
            )
        if result.get("incumbents_published", 0) > 0:
            vs_first = result.get("version_space_at_first_incumbent")
            if vs_first:
                emit(
                    "[version_space_first_incumbent] "
                    + json.dumps(vs_first, sort_keys=True)
                )
        emit("[sound_complete_convergence] " + json.dumps(convergence, sort_keys=True))

        if trace_path is not None:
            emit(f"# trace_file: {trace_path}")

        if vshist_fp is not None:
            history = result.get("version_space_history", []) or []
            for sample in history:
                vshist_fp.write(json.dumps(sample, sort_keys=True) + "\n")
            vshist_fp.flush()
            if vshist_path is not None:
                emit(f"# version_space_history_file: {vshist_path} "
                     f"({len(history)} samples)")

    except MemoryError:
        # Under a per-process rlimit (parallel_mono_weighted --mem-limit-gb),
        # emit a complete [model_guided] record so the log satisfies
        # _log_is_complete and --skip-if-done does not rerun a task that
        # would deterministically exhaust memory again.
        gc.collect()
        emit("")
        emit(
            "[model_guided] "
            + json.dumps(
                {
                    "expansions": None,
                    "goal_reached": False,
                    "incumbents_published": None,
                    "outcome": "ABORT_MEMORY",
                    "plan_cost": None,
                    "stop_reason": "memory_limit",
                    "wall_time_sec": None,
                },
                sort_keys=True,
            )
        )
        emit("[error] MemoryError: per-process memory limit reached")
        raise
    except Exception as exc:
        emit("")
        emit(f"[error] {type(exc).__name__}: {exc}")
        raise
    finally:
        end_line = f"# end_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"
        if log_fp is not None:
            log_fp.write(end_line + "\n")
            log_fp.close()
        if trace_fp is not None:
            trace_fp.close()
        if vshist_fp is not None:
            vshist_fp.close()
        if console_out:
            print(end_line)
        try:
            os.chdir(orig_cwd)
        except OSError:
            pass
        shutil.rmtree(fd_workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
