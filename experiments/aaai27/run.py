#!/usr/bin/env python3
"""Run one AAAI-27 experiment (one arm on one benchmark instance) with the library.

    python experiments/aaai27/run.py dh-astar-opt --domain blocks --problem problems/problem-00.pddl

Writes ``<results-root>/<domain>/<problem>.log`` in the AAAI-27 log format, which
``experiments/aaai27/figures/make_figures.py`` and ``paper_numbers.py`` read.
``run_arm.sh`` calls this script once per instance; the arm settings below are
those of every published run (checked against the ``# config`` / ``# argv``
headers of the shipped logs, see ``docs/regression/``).
"""

from __future__ import annotations

import argparse
import resource
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))  # use this checkout, installed or not

from ascal_guided_planning import DMPV, DHAStar, PDDLEnvironment  # noqa: E402

#: Paper arm -> algorithm with the exact AAAI-27 settings.
ARMS = {
    "dh-astar-opt": lambda: DHAStar.optimal(),
    "dh-astar-sat": lambda: DHAStar.satisficing(),
    # The published DMPV-opt runs bound each certification search at 900 s
    # (17 of 160 logs; the others predate the flag, see README).
    "dmpv-opt": lambda: DMPV.optimal(certify_time_limit="900", track_version_space=True),
    "dmpv-sat": lambda: DMPV.satisficing(track_version_space=True),
}


def resolve_problem(bench_dir: Path, problem: str) -> Path:
    """Accept ``problems/problem-00.pddl``, ``problem-00.pddl`` or ``problem-00``."""
    p = Path(problem)
    for c in (bench_dir / p, bench_dir / "problems" / p.name,
              bench_dir / "problems" / f"{p.name}.pddl"):
        if c.is_file():
            return c
    raise SystemExit(f"error: problem {problem!r} not found under {bench_dir}")


def log_is_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return "# end_utc:" in text and ("[model_guided]" in text or "[online loop]" in text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm", choices=sorted(ARMS))
    ap.add_argument("--domain", required=True)
    ap.add_argument("--problem", required=True)
    ap.add_argument("--benchmarks-root", type=Path, default=REPO / "benchmarks")
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--time-limit", type=float, default=3600.0, metavar="SEC")
    ap.add_argument("--mem-limit-gb", type=float, default=8.0, metavar="GB")
    ap.add_argument("--skip-if-done", action="store_true",
                    help="exit at once if the log of a finished run already exists")
    args = ap.parse_args(argv)

    bench_dir = args.benchmarks_root.expanduser().resolve() / args.domain
    problem = resolve_problem(bench_dir, args.problem)
    log = args.results_root.expanduser().resolve() / args.domain / f"{problem.stem}.log"
    if args.skip_if_done and log_is_complete(log):
        print(f"[run] skip (finished log exists): {log}", file=sys.stderr)
        return 0

    env = PDDLEnvironment(bench_dir / "domain.pddl", problem)
    task = env.signature()
    algorithm = ARMS[args.arm]()
    if args.mem_limit_gb:
        # After the imports, as in the AAAI-27 drivers; inherited by the planner
        # subprocesses.
        limit = int(args.mem_limit_gb * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    result = algorithm.solve(task, env, time_limit=args.time_limit, log_file=log)
    print(f"[run] {args.arm} {args.domain}/{problem.stem}: solved={result.solved} "
          f"optimal={result.optimal} cost={result.cost} interactions={result.interactions} "
          f"stop={result.stop_reason} -> {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
