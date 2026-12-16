"""Resolution of ``--problem`` arguments against the benchmark suite.

Instance filenames are not uniform across the suite — the domains use
``problem-00.pddl``, ``instance-1.pddl`` and ``instance-00.pddl`` — and every
driver accepts both a suite-relative path and a bare stem. That resolution is
the one thing the planners and the baselines genuinely share, so it lives here
instead of in any single system's module.
"""

from __future__ import annotations

import sys
from pathlib import Path

__all__ = ["resolve_benchmark_problem"]


def resolve_benchmark_problem(bench_dir: Path, problem_arg: str) -> Path:
    """Resolve ``--problem`` against ``<benchmarks-root>/<domain>/``.

    Accepts ``problems/problem-00.pddl`` or shorthand ``problem-00`` /
    ``problem-00.pddl`` (looks under ``problems/`` and adds ``.pddl`` as needed).
    """
    raw = problem_arg.strip()
    p = Path(raw)
    candidates: list[Path] = [bench_dir / p]
    if p.suffix.lower() != ".pddl":
        candidates.append(bench_dir / f"{raw}.pddl")
        candidates.append(bench_dir / "problems" / f"{p.stem}.pddl")
        candidates.append(bench_dir / "problems" / raw)
    else:
        candidates.append(bench_dir / "problems" / p.name)

    seen: set[Path] = set()
    for c in candidates:
        rp = c.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if c.is_file():
            return c

    print("error: problem file not found. Tried:", file=sys.stderr)
    for c in candidates:
        print(f"  {c}", file=sys.stderr)
    print(
        "hint: use e.g. --problem problems/problem-00.pddl or --problem problem-00",
        file=sys.stderr,
    )
    raise SystemExit(2)
