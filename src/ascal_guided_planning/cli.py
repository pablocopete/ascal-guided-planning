"""Command line: ``ascal-guided-planning`` (or ``python -m ascal_guided_planning``).

Examples::

    ascal-guided-planning solve domain.pddl problem.pddl
    ascal-guided-planning solve domain.pddl problem.pddl -a dh-astar -p optimal -t 600
    ascal-guided-planning solve domain.pddl problem.pddl --set planner=lama --plan-out plan.txt
    ascal-guided-planning options dh-astar
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import re
import sys
import textwrap

from . import __version__
from .algorithms import DHAStarConfig, DMPVConfig
from .api import ALGORITHMS, PRESETS, make_algorithm

_CONFIGS = {"dmpv": DMPVConfig, "dh-astar": DHAStarConfig}


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ascal-guided-planning",
        description="Plan while learning the action model (DMPV, DH-A*).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    s = sub.add_parser(
        "solve", help="learn and plan on a PDDL task",
        description="Learn the action model of a PDDL task by interacting with a simulator "
                    "built from DOMAIN (the algorithm never reads its preconditions or "
                    "effects), and find a plan. Exit status: 0 solved, 1 not solved, "
                    "2 usage error.",
    )
    s.add_argument("domain", help="PDDL domain file (the true model; used only to simulate)")
    s.add_argument("problem", help="PDDL problem file")
    s.add_argument("-a", "--algorithm", choices=sorted(ALGORITHMS), default="dmpv",
                   help="algorithm (default: dmpv)")
    s.add_argument("-p", "--preset", choices=PRESETS, default="satisficing",
                   help="configuration preset (default: satisficing)")
    s.add_argument("-t", "--time-limit", type=float, default=None, metavar="SECONDS",
                   help="wall-clock limit (default: none)")
    s.add_argument("--set", action="append", default=[], metavar="OPTION=VALUE",
                   help="override a configuration option, e.g. --set heuristic=hff "
                        "(repeatable; see the 'options' command)")
    s.add_argument("--log", metavar="FILE", help="write a detailed run log")
    s.add_argument("--plan-out", metavar="FILE", help="write the plan (PDDL plan format)")
    s.add_argument("--model-out", metavar="FILE", help="write a learned model as a PDDL domain")
    s.add_argument("--model", choices=("sound", "upper_border", "complete"), default="sound",
                   help="which model --model-out writes (default: sound; "
                        "complete can be very large)")
    s.add_argument("--json", action="store_true", help="print the result as JSON")
    s.add_argument("-v", "--verbose", action="store_true", help="print progress")
    s.set_defaults(func=_cmd_solve)

    o = sub.add_parser("options", help="list the configuration options of an algorithm")
    o.add_argument("algorithm", choices=sorted(ALGORITHMS))
    o.set_defaults(func=_cmd_options)
    return p


def _cmd_solve(args) -> int:
    options = _parse_overrides(args.set, _CONFIGS[args.algorithm])
    algo = make_algorithm(args.algorithm, args.preset, **options)
    from .environment import PDDLEnvironment
    env = PDDLEnvironment(args.domain, args.problem)
    result = algo.solve(env.signature(), env, time_limit=args.time_limit,
                        log_file=args.log, verbose=args.verbose)
    if args.plan_out and result.plan is not None:
        result.save_plan(args.plan_out)
    if args.model_out:
        result.save_model(args.model_out, which=args.model)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.summary())
        if result.plan is not None:
            from .io import plan_to_text
            print(plan_to_text(result.plan), end="")
    return 0 if result.solved else 1


def _cmd_options(args) -> int:
    cls = _CONFIGS[args.algorithm]
    docs = _field_docs(cls)
    sat = dataclasses.asdict(make_algorithm(args.algorithm, "satisficing").config)
    opt = dataclasses.asdict(make_algorithm(args.algorithm, "optimal").config)
    print(f"Options of {args.algorithm} (--set OPTION=VALUE). "
          "Values: satisficing preset / optimal preset.\n")
    for f in dataclasses.fields(cls):
        if f.name == "experimental":
            continue
        values = repr(sat[f.name]) if sat[f.name] == opt[f.name] else \
            f"{sat[f.name]!r} / {opt[f.name]!r}"
        print(f"  {f.name} = {values}")
        if f.name in docs:
            print(textwrap.indent(textwrap.fill(docs[f.name], 76, break_on_hyphens=False),
                                  "      "))
    if args.algorithm == "dmpv":
        print("\n  Experimental options (Python API only): DMPVExperimental.")
    return 0


def _parse_overrides(items, cls) -> dict:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    out = {}
    for item in items:
        name, sep, raw = item.partition("=")
        name = name.strip().replace("-", "_")
        if not sep:
            raise ValueError(f"--set expects OPTION=VALUE, got {item!r}")
        if name not in fields or name == "experimental":
            raise ValueError(f"unknown option {name!r}; see: ascal-guided-planning options")
        out[name] = _parse_value(raw.strip(), fields[name])
    return out


def _parse_value(raw: str, field):
    default = field.default
    if isinstance(default, tuple):  # e.g. tiers=sound,border
        return tuple(x.strip() for x in raw.split(",") if x.strip())
    low = raw.lower()
    if low in ("none", "null"):
        return None
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw
    return value if not isinstance(value, str) else raw


def _field_docs(cls) -> dict[str, str]:
    """Option descriptions from the ``Attributes:`` section of a config docstring."""
    lines = (cls.__doc__ or "").split("Attributes:", 1)[-1].splitlines()
    indent = min((len(x) - len(x.lstrip()) for x in lines if x.strip()), default=0)
    docs, name = {}, None
    for line in lines:
        m = re.match(r"^ {%d}(\w+): (.*)$" % indent, line)
        if m:
            name, docs[m.group(1)] = m.group(1), m.group(2).strip()
        elif name and line.strip():
            docs[name] += " " + line.strip()
    return {k: re.sub(r"``|:\w+:`~?([^`]*)`", lambda m: m.group(1) or "", v)
            for k, v in docs.items()}


if __name__ == "__main__":
    sys.exit(main())
