# Command line

Installing the package provides `ascal-guided-planning` (also available as
`python -m ascal_guided_planning`).

## `solve`

```text
ascal-guided-planning solve DOMAIN PROBLEM [options]
```

Learns the action model of a PDDL task by executing actions in a simulator built
from `DOMAIN` (the algorithm never reads its preconditions or effects) and finds
a plan.

| Option | Meaning |
|---|---|
| `-a, --algorithm {dmpv,dh-astar}` | algorithm (default `dmpv`) |
| `-p, --preset {satisficing,optimal}` | preset (default `satisficing`) |
| `-t, --time-limit SECONDS` | wall-clock limit (default: none) |
| `--set OPTION=VALUE` | override a configuration option; repeatable |
| `--log FILE` | write a detailed run log |
| `--plan-out FILE` | write the plan, one `(action args)` per line |
| `--model-out FILE` | write a learned model as a PDDL domain |
| `--model {sound,upper_border,complete}` | which model `--model-out` writes (default `sound`) |
| `--json` | print the result as JSON |
| `-v, --verbose` | print progress |

Exit status: `0` solved, `1` not solved, `2` usage error.

`--set` values: `true`/`false`, `none`, numbers, and strings are recognised;
list-valued options take commas (`--set tiers=sound,complete`).

Examples:

```bash
ascal-guided-planning solve domain.pddl problem.pddl
ascal-guided-planning solve domain.pddl problem.pddl -a dh-astar -p optimal -t 600 --json
ascal-guided-planning solve domain.pddl problem.pddl --set planner=lama --set post_run_checks=false
```

## `options`

```text
ascal-guided-planning options {dmpv,dh-astar}
```

Lists every configuration option with its value in the satisficing and optimal
presets and a short description.
