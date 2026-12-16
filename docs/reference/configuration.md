# Configuration

Each algorithm has one configuration class. The presets are instances of it with
the AAAI-27 settings; any field can be overridden:

```python
from ascal_guided_planning import DHAStar, DHAStarConfig, DMPV, DMPVConfig

DHAStar.optimal(heuristic="hmax", post_run_checks=False)     # preset + overrides
DHAStar(DHAStarConfig(heuristic="hff", weight=2.0))           # from scratch
DMPV.satisficing(planner="lama", planner_time_limit="60s")
```

Invalid values raise `ValueError` when the configuration is created; misspelled
option names raise `TypeError`. From the command line, list the options with
`ascal-guided-planning options dmpv` and set them with `--set OPTION=VALUE`.

## Presets

| Preset | Paper | Settings |
|---|---|---|
| `DMPV.satisficing()` | DMPV-sat | `tiers=("sound","border","complete")`, `terminate_on="first-goal"`, `planner="lama-first"` |
| `DMPV.optimal()` | DMPV-opt | `tiers=("border","complete")`, `terminate_on="hybrid-optimal"`, `planner="hff"`; the paper also set `certify_time_limit="900"` |
| `DHAStar.satisficing()` | DH-A\*-sat | `heuristic="hff"`, `use_g_cost=False` |
| `DHAStar.optimal()` | DH-A\*-opt | `heuristic="lmcut"`, `weight=1.0` |

## DMPV

::: ascal_guided_planning.DMPVConfig
    options:
      show_root_heading: false
      members: false

::: ascal_guided_planning.DMPVExperimental
    options:
      members: false

## DH-A\*

::: ascal_guided_planning.DHAStarConfig
    options:
      show_root_heading: false
      members: false

## Planner presets (DMPV `planner`)

`"lama-first"`, `"lama"`, `"hff"`, `"fdss-2023"`, `"lmcut"`, `"bjolp"` and the
other names in `ascal_guided_planning.algorithms.dmpv.PLANNER_PRESETS` are Fast
Downward configurations of `up-fast-downward==0.5.2`. For anything else, use
`planner_alias` / `planner_search` (Fast Downward) or `planner_engine` (another
Unified Planning planner).
