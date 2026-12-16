#!/usr/bin/env python3
"""Generate benchmarks/floortile/instance-1..20.

Single column of `n` tiles (instance i has n = i + 1, so instance-1 is a
2-tile column .. instance-20 is 21 tiles). The robot starts at the bottom
tile carrying white and climbs to the top, painting each tile via
paint-down right after leaving it -- the plan scales as 2 * (n - 1) actions.
The topmost tile is deliberately excluded from the goal: no action in this
domain can paint the tile a robot currently occupies (paint-up/paint-down
only reach the tile above/below), so a column's own terminus can never be a
goal tile.

Domain: benchmarks/floortile/domain.pddl (DO NOT MODIFY). That file
declares `(:functions (total-cost))`, which no action reads or writes;
ASCAL's SequentialSimulator engine rejects numeric fluents outright
(unlike raw unified_planning's OneshotPlanner+FD path, which only warns).
This generator's problems never assign it an initial value -- fine for FD,
but running these through ASCAL needs a domain copy with `:functions`
stripped (mirroring del_numeric_fluents(), already used for OLAM elsewhere
in this project) rather than editing the shared baseline domain file.

Growth measured on the first 2 instances (n=2, 7) during calibration was
mild under ASCAL's model-guided search (lmcut, weight=1.5); n=21 is
estimated at roughly 15s, well inside the range already accepted for
benchmarks/.
"""
from __future__ import annotations

import os

OUT = os.path.dirname(__file__)
N_INSTANCES = 20
MIN_TILES = 2


def floortile_instance(n_tiles: int) -> str:
    tiles = [f"tile{i}" for i in range(1, n_tiles + 1)]
    lines = [f"(define (problem floortile_light_{n_tiles})", "(:domain floor-tile)", "(:objects"]
    lines.append(f"{' '.join(tiles)} - tile")
    lines.append("robot0 - robot")
    lines.append("white - color")
    lines.append(")")
    lines.append("(:init")
    lines.append("(robot-at robot0 tile1)")
    lines.append("(robot-has robot0 white)")
    lines.append("(available-color white)")
    for i in range(n_tiles - 1):
        lines.append(f"(up {tiles[i + 1]} {tiles[i]})")
        lines.append(f"(down {tiles[i]} {tiles[i + 1]})")
    for t in tiles[1:]:
        lines.append(f"(clear {t})")
    lines.append(")")
    lines.append("(:goal (and")
    for t in tiles[:-1]:
        lines.append(f"(painted {t} white)")
    lines.append("))")
    lines.append(")")
    return "\n".join(lines) + "\n"


def main() -> None:
    for idx in range(1, N_INSTANCES + 1):
        n_tiles = MIN_TILES + (idx - 1)
        path = os.path.join(OUT, f"instance-{idx}.pddl")
        with open(path, "w") as f:
            f.write(floortile_instance(n_tiles))
        print(f"wrote {path}  (tiles={n_tiles})")


if __name__ == "__main__":
    main()
