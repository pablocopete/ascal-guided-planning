#!/usr/bin/env python3
"""Generate benchmarks/gold-miner/instance-1..20.

Corridor of `length` locations (instance i has length = i + 2, so instance-1
is length 3 .. instance-20 is length 22). loc0 holds the robot and a laser;
loc1..loc{length-2} are blocked by soft-rock; loc{length-1} is already clear
and holds the gold. The laser is reusable (fire-laser does not consume
holds-laser), so one pickup clears every obstacle on the way -- the plan
scales as roughly 2 * length actions (pickup, then a fire-laser+move pair
per blocked location, then a final move, putdown, and pick-gold).

Domain: benchmarks/gold-miner/domain.pddl (DO NOT MODIFY).

Growth measured on the first 2 instances (length 3, 8) during calibration
was close to linear in wall time under ASCAL's model-guided search
(lmcut, weight=1.5); length 22 is estimated at roughly 45s, well inside the
range already accepted for benchmarks/.
"""
from __future__ import annotations

import os

OUT = os.path.dirname(__file__)
N_INSTANCES = 20
MIN_LENGTH = 3


def goldminer_instance(length: int) -> str:
    locs = [f"loc{i}" for i in range(length)]
    lines = [f"(define (problem goldminer_light_{length})", "(:domain gold-miner-typed)", "(:objects"]
    lines.append(f"{' '.join(locs)} - LOC")
    lines.append(")")
    lines.append("(:init")
    lines.append("(arm-empty)")
    for i in range(length - 1):
        lines.append(f"(connected {locs[i]} {locs[i + 1]})")
    lines.append(f"(laser-at {locs[0]})")
    lines.append(f"(clear {locs[0]})")
    for i in range(1, length - 1):
        lines.append(f"(soft-rock-at {locs[i]})")
    lines.append(f"(clear {locs[-1]})")
    lines.append(f"(gold-at {locs[-1]})")
    lines.append(f"(robot-at {locs[0]})")
    lines.append(")")
    lines.append("(:goal (holds-gold))")
    lines.append(")")
    return "\n".join(lines) + "\n"


def main() -> None:
    for idx in range(1, N_INSTANCES + 1):
        length = MIN_LENGTH + (idx - 1)
        path = os.path.join(OUT, f"instance-{idx}.pddl")
        with open(path, "w") as f:
            f.write(goldminer_instance(length))
        print(f"wrote {path}  (length={length})")


if __name__ == "__main__":
    main()
