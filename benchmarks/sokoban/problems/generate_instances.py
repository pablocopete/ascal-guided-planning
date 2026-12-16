#!/usr/bin/env python3
"""Generate benchmarks/sokoban/instance-1..20.

1D corridor of `length` locations (instance i has length = i + 2, so
instance-1 is length 3 .. instance-20 is length 22). The robot pushes a
single box from l1 to the far end l{length-1} -- a plan of exactly
length - 2 pushes.

Domain: benchmarks/sokoban/domain.pddl (DO NOT MODIFY).

Growth measured on the first 2 instances (length 3, 8) during calibration
looked roughly cubic under ASCAL's model-guided search (lmcut, weight=1.5)
-- steeper than most of the other light domains, and based on only 2 data
points, so treat the estimate with more caution than the others. Length 22
is estimated at roughly 26s, inside the range already accepted for
benchmarks/, but worth spot-checking the largest
instance before trusting the whole suite for a real run.
"""
from __future__ import annotations

import os

OUT = os.path.dirname(__file__)
N_INSTANCES = 20
MIN_LENGTH = 3


def sokoban_instance(length: int) -> str:
    locs = [f"l{i}" for i in range(length)]
    lines = [f"(define (problem sokoban_light_{length})", "(:domain typed-sokoban)", "(:objects"]
    lines.append(f"{' '.join(locs)} - LOC")
    lines.append("right left - DIR")
    lines.append("box0 - BOX")
    lines.append(")")
    lines.append("(:init")
    for i in range(length - 1):
        a, b = locs[i], locs[i + 1]
        lines.append(f"(adjacent {a} {b} right)")
        lines.append(f"(adjacent {b} {a} left)")
    lines.append("(at-robot l0)")
    lines.append("(at box0 l1)")
    for i in range(length):
        if i != 1:
            lines.append(f"(clear {locs[i]})")
    lines.append(")")
    lines.append(f"(:goal (at box0 {locs[-1]}))")
    lines.append(")")
    return "\n".join(lines) + "\n"


def main() -> None:
    for idx in range(1, N_INSTANCES + 1):
        length = MIN_LENGTH + (idx - 1)
        path = os.path.join(OUT, f"instance-{idx}.pddl")
        with open(path, "w") as f:
            f.write(sokoban_instance(length))
        print(f"wrote {path}  (length={length})")


if __name__ == "__main__":
    main()
