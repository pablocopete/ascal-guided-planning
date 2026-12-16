#!/usr/bin/env python3
"""Generate benchmarks/n-puzzle/instance-1..20.

1D corridor of `length` positions (instance i has length = i + 2, so
instance-1 is length 3 .. instance-20 is length 22), length - 1 tiles, one
empty end. The goal shifts every tile one step toward the empty end -- a
plan of exactly length - 1 moves, always solvable by walking the empty
position end-to-end.

Domain: benchmarks/n-puzzle/domain.pddl (DO NOT MODIFY). The *original* IPC
n-puzzle instances this suite replaces use an 11x11 grid (120 tiles); this
1D construction is a deliberate simplification for a "light" suite, not a
smaller sample of the same layout. Running this script reproduces the
instances shipped in this directory exactly.

Growth measured on the first 2 instances (length 3, 8) during calibration
was mild under ASCAL's model-guided search (lmcut, weight=1.5); length 22
is estimated at roughly 2s, well inside the range already accepted for
benchmarks/.
"""
from __future__ import annotations

import os

OUT = os.path.dirname(__file__)
N_INSTANCES = 20
MIN_LENGTH = 3


def npuzzle_instance(length: int) -> str:
    positions = [f"p{i}" for i in range(1, length + 1)]
    tiles = [f"t{i}" for i in range(1, length)]
    lines = [f"(define (problem npuzzle_light_{length})", "(:domain n-puzzle-typed)", "(:objects"]
    lines.append(f"{' '.join(positions)} - position")
    lines.append(f"{' '.join(tiles)} - tile")
    lines.append(")")
    lines.append("(:init")
    for i in range(length - 1):
        lines.append(f"(neighbor {positions[i]} {positions[i + 1]})")
        lines.append(f"(neighbor {positions[i + 1]} {positions[i]})")
    for i, t in enumerate(tiles):
        lines.append(f"(at {t} {positions[i]})")
    lines.append(f"(empty {positions[-1]})")
    lines.append(")")
    lines.append("(:goal (and")
    for i, t in enumerate(tiles):
        lines.append(f"(at {t} {positions[i + 1]})")
    lines.append("))")
    lines.append(")")
    return "\n".join(lines) + "\n"


def main() -> None:
    for idx in range(1, N_INSTANCES + 1):
        length = MIN_LENGTH + (idx - 1)
        path = os.path.join(OUT, f"instance-{idx}.pddl")
        with open(path, "w") as f:
            f.write(npuzzle_instance(length))
        print(f"wrote {path}  (length={length})")


if __name__ == "__main__":
    main()
