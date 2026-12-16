#!/usr/bin/env python3
"""ASCAL model-based loop — paper **cascade** (sound → border → complete).

Sequential tier cascade: try the sound model first (exploit), then the
border/split export, then complete. One FD call path and one GT rollout per
outer iteration. Shared implementation: ``loop_ascal_core``.

Useful flags: ``--track-version-space`` writes a ``<problem>.vshist.jsonl``
sidecar (t=0 + after every outer iteration); ``--fd-mode`` selects the FD preset.

This is the only DMPV entry point in this artifact; both reported DMPV arms
(``dmpv-opt``, ``dmpv-sat`` in ``experiments/launchers/run_arm.sh``) run through
it, differing only in ``--tiers`` and ``--terminate-on``.
"""
from __future__ import annotations

from loop_ascal_core import main


if __name__ == "__main__":
    main(interaction_mode="cascade")
