#!/usr/bin/env python3
"""Filesystem layout helpers for model-guided experiment batches.

Encodes runtime configuration in batch subdirectory names::

    results/<batch>/src=domains__h=lmcut__w=1.5__sfx=1__prn=1__g=1__sat=1/blocks/problem-00.log
    results/<batch>/src=domains__h=lmcut__w=1.5__.../blocks/problem-00.plan.json
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_ITERATIONS = 0  # <= 0 means no expansion cap: runs are time-bound
DEFAULT_SUFFIX_FAIL_BACKOFF = 3
DEFAULT_TIME_LIMIT_SEC = 3600.0

_WEIGHT_RE = re.compile(r"(?:^|__)w=(?P<w>[\d.]+)(?:__|$)")


@dataclass(frozen=True)
class RunConfig:
    """Runtime knobs that distinguish one experiment batch from another."""

    src: str
    heuristic: str
    weight: float
    suffix_planning: bool = True
    prune_by_incumbent: bool = True
    use_g_cost: bool = True
    suffix_satisficing: bool = True
    suffix_fail_backoff: int = DEFAULT_SUFFIX_FAIL_BACKOFF
    suffix_satisficing_bound: int = 15
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    time_limit_sec: float | None = DEFAULT_TIME_LIMIT_SEC
    monotone_heuristic: str = "auto"
    deferred_heuristic: bool = False
    rebuild_debounce: int = 0
    rebuild_warmup: int = 0
    mem_limit_gb: float | None = None
    trace: bool = False

    @classmethod
    def from_domains_root(
        cls,
        domains_root: Path,
        *,
        heuristic: str,
        weight: float,
        suffix_planning: bool = True,
        prune_by_incumbent: bool = True,
        use_g_cost: bool = True,
        suffix_satisficing: bool = True,
        suffix_fail_backoff: int = DEFAULT_SUFFIX_FAIL_BACKOFF,
        suffix_satisficing_bound: int = 15,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        time_limit_sec: float | None = DEFAULT_TIME_LIMIT_SEC,
        monotone_heuristic: str = "auto",
        deferred_heuristic: bool = False,
            rebuild_debounce: int = 0,
        rebuild_warmup: int = 0,
        mem_limit_gb: float | None = None,
        trace: bool = False,
    ) -> RunConfig:
        """Build a :class:`RunConfig` from a benchmarks root and the run's knobs.

        The source directory name is recorded so that batches run against different
        benchmark roots land in different output directories and cannot overwrite
        one another.
        """
        return cls(
            src=domains_root.expanduser().resolve().name,
            heuristic=heuristic,
            weight=float(weight),
            suffix_planning=suffix_planning,
            prune_by_incumbent=prune_by_incumbent,
            use_g_cost=use_g_cost,
            suffix_satisficing=suffix_satisficing,
            suffix_fail_backoff=suffix_fail_backoff,
            suffix_satisficing_bound=suffix_satisficing_bound,
            max_iterations=max_iterations,
            time_limit_sec=time_limit_sec,
            monotone_heuristic=monotone_heuristic,
            deferred_heuristic=deferred_heuristic,
            rebuild_debounce=rebuild_debounce,
            rebuild_warmup=rebuild_warmup,
            mem_limit_gb=mem_limit_gb,
            trace=trace,
        )

    def _flag(self, name: str, on: bool) -> str:
        """Render a boolean knob as the ``name=0``/``name=1`` fragment used in directory names."""
        return f"{name}={'1' if on else '0'}"

    def subdir(self) -> str:
        """Filesystem-safe batch directory name encoding this configuration."""
        parts = [
            f"src={self.src}",
            f"h={self.heuristic}",
            f"w={self.weight:g}",
            self._flag("sfx", self.suffix_planning),
            self._flag("prn", self.prune_by_incumbent),
            self._flag("g", self.use_g_cost),
            self._flag("sat", self.suffix_satisficing),
        ]
        if self.suffix_fail_backoff != DEFAULT_SUFFIX_FAIL_BACKOFF:
            parts.append(f"sfb={self.suffix_fail_backoff}")
        if self.suffix_satisficing_bound != 15:
            parts.append(f"sbound={self.suffix_satisficing_bound}")
        if self.max_iterations != DEFAULT_MAX_ITERATIONS:
            parts.append(f"mi={self.max_iterations}")
        if self.time_limit_sec is not None and self.time_limit_sec != DEFAULT_TIME_LIMIT_SEC:
            parts.append(f"tl={self.time_limit_sec:g}")
        if self.monotone_heuristic != "auto":
            parts.append(f"mono={self.monotone_heuristic}")
        if self.deferred_heuristic:
            parts.append("dh=1")
        if self.rebuild_debounce > 0:
            parts.append(f"rdb={self.rebuild_debounce}")
            if self.rebuild_warmup > 0:
                parts.append(f"rwu={self.rebuild_warmup}")
        if self.mem_limit_gb is not None:
            parts.append(f"mem={self.mem_limit_gb:g}")
        if self.trace:
            parts.append("trace=1")
        return "__".join(parts)

    def to_json_dict(self) -> dict[str, Any]:
        """This configuration as a plain dict, for the ``run_config.json`` manifest."""
        return asdict(self)


def parse_weight_from_batch_dir(name: str) -> float | None:
    """Extract WA* weight from a batch directory name."""
    match = _WEIGHT_RE.search(name)
    return float(match.group("w")) if match else None


def has_domain_log_children(path: Path) -> bool:
    """True when ``path`` contains ``<domain>/*.log`` grandchildren."""
    if not path.is_dir():
        return False
    return any(
        child.is_dir() and any(child.glob("*.log"))
        for child in path.iterdir()
    )


def is_run_batch_dir(path: Path) -> bool:
    """True for encoded config batch folders under a results root."""
    return path.is_dir() and path.name.startswith("src=") and has_domain_log_children(path)


def discover_run_batch_dirs(results_base: Path) -> list[Path]:
    """Return sorted batch directories under a results root."""
    if not results_base.is_dir():
        return []
    return sorted(
        (p for p in results_base.iterdir() if is_run_batch_dir(p)),
        key=lambda p: p.name,
    )


def write_run_manifest(config: RunConfig, batch_dir: Path) -> Path:
    """Write ``run_config.json`` once per batch directory."""
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest = batch_dir / "run_config.json"
    if not manifest.is_file():
        manifest.write_text(
            json.dumps(config.to_json_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return manifest
