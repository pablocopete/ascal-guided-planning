"""Regenerate every figure of the paper from the shipped logs.

    python experiments/aaai27/figures/make_figures.py   # writes *.pdf (+ 300 dpi PNG) here

Inputs (nothing derived or hand-edited):
  experiments/aaai27/results/dh_astar_opt   DH-A*-opt
  experiments/aaai27/results/dh_astar_sat   DH-A*-sat
  experiments/aaai27/results/dmpv_opt       DMPV-opt
  experiments/aaai27/results/dmpv_sat       DMPV-sat (LAMA)
  baselines/blind/results                   blind
  baselines/olam_plus/results               OLAM+
  baselines/noam/*.csv                      NOAM

Environment: RESULTS_DIR replaces experiments/aaai27/results (e.g. the
RESULTS_ROOT of your own run_arm.sh reruns, one sub-folder per arm as above);
FIG_DIR replaces the output folder.

Satisficing figures time DH-A* at its first published plan and every other system
at termination; interactions count every simulator call, failures included.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")


import csv
import os
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# --- repo root -------------------------------------------------------------
REPO = Path(__file__).resolve().parents[3]

EXP = Path(os.environ.get("RESULTS_DIR", REPO / "experiments" / "aaai27" / "results"))
BASE = REPO / "baselines"
FIG = Path(os.environ.get("FIG_DIR", Path(__file__).resolve().parent))
FIG.mkdir(parents=True, exist_ok=True)

# Result roots, one per system. On-disk names differ from the paper labels in
# SYSTEMS; each system's logs sit beside the code that produced them.
DH_DIR = EXP
DMVP_DIR = EXP / "dmpv_sat"          # LAMA (lama-first)
DMVP_OPT_DIR = EXP / "dmpv_opt"
BLIND_DIR = BASE / "blind" / "results"
OLAM_DIR = BASE / "olam_plus" / "results"
NOAM_DIR = BASE / "noam"

DOMAINS = (
    "blocks", "driverlog", "miconic", "satellite",
    "floortile", "gold-miner", "n-puzzle", "sokoban",
)
N_GRID_ROWS, N_GRID_COLS = 3, 3

# On-disk / CSV domain keys → paper-facing panel and legend labels.
DOMAIN_LABEL = {
    "blocks": "blocksworld",
}


def domain_label(domain: str) -> str:
    return DOMAIN_LABEL.get(domain, domain)

# Canonical keys — used in ALL, SYS_COLOR, COVERAGE_LW, and figure subsets.
SYSTEMS = ("DMVP-sat", "DH-A*-sat", "OLAM", "NOAM", "DH-A*-opt", "blind")
# DMVP-opt is optimal-only (not in the 3×3 grid); included in inventory + optimal figures.
INVENTORY_SYSTEMS = SYSTEMS + ("DMVP-opt",)
# DH-A* arms publish an anytime incumbent → dashed "first incumbent" curve.
DH_SYSTEMS = ("DH-A*-opt", "DH-A*-sat")
DH_ARM_DIRS = {
    "DH-A*-opt": "dh_astar_opt",
    "DH-A*-sat": "dh_astar_sat",
}

# Okabe-Ito / colourblind-safe palette.
SYS_COLOR = {
    "DH-A*-opt": "#003F7F",     # same DH-A* blue as -sat (one hue across figures)
    "DH-A*-sat": "#003F7F",     # dark blue (greedy satisficing)
    "DMVP-sat": "#56B4E9",      # light blue (model-based satisficing)
    "DMVP-opt": "#56B4E9",      # same blue as DMVP-sat
    "OLAM": "#E69F00",          # orange
    "NOAM": "#D55E00",          # vermillion
    "blind": "#666666",         # mid gray — separable from DH-A* navy in colour and print
}


@dataclass
class Row:
    system: str
    domain: str
    problem: str
    solved: bool
    wall: float | None = None        # termination / solve wall-clock time
    first_wall: float | None = None  # DH-A* first published incumbent only
    plan_cost: float | None = None
    first_cost: float | None = None
    interactions: float | None = None


def truthy(v) -> bool:
    return str(v).lower() in ("true", "1", "yes")


def fnum(v):
    try:
        return None if v in ("", None) else float(v)
    except (TypeError, ValueError):
        return None


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


print("figures ->", os.path.relpath(FIG))

# ===========================================================================
# ---------------------------------------------------------------------------
# Loaders — every arm reduced to the same `Row` shape
# ---------------------------------------------------------------------------

def _norm_problem(stem: str) -> str:
    return Path(stem).stem.replace(".pddl", "")


def _json_tags(text: str) -> dict:
    """Every `[tag] {json}` line in a run log, keyed by tag."""
    tags: dict = {}
    for m in re.finditer(r"^\[([^\]]+)\]\s*(\{.*\})\s*$", text, re.M):
        try:
            tags[m.group(1)] = json.loads(m.group(2))
        except json.JSONDecodeError:
            continue
    return tags


def _json_array_tag(text: str, tag: str) -> list:
    """`[tag] [ ... ]` — JSON *arrays*, which `_json_tags` (objects only) skips."""
    m = re.search(rf"^\[{re.escape(tag)}\]\s*(\[.*\])\s*$", text, re.M)
    if not m:
        return []
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return []


def parse_dh_log(path: Path, system: str) -> Row:
    """One DH-A* run log (`loop_mono_weighted.py`)."""
    text = path.read_text(errors="replace")
    tags = _json_tags(text)
    mg = tags.get("model_guided") or {}
    stats = tags.get("stats") or {}
    solved = mg.get("outcome") == "SOLVED" or str(mg.get("stop_reason", "")).lower() == "goal"
    wall = fnum(mg.get("wall_time_sec"))

    # Time of the first published incumbent — the timestamp the satisficing
    # figures plot. It lives in `[incumbent_history]`, a JSON *array* of
    # per-incumbent records; these drivers never write the scalar
    # `first_incumbent_elapsed_sec`. No fallback to `wall`: silently plotting
    # the termination time as the first incumbent is exactly the error this
    # replaces, so a missing history must fail the assertion below instead.
    history = _json_array_tag(text, "incumbent_history")
    first = fnum(history[0].get("elapsed")) if history else None

    return Row(
        system=system,
        domain=path.parent.name,
        problem=path.stem,
        solved=solved,
        wall=wall,
        first_wall=first if solved else None,
        plan_cost=fnum(mg.get("plan_cost")),
        first_cost=fnum(stats.get("first_incumbent_cost") or mg.get("plan_cost")) if solved else None,
        interactions=fnum(stats.get("simulator_probes")),
    )


def load_dh_logs(root: Path, system: str) -> list[Row]:
    return [
        parse_dh_log(log, system)
        for dom in DOMAINS
        if (root / dom).is_dir()
        for log in sorted((root / dom).glob("*.log"))
    ]


def _dmvp_domain_log_dirs(root: Path) -> list[tuple[str, Path]]:
    """Per-domain log directories under a DMVP results root: `root/<domain>/`."""
    return [(dom, root / dom) for dom in DOMAINS if (root / dom).is_dir()]


def load_dmvp_logs(root: Path, system: str = "DMVP-sat") -> list[Row]:
    """DMVP cascade runs (`loop_ascal_cascade.py`, tiers sound,border,complete).

    Interactions come from the `[interactions]` tag (`gt_action_attempts`) when
    present; older logs in this format lack it, so they fall back to the
    convention of total demos processed (positive + negative).
    """
    out: list[Row] = []
    for dom, ddir in _dmvp_domain_log_dirs(root):
        for log in sorted(ddir.glob("*.log")):
            text = log.read_text(errors="replace")
            tags = _json_tags(text)
            wall, goal = None, False
            m = re.search(
                r"wall ([0-9.]+)s\s+\(outer iterations=\d+, "
                r"stop_reason='([^']+)', goal_reached=(True|False)\)",
                text,
            )
            if m:
                wall, goal = float(m.group(1)), m.group(3) == "True"

            inter = fnum((tags.get("interactions") or {}).get("gt_action_attempts"))
            if inter is None and (demos := tags.get("demos_processed")):
                inter = demos.get("positive_total", 0) + demos.get("negative_total", 0)

            pv = tags.get("plan_validation") or {}
            out.append(
                Row(
                    system=system,
                    domain=dom,
                    problem=log.stem,
                    solved=goal,
                    wall=wall,
                    plan_cost=fnum(pv.get("plan_length")),
                    interactions=fnum(inter),
                )
            )
    return out


def load_blind_logs(root: Path) -> list[Row]:
    """Blind UCS attempt-all on the GT simulator (`run_blind_attempt_all.py`).

    `[ucs]` is a pretty-printed multi-line JSON object, so it needs its own
    brace-matched extraction rather than the one-line `_json_tags` pattern.
    """
    out: list[Row] = []
    for dom in DOMAINS:
        ddir = root / dom
        if not ddir.is_dir():
            continue
        for log in sorted(ddir.glob("*.log")):
            text = log.read_text(errors="replace")
            ucs = {}
            m = re.search(r"^\[ucs\]\s*\n(\{[\s\S]*?\n\})", text, re.M)
            if m:
                try:
                    ucs = json.loads(m.group(1))
                except json.JSONDecodeError:
                    ucs = {}
            gt = _json_tags(text).get("gt_replay") or {}
            goal = bool(gt.get("goal_reached")) if gt else bool(
                ucs.get("goal_reached") or ucs.get("outcome") == "SOLVED"
            )
            out.append(
                Row(
                    system="blind",
                    domain=dom,
                    problem=log.stem,
                    solved=goal,
                    wall=fnum(ucs.get("wall_time_sec")),
                    plan_cost=fnum(ucs.get("optimal_cost")),
                    interactions=fnum(ucs.get("gt_action_attempts")),
                )
            )
    return out


def load_olam_csv(path: Path) -> list[Row]:
    out = []
    for r in load_csv(path):
        if r.get("domain") not in DOMAINS:
            continue
        cost = fnum(r.get("plan_cost")) or fnum(r.get("post_plan_cost")) or fnum(r.get("plan_length"))
        out.append(
            Row(
                system="OLAM",
                domain=r["domain"],
                problem=_norm_problem(r.get("problem", "")),
                solved=truthy(r.get("solved")),
                wall=fnum(r.get("total_time_sec")),
                plan_cost=cost,
                interactions=fnum(r.get("interactions")),
            )
        )
    return out


def load_olam_plus_csv(path: Path) -> list[Row]:
    """OLAM+ summary (``baselines/olam_plus/scripts/olam_plus.py``)."""
    return [
        Row(system="OLAM", domain=r["domain"], problem=r["problem"], solved=truthy(r["solved"]),
            wall=fnum(r["wall_sec"]), plan_cost=fnum(r["plan_length"]),
            interactions=fnum(r["interactions"]))
        for r in load_csv(path) if r.get("domain") in DOMAINS
    ]


def load_noam_csv(path: Path) -> list[Row]:
    """NOAM summary CSV.

    Under `--protocol cascade-loop`, `solved` is decided inside NOAM's own tier
    cascade, *before* the post-loop optimal replan (a reported diagnostic only),
    so `learning_time_sec` is NOAM's own wall time. learn-then-plan instead needs
    that replan to solve at all, so it keeps `total_time_sec`.
    """
    out = []
    for r in load_csv(path):
        if r.get("domain") not in DOMAINS:
            continue
        cost = fnum(r.get("plan_cost")) or fnum(r.get("post_plan_cost")) or fnum(r.get("plan_length"))
        wall = fnum(r.get("learning_time_sec") if r.get("protocol") == "cascade-loop"
                    else r.get("total_time_sec"))
        out.append(
            Row(
                system="NOAM",
                domain=r["domain"],
                problem=_norm_problem(r.get("problem", "")),
                solved=truthy(r.get("solved")),
                wall=wall,
                plan_cost=cost,
                interactions=fnum(r.get("interactions")),
            )
        )
    return out


# --- assemble --------------------------------------------------------------
NOAM_CSVS = ("noam_new_suite_summary.csv", "noam_ipc_summary.csv")  # light + IPC halves
for _name in NOAM_CSVS:  # a missing file would silently load as zero rows
    assert (NOAM_DIR / _name).is_file(), f"missing NOAM csv: {_name}"

ALL: dict[str, list[Row]] = {
    **{s: load_dh_logs(DH_DIR / DH_ARM_DIRS[s], s) for s in DH_ARM_DIRS},
    "OLAM": load_olam_plus_csv(Path(os.environ.get("OLAM_PLUS_CSV", OLAM_DIR / "olam_plus_summary.csv"))),
    "NOAM": [r for n in NOAM_CSVS for r in load_noam_csv(NOAM_DIR / n)],
    "blind": load_blind_logs(BLIND_DIR),
    "DMVP-sat": load_dmvp_logs(DMVP_DIR),
    "DMVP-opt": load_dmvp_logs(DMVP_OPT_DIR, system="DMVP-opt"),
}

# A solved DH-A* run with no first-incumbent timestamp would silently vanish
# from the satisficing curves, so fail loudly rather than draw a short curve.
_no_first = [
    f"{s}:{r.domain}/{r.problem}"
    for s in DH_ARM_DIRS for r in ALL[s] if r.solved and r.first_wall is None
]
assert not _no_first, f"solved DH-A* runs without [incumbent_history]: {_no_first[:5]}"

print("=== Inventory (solved / present) by domain ===")
print(f"{'domain':12s}" + "".join(f"{s:>14s}" for s in INVENTORY_SYSTEMS))
for d in DOMAINS:
    cells = []
    for s in INVENTORY_SYSTEMS:
        rows = [r for r in ALL[s] if r.domain == d]
        cells.append(f"{sum(r.solved for r in rows)}/{len(rows)}" if rows else "—")
    print(f"{d:12s}" + "".join(f"{c:>14s}" for c in cells))
totals = [f"{sum(r.solved for r in ALL[s])}/{len(ALL[s])}" for s in INVENTORY_SYSTEMS]
print(f"{'TOTAL':12s}" + "".join(f"{t:>14s}" for t in totals))

# ===========================================================================
# ---------------------------------------------------------------------------
# Coverage vs. time — 3x3 step curves (log x, integer y)
# ---------------------------------------------------------------------------
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

X_MIN, X_MAX = 0.05, 3600.0     # x range (s); X_MIN also floors sub-0.05 s solves
PER_DOMAIN_MAX = 20             # instances per domain panel
AAAI_COLUMNWIDTH = 3.3125       # \columnwidth (in), aaai2026.sty two-column letter
AAAI_TEXTWIDTH = 7.0            # \textwidth  (in), i.e. figure* spanning both columns
AAAI_BODY_PT = 10.0             # aaai2026.sty body text size
FIG_BODY_PT = 9.0               # figure labels — slightly below body for dense 3×3 grid
# Vertical gap between 3×3 rows — keep domain titles off the x tick labels above.
# Wide grids get a larger fraction because their panels are shorter in absolute
# terms (COVERAGE_HEIGHT["wide"] < ["column"]); a shared value either crowds the
# column titles or wastes space on the wide grid.
COVERAGE_HSPACE = {"column": 0.42, "wide": 0.55}
COVERAGE_HEIGHT = {"column": 2.65, "wide": 2.30}
# Shared 3×3-grid margins (`plot_coverage_vs_time`) — the single source of truth
# for the per-domain panel size that the aggregate 1×2 figure matches.
COVERAGE_GRID_LEFT = {"column": 0.092, "wide": 0.078}
COVERAGE_GRID_RIGHT = 0.997
COVERAGE_GRID_BOTTOM = {"column": 0.21, "wide": 0.24}
COVERAGE_GRID_TOP = 0.94
COVERAGE_GRID_WSPACE = 0.04
AGG_COVERAGE_HEIGHT = {"column": 1.50, "wide": 1.32}
COVERAGE_YLABEL_PAD = 6  # points between y tick labels and axis title
COVERAGE_XTICK_PAD = 1.7  # tiny gap between x tick numbers and axis title
COVERAGE_SUPXLABEL_Y = {"column": 0.012, "wide": 0.018, "agg": 0.014}
TOTAL_INSTANCES = len(DOMAINS) * PER_DOMAIN_MAX

# (linewidth, z-order) per system. System identity is carried by COLOUR alone,
# because the dash pattern is reserved for the event (termination vs. first
# incumbent). Our configs are drawn thicker and above the baselines.
COVERAGE_LW = {
    "DH-A*-opt": (1.3, 8),
    "DH-A*-sat": (1.3, 6),
    "OLAM": (1.0, 4),
    "NOAM": (1.0, 4),
    "blind": (1.0, 3),
    "DMVP-sat": (1.0, 4),
    "DMVP-opt": (1.0, 5),
}
SATISFICING_SYSTEMS = ("DMVP-sat", "DH-A*-sat", "OLAM", "NOAM")
OPTIMAL_SYSTEMS = ("DH-A*-opt", "DMVP-opt", "blind")
OPTIMAL_LEGEND_SYSTEMS = ("DMVP-opt", "DH-A*-opt", "blind")  # legend/notes only; plot order stays OPTIMAL_SYSTEMS
# DH-A*-sat logs carry both first-incumbent and termination times; satisficing
# figures use the former. DMVP-sat already reports first-goal time as `wall`.
SATISFICING_USE_FIRST_INCUMBENT = ("DH-A*-sat",)


def _coverage_legend_systems(systems: tuple[str, ...]) -> tuple[str, ...]:
    """Legend (and annotation) order; plot draw order stays `systems`."""
    return OPTIMAL_LEGEND_SYSTEMS if systems == OPTIMAL_SYSTEMS else systems


# Internal keys stay DMVP-*; paper legends / axis captions show DMPV-*.
SYS_LABEL = {
    "DMVP-sat": "DMPV-sat",
    "DMVP-opt": "DMPV-opt",
}


def system_label(system: str) -> str:
    """Paper-facing name for legends and axis captions."""
    return SYS_LABEL.get(system, system)


def _coverage_walls(system: str, rows, figure_kind: str) -> list[float]:
    """Pick the single timestamp plotted for this system in this figure."""
    if figure_kind in ("satisficing", "all") and system in SATISFICING_USE_FIRST_INCUMBENT:
        return _sorted_walls(rows, "first_wall")
    return _sorted_walls(rows, "wall")


def paper_rc(body_pt: float = AAAI_BODY_PT) -> dict:
    """rcParams for a figure exported at its final printed size (no rescaling).

    Every text element is set to `body_pt` — the AAAI body size — so labels in
    the figure read at the same size as the surrounding prose. This only works
    because the figure is exported at its final width (scale factor 1.0).
    """
    return {
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": body_pt,
        "axes.labelsize": body_pt,
        "axes.titlesize": body_pt,
        "xtick.labelsize": body_pt,
        "ytick.labelsize": body_pt,
        "legend.fontsize": body_pt,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.minor.size": 1.0,
        "grid.linewidth": 0.35,
        "pdf.fonttype": 42,  # Type 42/TrueType, never Type 3 (AAAI requirement)
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }


def savefig_exact(
    fig,
    name: str,
    *,
    preview_dir: Path | None = None,
    preview_dpi: int = 150,
    fixed_size: bool = False,
) -> Path:
    """Save PDF + 300 dpi PNG to FIG/; optional low-dpi notebook preview PNG.

    By default uses `bbox_inches="tight"` so outer labels are not clipped.
    Pass `fixed_size=True` to emit the exact `figsize` (same page size for
    paired figures such as satisficing / optimal 3×3 grids).

    We do **not** call `tight_layout()`: these figures place a shared
    `fig.legend` via `subplots_adjust`, which `tight_layout` would overwrite.
    """
    stem = Path(name).stem
    pdf, png = FIG / f"{stem}.pdf", FIG / f"{stem}.png"
    save_kw: dict = {}
    if not fixed_size:
        save_kw = {"bbox_inches": "tight", "pad_inches": 0.02}
    fig.savefig(pdf, **save_kw)
    fig.savefig(png, dpi=300, **save_kw)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview = preview_dir / f"{stem}.png"
        fig.savefig(preview, dpi=preview_dpi, **save_kw)
        print("preview", preview)
    plt.show()
    print("wrote", os.path.relpath(pdf), "+", png.name)
    return pdf


def _sorted_walls(rows, attr: str) -> list[float]:
    """Solve times for one system, sorted — the x of the coverage step curve."""
    return sorted(
        max(float(w), X_MIN) for w in (getattr(r, attr) for r in rows) if w is not None
    )


def _step_coverage(ax, walls, *, color, ls, lw, z, alpha=1.0) -> int:
    if not walls:
        return 0
    ax.step(
        walls + [X_MAX],
        list(range(1, len(walls) + 1)) + [len(walls)],
        where="post", color=color, ls=ls, lw=lw, zorder=z, alpha=alpha,
    )
    return len(walls)


def _fit_top_to_legend(fig, leg, height_in: float, body_pt: float) -> float:
    """Top of the axes area: just below the legend, leaving room for the titles.

    The gap above the panels is measured from the rendered legend rather than
    fixed, so a one-row legend leaves more room for the grid than a wrapped one.
    `leg` may be a single Legend or a list (e.g. side-by-side legend group) —
    the binding constraint is whichever one sits lowest.
    """
    fig.canvas.draw()
    legends = leg if isinstance(leg, (list, tuple)) else (leg,)
    inv = fig.transFigure.inverted()
    y0 = min(l.get_window_extent().transformed(inv).y0 for l in legends)
    title_in = body_pt / 72.0 * 0.72  # panel titles sit just under the legend
    return y0 - title_in / height_in


def _fit_top_to_titles(fig, axes, height_in: float, top: float) -> float:
    """Lower `top` until the tallest panel title fits inside the canvas.

    With `bbox_inches="tight"` titles are usually kept, but we still shrink
    `top` so panel titles sit cleanly under the shared legend.
    """
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    overflow = max(
        (ax.title.get_window_extent().transformed(inv).y1
         for ax in axes if ax.get_title()),
        default=0.0,
    ) - 1.0
    margin = 1.5 / 72.0 / height_in  # 1.5 pt of breathing room above the title
    return top - overflow - margin if overflow > -margin else top


def _add_coverage_xlabel(fig, axes, *, body_pt: float, row: int = -1) -> None:
    """Shared x-title placed *after* layout, clear of bottom-row tick labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    bottom_row = axes[row]
    panels = [ax for ax in bottom_row if ax.axison and ax.get_visible()]
    if not panels:
        panels = [ax for ax in bottom_row if ax.get_visible()]
    # Measure rendered $10^k$ labels — font-size guesses undershoot mathtext height.
    tick_y0s = []
    for ax in panels:
        for label in ax.get_xticklabels():
            if not label.get_visible() or not label.get_text():
                continue
            tick_y0s.append(label.get_window_extent(renderer=renderer).transformed(inv).y0)
    ticks_y0 = min(tick_y0s) if tick_y0s else min(ax.get_position().y0 for ax in panels)
    # ~1 em clear gap: enough to read as separate from the $10^k$ mathtext
    # without stranding a band of blank space above the title.
    pad_h = (body_pt * 1.0) / 72.0 / fig.get_figheight()
    y = max(0.01, ticks_y0 - pad_h)
    x_mid = sum(ax.get_position().x0 + ax.get_position().x1 for ax in panels) / (2 * len(panels))
    fig.text(
        x_mid, y, "wall-clock time (s)",
        ha="center", va="top", fontsize=body_pt,
    )


def _style_coverage_axes(ax, *, ymax: float, body_pt: float, show_ylabel: bool) -> None:
    ax.set_xscale("log")
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(0, ymax + 0.5)
    mid = ymax / 2
    ax.set_yticks((0, mid, ymax))
    ax.yaxis.set_major_formatter(
        mpl.ticker.FuncFormatter(lambda v, _p: f"{int(v)}" if v == int(v) else "")
    )
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.xaxis.set_minor_locator(LogLocator(10.0, subs=(1.0,), numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([r"$10^{0}$", r"$10^{1}$", r"$10^{2}$", r"$10^{3}$"])
    ax.grid(True, which="major", alpha=0.35, lw=0.35)
    ax.grid(True, which="minor", axis="x", alpha=0.15, lw=0.3)
    ax.tick_params(axis="y", pad=3.2)
    ax.tick_params(axis="x", pad=COVERAGE_XTICK_PAD)
    if not show_ylabel:
        ax.set_ylabel("")


def _aggregate_figure_legend(
    fig,
    panels: tuple[tuple[str, tuple[str, ...], str], ...],
    *,
    axes=None,
    lw_scale: float,
    body_pt: float,
    full_width: bool,
    height: float,
) -> None:
    """Per-panel top legend(s): each panel only shows the systems it plots.

    Column figure: two independent 2×2-grid legends, each horizontally
    centred over its own panel — optimal gets a 2×2 grid with one blank cell
    (3 systems), satisficing a full 2×2 grid (4 systems) — so no legend entry
    ever sits over the wrong panel. A 2-column grid (vs. one wide row) is
    narrow enough to fit within a single panel's width. Wide figure keeps a
    single combined row (`ncol=7`, comfortably fits the wider panel), ordered
    optimal-then-satisficing so it still reads left-to-right by panel.
    """
    def _handles(systems):
        return [
            Line2D([], [], color=SYS_COLOR[s], lw=COVERAGE_LW[s][0] * lw_scale, label=system_label(s))
            for s in systems
        ]

    left, right, wspace = 0.11, 0.995, 0.12
    panel_w = (right - left) / (2 + wspace)
    gap = wspace * panel_w
    left_center = left + panel_w / 2
    right_center = left + panel_w + gap + panel_w / 2

    legend_kwargs = dict(
        loc="upper center", frameon=False,
        handlelength=1.0, borderpad=0.35, labelspacing=0.25, columnspacing=0.6,
        fontsize=body_pt,
    )
    if full_width:
        handles = _handles(OPTIMAL_LEGEND_SYSTEMS + SATISFICING_SYSTEMS)
        legends = [fig.legend(handles=handles, bbox_to_anchor=(0.5, 1.002), ncol=len(handles), **legend_kwargs)]
    else:
        legends = [
            fig.legend(handles=_handles(OPTIMAL_LEGEND_SYSTEMS),
                       bbox_to_anchor=(left_center, 1.002), ncol=2, **legend_kwargs),
            fig.legend(handles=_handles(SATISFICING_SYSTEMS),
                       bbox_to_anchor=(right_center, 1.002), ncol=2, **legend_kwargs),
        ]
    top = _fit_top_to_legend(fig, legends, height, body_pt)
    fig.subplots_adjust(left=left, right=right, bottom=0.20, wspace=wspace, top=top)
    if axes is not None:
        top = _fit_top_to_titles(fig, axes, height, top)
        fig.subplots_adjust(left=left, right=right, bottom=0.20, wspace=wspace, top=top)


def _style_domain_coverage_panel(ax, dom: str, *, body_pt: float) -> None:
    ax.set_xscale("log")
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(0, PER_DOMAIN_MAX + 0.5)
    ax.set_yticks((0, 10, PER_DOMAIN_MAX))
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.xaxis.set_minor_locator(LogLocator(10.0, subs=(1.0,), numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([r"$10^{0}$", r"$10^{1}$", r"$10^{2}$", r"$10^{3}$"])
    ax.set_title(domain_label(dom), pad=1.5, color="0.1")
    ax.grid(True, which="major", alpha=0.35, lw=0.35)
    ax.grid(True, which="minor", axis="x", alpha=0.15, lw=0.3)
    ax.tick_params(axis="y", pad=3.2)
    ax.tick_params(axis="x", pad=COVERAGE_XTICK_PAD)


def _legend_in_spare_panel(
    fig,
    axes,
    handles,
    *,
    body_pt: float,
    ncol: int | None = None,
) -> None:
    """Place the legend in the grid's one empty cell (8 domains fill 8 of the 9 3×3 slots)."""
    spare = axes[2, 2]
    spare.set_visible(True)
    spare.axis("off")
    spare.legend(
        handles=handles,
        loc="center",
        ncol=ncol or 1,
        frameon=False,
        fontsize=body_pt,
        handlelength=1.1,
        labelspacing=0.35,
        borderpad=0.6,
    )


def plot_coverage_vs_time(
    out_stem: str,
    *,
    full_width: bool,
    systems: tuple[str, ...],
    figure_kind: str,
) -> Path:
    body_pt = FIG_BODY_PT
    width = AAAI_TEXTWIDTH if full_width else AAAI_COLUMNWIDTH
    height = COVERAGE_HEIGHT["wide"] if full_width else COVERAGE_HEIGHT["column"]
    lw_scale = 1.35 if full_width else 1.25

    with mpl.rc_context(paper_rc(body_pt)):
        fig, axes = plt.subplots(
            N_GRID_ROWS, N_GRID_COLS, figsize=(width, height), sharex=True, sharey=True,
        )
        for ax, dom in zip(axes.ravel(), DOMAINS):
            for s in systems:
                rows = [r for r in ALL[s] if r.domain == dom and r.solved]
                if not rows:
                    continue
                lw, z = COVERAGE_LW[s]
                _step_coverage(
                    ax, _coverage_walls(s, rows, figure_kind),
                    color=SYS_COLOR[s], ls="-", lw=lw * lw_scale, z=z,
                )
            _style_domain_coverage_panel(ax, dom, body_pt=body_pt)

        handles = [
            Line2D([], [], color=SYS_COLOR[s], lw=COVERAGE_LW[s][0] * lw_scale, label=system_label(s))
            for s in _coverage_legend_systems(systems)
        ]
        _legend_in_spare_panel(fig, axes, handles, body_pt=body_pt, ncol=1)
        grid_key = "wide" if full_width else "column"
        fig.subplots_adjust(
            left=COVERAGE_GRID_LEFT[grid_key], right=COVERAGE_GRID_RIGHT,
            bottom=COVERAGE_GRID_BOTTOM[grid_key], top=COVERAGE_GRID_TOP,
            hspace=COVERAGE_HSPACE[grid_key], wspace=COVERAGE_GRID_WSPACE,
        )
        _add_coverage_xlabel(fig, axes, body_pt=body_pt)
        stem = f"{out_stem}{'_wide' if full_width else ''}"
        return savefig_exact(fig, f"{stem}.pdf", fixed_size=True)


# ===========================================================================
# ---------------------------------------------------------------------------
# Aggregated coverage vs. time — pooled over all domains, split optimal | satisficing
# ---------------------------------------------------------------------------

def _aggregated_walls(system: str, figure_kind: str) -> list[float]:
    rows = [r for r in ALL[system] if r.solved]
    return _coverage_walls(system, rows, figure_kind)


# Wall-clock checkpoints for the aggregated coverage table (seconds).
# Coarser than the plot x-axis — drop near-duplicates (e.g. 20 s, 900 s).
AGG_CHECKPOINTS = (
    1, 5, 10, 30, 45,
    60, 120, 180, 240, 300, 540, 600, 720,
    1080, 1200, 1500, 1800, 2400, 2700, 3000, 3600,
)


def _coverage_counts_at(walls: list[float], checkpoints: tuple[int, ...]) -> list[int]:
    return [sum(1 for w in walls if w <= t) for t in checkpoints]


def print_aggregate_coverage_table() -> None:
    """Pooled coverage at fine-grained wall-clock checkpoints.

    Transposed layout (one row per checkpoint, one column per system) so Jupyter
    does not clip the tail of a single ultra-wide stdout line.
    """
    cps = AGG_CHECKPOINTS
    print(f"=== Aggregated coverage (n={TOTAL_INSTANCES}) ===")
    print(f"domains: {', '.join(DOMAINS)}")
    for panel, systems, kind in (
        ("Satisficing", SATISFICING_SYSTEMS, "satisficing"),
        ("Optimal", OPTIMAL_SYSTEMS, "optimal"),
    ):
        counts_by_sys: dict[str, list[int]] = {}
        finals: dict[str, int] = {}
        max_wall: dict[str, float | None] = {}
        for s in systems:
            walls = _aggregated_walls(s, kind)
            counts_by_sys[s] = _coverage_counts_at(walls, cps)
            finals[s] = len(walls)
            max_wall[s] = max(walls) if walls else None

        print(f"\n--- {panel} ---")
        col_w = 10
        hdr = f"{'time(s)':>8s}" + "".join(f"  {s:>{col_w}s}" for s in systems)
        print(hdr)
        print(
            f"{'final':>8s}"
            + "".join(f"  {finals[s]:>{col_w}d}" for s in systems)
        )
        print(
            f"{'max(s)':>8s}"
            + "".join(
                f"  {(f'{max_wall[s]:.0f}' if max_wall[s] is not None else '—'):>{col_w}s}"
                for s in systems
            )
        )
        print("-" * len(hdr))
        for i, t in enumerate(cps):
            print(
                f"{t:8d}"
                + "".join(f"  {counts_by_sys[s][i]:>{col_w}d}" for s in systems)
            )


def plot_coverage_aggregate(out_name: str, *, full_width: bool) -> Path:
    """1×2 aggregated coverage — same panel size as the 3×3 per-domain grids."""
    body_pt = FIG_BODY_PT
    width = AAAI_TEXTWIDTH if full_width else AAAI_COLUMNWIDTH
    height = AGG_COVERAGE_HEIGHT["wide"] if full_width else AGG_COVERAGE_HEIGHT["column"]
    lw_scale = 1.35 if full_width else 1.25
    panels = (
        ("Optimal", OPTIMAL_SYSTEMS, "optimal"),
        ("Satisficing", SATISFICING_SYSTEMS, "satisficing"),
    )

    with mpl.rc_context(paper_rc(body_pt)):
        fig, axes = plt.subplots(1, 2, figsize=(width, height), sharex=True, sharey=True)
        for ax, (panel_name, systems, kind) in zip(axes, panels):
            for s in systems:
                lw, z = COVERAGE_LW[s]
                n = _step_coverage(
                    ax, _aggregated_walls(s, kind), color=SYS_COLOR[s],
                    ls="-", lw=lw * lw_scale, z=z,
                )
                print(f"  {panel_name:12s} {s:10s}: {n:3d}/{TOTAL_INSTANCES}")
            _style_coverage_axes(ax, ymax=TOTAL_INSTANCES, body_pt=body_pt, show_ylabel=True)
            ax.set_title(kind, fontsize=body_pt, pad=3.0, color="0.1")

        axes[1].tick_params(labelleft=False)
        axes[0].set_ylabel("problems solved", fontsize=body_pt, labelpad=COVERAGE_YLABEL_PAD)
        fig.supxlabel("wall-clock time (s)", y=COVERAGE_SUPXLABEL_Y["agg"], fontsize=body_pt)
        _aggregate_figure_legend(
            fig, panels, axes=axes, lw_scale=lw_scale, body_pt=body_pt,
            full_width=full_width, height=height,
        )
        return savefig_exact(fig, out_name)


# ===========================================================================
# ---------------------------------------------------------------------------
# Interaction comparison — log-log pairwise scatters (our arm on x)
# ---------------------------------------------------------------------------
import math

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

# Domain markers — Paul Tol "bright" scheme (colour-blind-safe, pairwise distinct).
# Replaces matplotlib tab10, which collides on blocks/sokoban (both blue) and
# driverlog/gold-miner (both warm earth tones) at scatter size.
DOM_COLOR = {
    "blocks": "#4477AA",
    "driverlog": "#EE7733",
    "miconic": "#228833",
    "satellite": "#CC3311",
    "floortile": "#AA3377",
    "gold-miner": "#8B6914",
    "n-puzzle": "#757575",
    "sokoban": "#66CCEE",
}

# Paper-facing system labels. These MUST carry the -sat / -opt suffix: the two
# guarantee classes are separate figures and a bare "DH-A*" would read as the
# same system appearing in both.
IX_LABEL = {
    "DH-A*-sat": "DH-A*-sat",
    "DH-A*-opt": "DH-A*-opt",
    "DMVP-sat": "DMPV-sat",
    "DMVP-opt": "DMPV-opt",
    "OLAM": "OLAM",
    "NOAM": "NOAM",
    "blind": "blind search",
}

# (our system on x, baseline on y). Grid position is (row, col) = (baseline, ours),
# so a row shares its baseline and a column shares our system.
SATISFICING_IX_PANELS = (
    ("DMVP-sat", "NOAM"),
    ("DH-A*-sat", "NOAM"),
    ("DMVP-sat", "OLAM"),
    ("DH-A*-sat", "OLAM"),
)
OPTIMAL_IX_PANELS = (
    ("DMVP-opt", "blind"),
    ("DH-A*-opt", "blind"),
)


def _has_ix_pairs(tables: dict, sx: str, sy: str) -> bool:
    return bool(
        tables.get(sx) and tables.get(sy) and (set(tables[sx]) & set(tables[sy]))
    )


def _resolve_ix_panels(
    panels: tuple[tuple[str, str], ...],
    tables: dict,
    *,
    duplicate_missing: bool = False,
) -> tuple[tuple[str, str, str], ...]:
    """Expand config into `(data_sx, sy, x_label)` triples.

    When `duplicate_missing` is set (optimal figure), panels with no paired data
    reuse the first live panel's scatter but keep their configured x-axis label
    — e.g. DMVP-opt placeholder until server results arrive.
    """
    resolved: list[tuple[str, str, str]] = []
    donor: tuple[str, str] | None = None
    for sx, sy in panels:
        if _has_ix_pairs(tables, sx, sy):
            resolved.append((sx, sy, sx))
            donor = (sx, sy)
        elif duplicate_missing and donor is not None:
            resolved.append((donor[0], donor[1], sx))
    return tuple(resolved)

# Layout margins (inches) — tuned so panels fill the column without tick/title overlap.
IX_LEFT_IN = {"column": 0.52, "wide": 0.60}
IX_RIGHT_IN = 0.06
IX_BOTTOM_IN = 0.48
IX_HSPACE = 0.08
IX_WSPACE = 0.06
IX_HEIGHT_SCALE = 0.95
IX_PANEL_SCALE = 0.90  # shrink axes within the margin box (smaller scatter panels)
IX_LEGEND_NCOL = 4  # 4+4 for eight domains


def build_interaction_table() -> dict[str, dict[tuple[str, str], float]]:
    return {
        s: {
            (r.domain, r.problem): float(r.interactions)
            for r in ALL[s]
            if r.solved and r.interactions is not None
        }
        for s in INVENTORY_SYSTEMS
    }


def paired_xy(tab_x: dict, tab_y: dict, *, domains: tuple[str, ...] | None = None):
    """Instances solved by BOTH systems — the only ones a ratio is defined on."""
    keys = sorted(set(tab_x) & set(tab_y))
    if domains is not None:
        allowed = set(domains)
        keys = [k for k in keys if k[0] in allowed]
    return keys, [tab_x[k] for k in keys], [tab_y[k] for k in keys], [k[0] for k in keys]


def _decade_span(vals, *, min_decades: int = 2) -> tuple[float, float]:
    """Log limits snapped outward to whole decades, at least `min_decades` wide."""
    vals = [v for v in vals if v and v > 0]
    if not vals:
        return 1.0, 10.0**min_decades
    lo = 10.0 ** math.floor(math.log10(min(vals)))
    hi = 10.0 ** math.ceil(math.log10(max(vals)))
    while math.log10(hi / lo) < min_decades:
        hi *= 10.0
    return lo, hi


def _grid_limits(
    panels: tuple[tuple[str, str], ...],
    tables: dict,
    *,
    min_decades: int = 2,
    domains: tuple[str, ...] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """One decade-snapped log range shared by every panel in this figure."""
    vals: list[float] = []
    for data_sx, sy, _ in panels:
        _, xs, ys, _ = paired_xy(tables[data_sx], tables[sy], domains=domains)
        vals.extend(xs)
        vals.extend(ys)
    lo, hi = _decade_span(vals, min_decades=min_decades)
    return (lo, hi), (lo, hi)


def _decade_ticks(lo: float, hi: float, max_labels: int = 7) -> list[float]:
    """Decade ticks thinned to at most `max_labels`, always keeping the ends."""
    lo_e, hi_e = round(math.log10(lo)), round(math.log10(hi))
    exps = list(range(lo_e, hi_e + 1))
    if len(exps) > max_labels:
        stride = math.ceil((len(exps) - 1) / (max_labels - 1))
        exps = list(range(lo_e, hi_e + 1, stride))
        if exps[-1] != hi_e:
            exps[-1] = hi_e
    return [10.0**e for e in exps]


def _style_log_axes(
    ax,
    xlim,
    ylim,
    body_pt: float,
    *,
    major_ticks: list[float] | None = None,
) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ticks = major_ticks if major_ticks is not None else _decade_ticks(*xlim)
    tick_fmt = FuncFormatter(lambda v, _p: rf"$10^{{{round(math.log10(v))}}}$")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(tick_fmt)
        axis.set_minor_locator(LogLocator(10.0, subs=tuple(range(2, 10)), numticks=99))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.35, lw=0.35)
    ax.grid(True, which="minor", alpha=0.12, lw=0.3)
    ax.tick_params(axis="both", labelsize=body_pt * 0.88, pad=0.8)


def _fit_top_to_ix_legend(fig, leg, height_in: float, body_pt: float) -> float:
    """Top of the axes area — tight gap under the domain legend (no row titles)."""
    fig.canvas.draw()
    box = leg.get_window_extent().transformed(fig.transFigure.inverted())
    gap_in = body_pt / 72.0 * 0.14
    return box.y0 - gap_in / height_in


def _draw_ix_panel(
    ax,
    sx,
    sy,
    tables,
    *,
    xlim,
    ylim,
    body_pt,
    marker_size,
    major_ticks: list[float],
    domains: tuple[str, ...] | None = None,
) -> set[str]:
    keys, xs, ys, doms = paired_xy(tables[sx], tables[sy], domains=domains)
    lo, hi = xlim
    ax.plot([lo, hi], [lo, hi], color="0.45", ls="--", lw=0.8, zorder=1)
    ax.scatter(
        xs, ys, c=[DOM_COLOR.get(d, "0.3") for d in doms], s=marker_size,
        alpha=0.85, edgecolors="white", linewidths=0.35, zorder=3,
    )
    _style_log_axes(ax, xlim, ylim, body_pt, major_ticks=major_ticks)

    return set(doms)


def _interaction_grid_height(
    width: float,
    nrows: int,
    ncols: int,
    *,
    full_width: bool,
    body_pt: float,
    hspace: float = 0.14,
) -> float:
    """Figure height so each subplot axes box is ~square once equal aspect is enforced."""
    left_in = IX_LEFT_IN["wide"] if full_width else IX_LEFT_IN["column"]
    right_in = IX_RIGHT_IN
    legend_in = body_pt / 72.0 * 1.45
    cell_w = (width - left_in - right_in) / ncols
    grid_h = cell_w * (nrows + max(0, nrows - 1) * hspace)
    return (grid_h + IX_BOTTOM_IN + legend_in) * IX_HEIGHT_SCALE


def _ix_caption(system: str) -> str:
    return f"{IX_LABEL.get(system, system)} interactions"


def _add_ix_figure_labels(
    fig,
    axes,
    panels: tuple[tuple[str, str, str], ...],
    *,
    nrows: int,
    ncols: int,
    body_pt: float,
    left_in: float,
    width_in: float,
    height_in: float,
) -> None:
    """Row y-titles and column x-titles in reserved gutters (figure coordinates)."""
    fig.canvas.draw()
    ylabel_x = (left_in * 0.38) / width_in
    xlabel_y = (IX_BOTTOM_IN * 0.32) / height_in
    seen_rows: set[int] = set()
    for idx, (_data_sx, sy, _x_label) in enumerate(panels):
        row, col = divmod(idx, ncols)
        if col != 0 or row in seen_rows:
            continue
        seen_rows.add(row)
        pos = axes[row, col].get_position()
        fig.text(
            ylabel_x,
            (pos.y0 + pos.y1) / 2,
            _ix_caption(sy),
            ha="center",
            va="center",
            rotation=90,
            fontsize=body_pt,
        )
    for col in range(ncols):
        pidx = (nrows - 1) * ncols + col
        if pidx >= len(panels):
            continue
        _, _, x_label = panels[pidx]
        pos = axes[nrows - 1, col].get_position()
        fig.text(
            (pos.x0 + pos.x1) / 2,
            xlabel_y,
            _ix_caption(x_label),
            ha="center",
            va="center",
            fontsize=body_pt,
        )


def plot_interaction_grid(
    out_name: str,
    *,
    panels: tuple[tuple[str, str], ...],
    ncols: int,
    full_width: bool,
    height: float | None = None,
    duplicate_missing: bool = False,
    domains: tuple[str, ...] | None = None,
    preview_dir: Path | None = None,
) -> Path:
    """Pairwise interaction scatters, sized for `figure*` (full) or `figure`."""
    legend_domains = domains if domains is not None else DOMAINS
    body_pt = FIG_BODY_PT
    tables = build_interaction_table()
    panels = _resolve_ix_panels(panels, tables, duplicate_missing=duplicate_missing)
    if not panels:
        raise ValueError(f"{out_name}: no panel has paired data")
    ncols = min(ncols, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    width = AAAI_TEXTWIDTH if full_width else AAAI_COLUMNWIDTH
    hspace, wspace = IX_HSPACE, (IX_WSPACE if ncols > 1 else 0.04)
    if height is None:
        height = _interaction_grid_height(
            width, nrows, ncols, full_width=full_width, body_pt=body_pt, hspace=hspace,
        )
    shared_xlim, shared_ylim = _grid_limits(panels, tables, domains=domains)
    shared_ticks = _decade_ticks(*shared_xlim)

    with mpl.rc_context(paper_rc(body_pt)):
        # No sharex/sharey: every panel sets the same explicit limits and tick
        # locators anyway; shared axes would collapse to one locator per figure.
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(width, height), squeeze=False,
        )
        marker_size = 19.0 if full_width else 13.0
        for idx, ax in enumerate(axes.ravel()):
            if idx >= len(panels):
                ax.set_visible(False)
                continue
            data_sx, sy, x_label = panels[idx]
            row, col = divmod(idx, ncols)
            _draw_ix_panel(
                ax, data_sx, sy, tables,
                xlim=shared_xlim, ylim=shared_ylim,
                body_pt=body_pt, marker_size=marker_size,
                major_ticks=shared_ticks,
                domains=domains,
            )
            if row != nrows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.tick_params(axis="x", pad=3.2)
            # y tick numbers on every left-column panel (both NOAM and OLAM rows).
            if col != 0:
                ax.tick_params(labelleft=False)
            else:
                ax.tick_params(axis="y", pad=2.4)

        handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=DOM_COLOR[d],
                   markeredgecolor="white", markeredgewidth=0.4, markersize=4.2,
                   label=domain_label(d))
            for d in legend_domains
        ]
        leg = fig.legend(
            handles=handles, loc="upper center",
            ncol=len(legend_domains) if full_width else IX_LEGEND_NCOL,
            frameon=False, bbox_to_anchor=(0.5, 0.998),
            handlelength=0.85, columnspacing=0.42, handletextpad=0.16,
            borderaxespad=0.0, labelspacing=0.16,
        )
        left_in = IX_LEFT_IN["wide"] if full_width else IX_LEFT_IN["column"]
        left_frac = left_in / width
        right_frac = IX_RIGHT_IN / width
        bottom_frac = IX_BOTTOM_IN / height
        top_frac = _fit_top_to_ix_legend(fig, leg, height, body_pt)
        w_avail = 1.0 - left_frac - right_frac
        h_avail = top_frac - bottom_frac
        w_core = w_avail * IX_PANEL_SCALE
        h_core = h_avail * IX_PANEL_SCALE
        fig.subplots_adjust(
            left=left_frac + (w_avail - w_core) / 2,
            right=1.0 - right_frac - (w_avail - w_core) / 2,
            bottom=bottom_frac + (h_avail - h_core) / 2,
            top=top_frac - (h_avail - h_core) / 2,
            hspace=hspace, wspace=wspace,
        )
        _add_ix_figure_labels(
            fig, axes, panels, nrows=nrows, ncols=ncols, body_pt=body_pt,
            left_in=left_in, width_in=width, height_in=height,
        )
        # `fixed_size=True`: keep the canvas at exactly AAAI_COLUMNWIDTH/TEXTWIDTH
        # (same width as the coverage figures) instead of a `bbox_inches="tight"`
        # crop, whose extent depends on which panels have data — that previously
        # gave satisficing/optimal different, mismatched page sizes.
        return savefig_exact(fig, out_name, preview_dir=preview_dir, fixed_size=True)


# ---------------------------------------------------------------------------
# Paper figures
# ---------------------------------------------------------------------------
SYS_LABEL["OLAM"] = "OLAM$^{+}$"
IX_LABEL["OLAM"] = "OLAM$^{+}$"
SATISFICING_SYSTEMS = ("DMVP-sat", "DH-A*-sat", "OLAM", "NOAM")

print_aggregate_coverage_table()
for _wide in (False, True):
    _w = "_wide" if _wide else ""
    plot_coverage_vs_time("fig_coverage_vs_time_optimal", full_width=_wide,
                          systems=OPTIMAL_SYSTEMS, figure_kind="optimal")
    plot_interaction_grid(f"fig_interactions_optimal{_w}.pdf", panels=OPTIMAL_IX_PANELS,
                          ncols=2, full_width=_wide, duplicate_missing=True)
    plot_coverage_vs_time("fig_coverage_vs_time_satisficing", full_width=_wide,
                          systems=SATISFICING_SYSTEMS, figure_kind="satisficing")
    plot_interaction_grid(f"fig_interactions_satisficing{_w}.pdf", panels=SATISFICING_IX_PANELS,
                          ncols=2, full_width=_wide)
    plot_coverage_aggregate(f"fig_coverage_vs_time_aggregate{_w}.pdf", full_width=_wide)
