"""Placement figures from the episode records; the numbers are in
scripts/summarize_placement.py.

    uv run python -m scripts.plot_placement --set near data/runs/placement/headroom/near --set far data/runs/placement/headroom/far

success.png: success by push budget at each tolerance, one row per result set.
paired.png: per seed, the pushes saved by knowing eta (each other eta source
minus "true_eta").
Both go to --out (default data/analysis/placement) with
plot_placement.provenance.json.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.summarize_placement import (
    BUDGETS,
    TOLERANCES,
    Conditions,
    load_sets,
    ordered,
    pushes_to_reach,
    set_folders,
)
from src import paths
from src.provenance import write_provenance

CONDITION_LABELS = {
    "true_eta": "MPC, η known",
    "none": "MPC, η unknown (estimated)",
    "nominal_eta": "MPC, η fixed at nominal",
    "farthest_eta": "MPC, η fixed at farthest",
    "learned:3": "3 learned probes, then MPC",
    "random:3": "3 random probes, then MPC",
    "long_fast:3": "3 long-fast probes, then MPC",
}
# (color, marker, size, hollow) per condition; hollow rings stay visible where
# markers coincide.
STYLES = {
    "true_eta": ("#0b0b0b", "o", 3.5, False),
    "none": ("#2a78d6", "o", 7.0, True),
    "nominal_eta": ("#eb6834", "s", 4.0, False),
    "farthest_eta": ("#b3261e", "^", 4.5, False),
    "learned:3": ("#1f8a4c", "D", 4.0, False),
    "random:3": ("#8a8880", "v", 4.5, False),
    "long_fast:3": ("#7a4fb5", "P", 5.0, False),
}
PAIRED_RANGE = (-3, 6)  # pushes saved shown; the top column also holds larger gaps
# The conditions compared with eta known, and how each row names its eta.
PAIRED_SOURCES = {
    "none": "η estimated",
    "nominal_eta": "η fixed at nominal",
    "farthest_eta": "η fixed at farthest",
}


def plot_success(sets: dict[str, Conditions], out: Path) -> None:
    """Success rate against push budget: one row per set, one column per
    tolerance, one dot series per condition."""
    budgets = np.arange(max(BUDGETS) + 1)
    figure = Figure(
        figsize=(3.6 * len(TOLERANCES), 2.9 * len(sets)), facecolor="#fcfcfb"
    )
    FigureCanvasAgg(figure)
    axes = np.atleast_2d(
        figure.subplots(len(sets), len(TOLERANCES), sharex=True, sharey=True)
    )
    for row, (set_name, conditions) in zip(axes, sets.items(), strict=True):
        for ax, (position, yaw) in zip(row, TOLERANCES, strict=True):
            for name in ordered(conditions):
                reached = np.array(
                    [
                        pushes_to_reach(r, position, yaw)
                        for r in conditions[name].values()
                    ]
                )
                rates = [np.mean(reached <= b) * 100 for b in budgets]
                color, marker, size, hollow = STYLES.get(
                    name, ("#8a8880", "D", 4.0, False)
                )
                ax.plot(
                    budgets,
                    rates,
                    ls="",
                    marker=marker,
                    ms=size,
                    mfc="none" if hollow else color,
                    mec=color,
                    mew=1.3,
                    color=color,
                    label=CONDITION_LABELS.get(name, name),
                )
            ax.set_title(
                f"{set_name}, tolerance {position * 100:g} cm / {yaw:g}°",
                fontsize=9.5,
                loc="left",
            )
            ax.set_ylim(0, 102)
            ax.set_xlim(-0.5, max(BUDGETS) + 0.5)
            ax.grid(color="#e1e0d9", lw=0.7)
            ax.set_facecolor("#fcfcfb")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        row[0].set_ylabel("episodes at the goal (%)")
    for ax in axes[-1]:
        ax.set_xlabel("push budget")
    axes[-1, 0].legend(frameon=False, fontsize=8, loc="lower right")
    counts = sorted({len(s) for c in sets.values() for s in c.values()})
    seeds = (
        f"{counts[0]} paired seeds"
        if len(counts) == 1
        else f"{counts[0]}–{counts[-1]} seeds per condition"
    )
    figure.suptitle(
        f"Episodes at the goal by push budget ({seeds} per set)", fontsize=11
    )
    figure.tight_layout()
    figure.savefig(out, dpi=150)


def plot_paired(sets: dict[str, Conditions], out: Path) -> None:
    """Per seed, the pushes saved by knowing eta: the pushes the MPC needs to
    reach each tolerance with another eta source (PAIRED_SOURCES) minus with
    eta known ("true_eta"), as stacked dots.  One row per set and source, one
    column per tolerance; seeds where only one condition, or neither, reaches
    the tolerance get their own columns."""
    low, high = PAIRED_RANGE
    only_other, only_known, neither = low - 2, high + 2, high + 4
    colors = {only_other: "#2a78d6", only_known: "#0b0b0b", neither: "#b8b6ad"}
    rows = [
        (set_name, source, conditions)
        for set_name, conditions in sets.items()
        if "true_eta" in conditions
        for source in PAIRED_SOURCES
        if source in conditions
    ]
    if not rows:
        return
    figure = Figure(figsize=(4 * len(TOLERANCES), 2.6 * len(rows)), facecolor="#fcfcfb")
    FigureCanvasAgg(figure)
    axes = np.atleast_2d(
        figure.subplots(len(rows), len(TOLERANCES), sharex=True, sharey=True)
    )
    for row, (set_name, source, conditions) in zip(axes, rows, strict=True):
        other, known = conditions[source], conditions["true_eta"]
        seeds = sorted(set(other) & set(known))
        for ax, (position, yaw) in zip(row, TOLERANCES, strict=True):
            stacked: dict[int, int] = defaultdict(int)
            for seed in seeds:
                a = pushes_to_reach(other[seed], position, yaw)
                b = pushes_to_reach(known[seed], position, yaw)
                if np.isinf(a) and np.isinf(b):
                    x = neither
                elif np.isinf(a):
                    x = only_known
                elif np.isinf(b):
                    x = only_other
                else:
                    x = int(np.clip(a - b, low, high))
                stacked[x] += 1
                color = colors.get(
                    x, "#0b0b0b" if x > 0 else "#2a78d6" if x < 0 else "#8a8880"
                )
                ax.plot(x, stacked[x], "o", ms=5, color=color)
            ax.axvline(0, color="#e1e0d9", lw=1, zorder=0)
            ax.set_title(
                f"{set_name}, {PAIRED_SOURCES[source]}, "
                f"tolerance {position * 100:g} cm / {yaw:g}°",
                fontsize=8.5,
                loc="left",
            )
            ax.set_facecolor("#fcfcfb")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        row[0].set_ylabel(f"seeds (of {len(seeds)})")
    ticks = [only_other, *range(low, high + 1), only_known, neither]
    names = [
        "only\nother η\nreaches",
        *[f"{v:+d}" if v else "0" for v in range(low, high)],
        f"≥{high:+d}",
        "only\nknown η\nreaches",
        "neither",
    ]
    for ax in axes[-1]:
        ax.set_xticks(ticks, names, fontsize=7)
        ax.set_xlim(only_other - 1, neither + 1)
        ax.set_xlabel("pushes saved by knowing η (other − known)", fontsize=8.5)
    figure.tight_layout()
    figure.savefig(out, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--set",
        nargs="+",
        action="append",
        metavar="NAME FOLDER",
        help="a result set: its name, then its record folders (repeatable); "
        "default: summarize_placement.DEFAULT_SETS",
    )
    parser.add_argument(
        "--out", type=Path, default=paths.ANALYSIS / "placement", help="folder"
    )
    args = parser.parse_args()
    folders = set_folders(args.set)
    sets = load_sets(folders)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = [args.out / "success.png", args.out / "paired.png"]
    plot_success(sets, outputs[0])
    plot_paired(sets, outputs[1])
    inputs = [d for dirs in folders.values() for d in dirs]
    write_provenance(args.out, "plot_placement", inputs, outputs)
    print(f"wrote success.png, paired.png and their provenance in {args.out}")


if __name__ == "__main__":
    main()
