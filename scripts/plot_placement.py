"""Placement figures from the episode records; the numbers are in
scripts/summarize_placement.py.

    uv run python -m scripts.plot_placement --figures success paired --set near data/runs/placement/main/near --set far data/runs/placement/main/far
    uv run python -m scripts.plot_placement --figures estimation sensitivity

success.png: success by push budget at each tolerance, one row per result set.
paired.png: per seed, the pushes saved by knowing eta (each other eta source
minus "true_eta").
estimation.png: the mean parameter error after each of the first three pushes,
probes against the MPC's own placement pushes, one panel per set that has both,
with the median grid floor.
sensitivity.png: per seed, extra pushes against the true parameters for the
nominal and farthest fixed parameters, against the fixed parameters' error.
No figure title: captions are written in the report.
Each goes to --out (default data/analysis/placement) with
plot_placement.<figure>.provenance.json.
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
    condition_number,
    error_or_last,
    fixed_eta_costs,
    grid_floor,
    load_sets,
    ordered,
    prober_condition,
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

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#5f5e58"
GRID = "#e1e0d9"
# Estimation figure: the MPC's own pushes as the neutral reference, the probers
# in validated categorical hues (all pairs pass colour-blind separation).
ESTIMATION_STYLES = {
    "none": (INK, "o", "no probing"),
    "learned": ("#2a78d6", "D", "learned"),
    "random": ("#1baf7a", "v", "random"),
    "long_fast": ("#eb6834", "s", "long-fast"),
}
SET_TITLES = {
    "near": "near task",
    "far": "far task",
    "far_low_mu": "far task, low friction (true μ ≤ 0.3)",
    "far_high_mu": "far task, high friction (true μ ≥ 0.6)",
    "far_confirmatory": "far task, confirmatory seeds",
}
ESTIMATION_PLOT_PUSHES = 3  # the probe budget; later, episodes start to end


def legend_label(condition: str, description: str) -> str:
    """`description` prefixed with the report's condition number ("C7: ..."),
    with the probe count for a prober."""
    parsed = prober_condition(condition)
    if parsed is not None:
        description = f"{description} ×{parsed[1]}"
    number = condition_number(condition)
    return description if number is None else f"C{number}: {description}"


def estimation_panels(sets: dict[str, Conditions]) -> list[tuple[str, dict[str, str]]]:
    """Sets with per-push errors for no probing and at least one prober; per
    set, the series to draw (style key -> condition), each prober at its
    largest probe count."""
    panels = []
    for name, conditions in sets.items():
        none = conditions.get("none", {})
        if not none or not all(r.get("estimation_errors") for r in none.values()):
            continue
        series = {"none": "none"}
        for condition in ordered(conditions):
            parsed = prober_condition(condition)
            if parsed is not None:
                series[parsed[0]] = condition  # ordered: larger counts last
        if len(series) > 1:
            panels.append((name, series))
    return panels


def plot_estimation(sets: dict[str, Conditions], out: Path) -> bool:
    """Mean parameter error after each of the first ESTIMATION_PLOT_PUSHES
    pushes (the probes, or the MPC's first pushes without probing), per
    condition, one panel per set that has both no probing and probers; the grey
    line is the median grid floor (grid_floor).  False if no set has both."""
    panels = estimation_panels(sets)
    if not panels:
        return False
    figure = Figure(figsize=(3.25 * len(panels), 3.0))
    FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(1, len(panels), sharey=True))
    pushes = list(range(1, ESTIMATION_PLOT_PUSHES + 1))
    top = 0.0
    for ax, (name, series) in zip(axes, panels, strict=True):
        conditions = sets[name]
        floor = np.median([grid_floor(r) for r in conditions["none"].values()])
        ax.axhline(floor, color="#999999", lw=1, label="nearest grid point")
        for key, (color, marker, label) in ESTIMATION_STYLES.items():
            if key not in series:
                continue
            records = conditions[series[key]].values()
            mean = np.mean(
                [[error_or_last(r, k) for k in pushes] for r in records], axis=0
            )
            top = max(top, float(mean.max()))
            ax.plot(
                pushes, mean, marker=marker, color=color, ms=4,
                label=legend_label(series[key], label),
            )  # fmt: skip
        ax.set_xticks(pushes)
        ax.set_xlim(0.7, ESTIMATION_PLOT_PUSHES + 0.3)
        ax.set_xlabel("push")
        ax.set_title(name, fontsize=10)
        ax.grid(color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, top * 1.08)
    axes[0].set_yticks(np.arange(0, top * 1.08, 0.05))
    axes[0].set_ylabel("parameter error")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, fontsize=8, loc="lower center",
        ncol=3,
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0.16, 1, 1))
    figure.savefig(out, dpi=200)
    return True


def plot_success(sets: dict[str, Conditions], out: Path) -> bool:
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
    return True


def plot_paired(sets: dict[str, Conditions], out: Path) -> bool:
    """Per seed, the pushes saved by knowing eta: the pushes the MPC needs to
    reach each tolerance with another eta source (PAIRED_SOURCES) minus with
    eta known ("true_eta"), as stacked dots.  One row per set and source, one
    column per tolerance; seeds where only one condition, or neither, reaches
    the tolerance get their own columns.  False if no set has "true_eta"
    and another eta source."""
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
        return False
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
    return True


SENSITIVITY_SETS = ("near", "far")
SENSITIVITY_COLORS = {"nominal_eta": "#2a78d6", "farthest_eta": "#eb6834"}
SENSITIVITY_LABELS = {
    "nominal_eta": "nominal value",
    "farthest_eta": "farthest grid point",
}


def plot_sensitivity(sets: dict[str, Conditions], out: Path) -> bool:
    """Per seed both reach the comparison tolerance: extra pushes against the
    true parameters vs the fixed parameters' error, one panel per task."""
    names = [n for n in SENSITIVITY_SETS if "true_eta" in sets.get(n, {})]
    if not names:
        return False
    figure = Figure(figsize=(6.5, 2.6))
    FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(1, len(names), sharey=True))
    top = 0
    for ax, name in zip(axes, names, strict=True):
        for condition, color in SENSITIVITY_COLORS.items():
            errors, extra = fixed_eta_costs(sets[name], condition)
            top = max(top, int(extra.max()))
            ax.plot(
                errors, extra, "o", color=color, ms=4, ls="",
                label=legend_label(condition, SENSITIVITY_LABELS[condition]),
            )  # fmt: skip
        ax.set_xlim(0, 1.5)
        ax.set_xticks(np.arange(0, 1.51, 0.25))
        ax.set_xlabel("parameter error")
        ax.set_title(name, fontsize=10)
        ax.grid(color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
    low = min(-1, int(np.floor(axes[0].get_ylim()[0])))
    for ax in axes:
        ax.set_ylim(low - 0.5, top + 0.5)
        ax.set_yticks(np.arange(low, top + 1), minor=True)
        ax.grid(which="minor", axis="y", color="#dddddd", lw=0.6)
    axes[0].set_ylabel("extra pushes")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(out, dpi=200)
    return True


FIGURES = {
    "success": plot_success,
    "paired": plot_paired,
    "estimation": plot_estimation,
    "sensitivity": plot_sensitivity,
}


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
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=sorted(FIGURES),
        default=sorted(FIGURES),
        help="which figures to draw (default: all)",
    )
    args = parser.parse_args()
    folders = set_folders(args.set)
    sets = load_sets(folders)
    inputs = [d for dirs in folders.values() for d in dirs]
    for name in args.figures:
        out = args.out / f"{name}.png"
        args.out.mkdir(parents=True, exist_ok=True)
        if FIGURES[name](sets, out):
            write_provenance(args.out, f"plot_placement.{name}", inputs, [out])
            print(f"wrote {out}")
        else:
            print(f"skipped {name}: no set has the conditions it compares")


if __name__ == "__main__":
    main()
