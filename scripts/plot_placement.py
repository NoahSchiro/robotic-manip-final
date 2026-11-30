"""Placement figures from the episode records; the numbers are in
scripts/summarize_placement.py.

    uv run python -m scripts.plot_placement --figures success paired --set near data/runs/placement/main/near --set far data/runs/placement/main/far
    uv run python -m scripts.plot_placement --figures estimation

success.png: success by push budget at each tolerance, one row per result set.
paired.png: per seed, the pushes saved by knowing eta (each other eta source
minus "true_eta").
estimation.png: the filter's MAP error push by push, probes against the MPC's
own placement pushes, one panel per set that has both.
Each goes to --out (default data/analysis/placement) with
plot_placement.<figure>.provenance.json.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from scripts.summarize_placement import (
    BUDGETS,
    TOLERANCES,
    Conditions,
    Record,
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
    "none": (INK, "o", "no probing (MPC pushes only)"),
    "learned": ("#2a78d6", "D", "learned (PPO) probes, then MPC"),
    "random": ("#1baf7a", "v", "random probes, then MPC"),
    "long_fast": ("#eb6834", "s", "long-fast probes, then MPC"),
}
SET_TITLES = {
    "near": "near task",
    "far": "far task",
    "far_low_mu": "far task, low friction (true μ ≤ 0.3)",
    "far_high_mu": "far task, high friction (true μ ≥ 0.6)",
    "far_confirmatory": "far task, confirmatory seeds",
}
ESTIMATION_PUSHES = 6


def error_or_last(record: Record, pushes: int) -> float:
    """The filter's MAP error after `pushes` pushes; an episode that ended
    sooner keeps its final estimate."""
    errors = record["estimation_errors"]
    return errors[min(pushes, len(errors)) - 1]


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
    """Mean MAP error (± standard error) after each push, per condition; filled
    markers are probes, hollow ones the MPC's placement pushes.  An episode
    that ended sooner keeps its final estimate, so every point averages the
    same seeds.  False if no set has both."""
    panels = estimation_panels(sets)
    if not panels:
        return False
    top = 0.0
    columns = min(2, len(panels))
    rows = -(-len(panels) // columns)
    figure = Figure(figsize=(5.2 * columns, 3.4 * rows + 1.0), facecolor=SURFACE)
    FigureCanvasAgg(figure)
    grid = np.atleast_1d(figure.subplots(rows, columns, sharey=True)).ravel()
    for unused in grid[len(panels) :]:
        unused.set_visible(False)
    axes = grid[: len(panels)]
    pushes = [int(k) for k in range(1, ESTIMATION_PUSHES + 1)]
    offsets = np.linspace(-0.12, 0.12, len(ESTIMATION_STYLES))
    drawn: set[str] = set()
    for ax, (name, series) in zip(axes, panels, strict=True):
        conditions = sets[name]
        most_probes = max((prober_condition(c) or ("", 0))[1] for c in series.values())
        ax.axvspan(0.5, most_probes + 0.5, color="#f0efea", zorder=0, lw=0)
        ax.text(
            0.58, 0.012, "probes", transform=ax.get_xaxis_transform(),
            fontsize=8, color=MUTED,
        )  # fmt: skip
        for (key, (color, marker, _)), dx in zip(
            ESTIMATION_STYLES.items(), offsets, strict=True
        ):
            if key not in series:
                continue
            drawn.add(key)
            probes = (prober_condition(series[key]) or ("", 0))[1]
            records = list(conditions[series[key]].values())
            errors = np.array([[error_or_last(r, k) for k in pushes] for r in records])
            mean = errors.mean(axis=0)
            se = errors.std(axis=0, ddof=1) / np.sqrt(len(records))
            top = max(top, float(np.max(mean + se)))
            x = np.array(pushes) + dx
            ax.plot(x, mean, color=color, lw=2, zorder=2)
            ax.errorbar(
                x, mean, yerr=se, fmt="none", ecolor=color, elinewidth=1.2,
                capsize=0, zorder=2,
            )  # fmt: skip
            for xi, yi, k in zip(x, mean, pushes, strict=True):
                ax.plot(
                    xi, yi, marker=marker, ms=9 if marker == "v" else 8,
                    mfc=color if k <= probes else SURFACE, mec=color, mew=1.6,
                    zorder=3,
                )  # fmt: skip
        probe_text = f"{most_probes} probe{'s' if most_probes != 1 else ''}"
        ax.set_title(
            f"{SET_TITLES.get(name, name)}\n{len(conditions['none'])} paired seeds, "
            f"{probe_text} per prober",
            fontsize=9.5, loc="left", color=INK,
        )  # fmt: skip
        ax.set_xticks(pushes)
        ax.set_xlim(0.5, ESTIMATION_PUSHES + 0.5)
        ax.set_xlabel("pushes so far (probes included)", fontsize=9, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylim(0, top * 1.05)
    for ax in axes[::columns]:
        ax.set_ylabel(
            "MAP error (range-normalized), mean ± SE", fontsize=9, color=MUTED
        )
    handles = [
        Line2D([], [], color=color, marker=marker, mfc=color, mec=color, lw=2, ms=7,
               label=label)
        for key, (color, marker, label) in ESTIMATION_STYLES.items()
        if key in drawn
    ] + [
        Line2D([], [], ls="", marker="o", mfc=MUTED, mec=MUTED, ms=7,
               label="filled: after a probe"),
        Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=MUTED, mew=1.6, ms=7,
               label="hollow: after an MPC push"),
    ]  # fmt: skip
    figure.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
        labelcolor=INK, bbox_to_anchor=(0.5, 0.0),
    )  # fmt: skip
    figure.suptitle(
        "Estimation error after each push: probes against the MPC's own pushes",
        fontsize=11, color=INK, x=0.01, ha="left",
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0.65 / figure.get_figheight(), 1, 1))
    figure.savefig(out, dpi=150)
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


FIGURES = {
    "success": plot_success,
    "paired": plot_paired,
    "estimation": plot_estimation,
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
