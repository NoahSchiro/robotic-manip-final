"""Placement results as CSV tables, scored from the episode records
(main.py placement-eval).  Figures are in scripts/plot_placement.py.

Each record holds the distance and yaw to the goal at the start and after every
push, so success is scored at several tolerances and push budgets without
rerunning; an episode that stopped early keeps its last pose for the rest of the
budget.  Records also hold the filter's MAP error after every push.  A result
set is a group of record folders on one task; conditions are compared seed by
seed within a set.

    uv run python -m scripts.summarize_placement
    uv run python -m scripts.summarize_placement --set confirm data/runs/placement/confirm_one_probe/far --out data/work/confirm

Writes the tables and summarize_placement.provenance.json to --out (default
data/analysis/placement).

Tables (one CSV each):
  sets                result sets: seeds, conditions, start offsets, true mu, commits
  success             per condition and tolerance: share at the goal within each
                      push budget (probes included); pushes to reach it
  outcomes            stop reasons at the episode tolerance, final errors, times
  paired_placement    pushes to reach a tolerance, condition - reference on shared
                      seeds (positive: the condition needs more); 95% t interval,
                      Wilcoxon signed-rank p; success within the full budget with
                      the exact McNemar test on seeds only one condition reaches
  estimation          the filter's range-normalized MAP error after each push
                      (probes first), over episodes that made that many pushes
  paired_estimation   MAP error after k pushes, condition - reference, on seeds
                      where both made k pushes (negative: the condition's pushes
                      estimate better); "none" after k is the MPC's first k
                      placement pushes; set "pooled" averages a seed's
                      differences over sets first (near and far share eta by seed)

Episodes that never reach a tolerance count as NEVER pushes.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from src import paths
from src.provenance import write_provenance

Record = dict[str, Any]
Conditions = dict[str, dict[int, Record]]  # condition -> seed -> record
Table = tuple[list[str], list[list[object]]]  # header, rows

PLACEMENT_RUNS = paths.RUNS / "placement"
# Set name -> record folders under PLACEMENT_RUNS.
DEFAULT_SETS = {
    "near": ("headroom/near", "probing/near"),
    "far": ("headroom/far", "probing/far"),
    "far_low_mu": ("low_mu/far",),
    "far_high_mu": ("high_mu/far",),
    "far_confirmatory": ("confirm_one_probe/far",),
}

# (position m, yaw deg): the episode tolerance and two looser ones.
TOLERANCES = ((0.005, 5.0), (0.01, 10.0), (0.02, 20.0))
BUDGETS = (5, 10, 20)
NEVER = max(BUDGETS) + 1
PROBERS = ("learned", "random", "long_fast")
ETA_SOURCES = ("none", "nominal_eta", "farthest_eta")
ESTIMATION_PUSHES = 5


def load(directories: Iterable[Path]) -> list[Record]:
    return [
        json.loads(path.read_text())
        for directory in directories
        for path in sorted(directory.glob("*.json"))
    ]


def by_condition(records: list[Record]) -> Conditions:
    """Records indexed by condition and seed; a set holds one task."""
    tasks = {r.get("task", "near") for r in records}
    if len(tasks) != 1:
        raise ValueError(f"a result set must hold one task, not {sorted(tasks)}")
    conditions: Conditions = defaultdict(dict)
    for r in records:
        if r["seed"] in conditions[r["condition"]]:
            raise ValueError(f"duplicate record: {r['condition']} seed {r['seed']}")
        conditions[r["condition"]][r["seed"]] = r
    return dict(conditions)


def pushes_to_reach(record: Record, position: float, yaw_deg: float) -> float:
    """The first push count at which the block is within tolerance (0 if it
    starts there), or inf if it never is."""
    for k, (distance, yaw) in enumerate(record["goal_errors"]):
        if distance <= position and np.rad2deg(yaw) <= yaw_deg:
            return float(k)
    return float("inf")


def capped_pushes(record: Record, position: float, yaw_deg: float) -> int:
    return int(min(pushes_to_reach(record, position, yaw_deg), NEVER))


def error_after(record: Record, pushes: int) -> float | None:
    """The filter's normalized MAP error after `pushes` pushes, or None if the
    episode has no filter or ended sooner."""
    errors = record.get("estimation_errors", [])
    return errors[pushes - 1] if len(errors) >= pushes else None


def error_after_same_kind(record: Record, pushes: int) -> float | None:
    """As error_after, but None for a probing episode that stopped probing
    sooner (its push `pushes` was not a probe)."""
    if record["probes"] and record["probe_pushes"] < pushes:
        return None
    return error_after(record, pushes)


def prober_condition(name: str) -> tuple[str, int] | None:
    prober, _, probes = name.partition(":")
    return (prober, int(probes)) if prober in PROBERS and probes else None


def condition_order(name: str) -> tuple[int, int, int]:
    if name == "true_eta":
        return (0, 0, 0)
    if name in ETA_SOURCES:
        return (1, 0, ETA_SOURCES.index(name))
    parsed = prober_condition(name)
    if parsed is None:
        return (3, 0, 0)
    prober, probes = parsed
    return (2, probes, PROBERS.index(prober))


def ordered(conditions: Conditions) -> list[str]:
    return sorted(conditions, key=lambda c: (condition_order(c), c))


def mean_ci(differences: np.ndarray) -> tuple[float, float | None, float | None]:
    """The mean and its 95% t interval."""
    mean = float(differences.mean())
    if len(differences) < 2:
        return mean, None, None
    half = float(stats.t.ppf(0.975, len(differences) - 1) * stats.sem(differences))
    return mean, mean - half, mean + half


def wilcoxon_p(differences: np.ndarray) -> float | None:
    nonzero = differences[differences != 0]
    return float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else None


def sets_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "task", "seeds", "first_seed", "last_seed", "conditions",
        "episodes", "start_distance_cm_median", "start_distance_cm_min",
        "start_distance_cm_max", "start_rotation_deg_median",
        "start_rotation_deg_min", "start_rotation_deg_max", "true_mu_min",
        "true_mu_max", "commits",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        records = [r for by_seed in conditions.values() for r in by_seed.values()]
        seeds = sorted({r["seed"] for r in records})
        distance = np.array([r["goal_errors"][0][0] * 100 for r in records])
        rotation = np.rad2deg([r["goal_errors"][0][1] for r in records])
        mu = np.array([r["true_eta"][0] for r in records])
        commits = sorted({str(r.get("commit", "?"))[:7] for r in records})
        rows.append(
            [
                name, records[0].get("task", "near"), len(seeds), seeds[0],
                seeds[-1], " ".join(ordered(conditions)), len(records),
                np.median(distance), distance.min(), distance.max(),
                np.median(rotation), rotation.min(), rotation.max(), mu.min(),
                mu.max(), " ".join(commits),
            ]
        )  # fmt: skip
    return header, rows


def success_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "condition", "position_tolerance_cm", "yaw_tolerance_deg",
        "episodes", *(f"at_goal_within_{b}" for b in BUDGETS),
        "pushes_to_reach_median", "pushes_to_reach_mean",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        for condition in ordered(conditions):
            records = list(conditions[condition].values())
            for position, yaw in TOLERANCES:
                pushes = np.array([capped_pushes(r, position, yaw) for r in records])
                rows.append(
                    [
                        name, condition, position * 100, yaw, len(records),
                        *(np.mean(pushes <= b) for b in BUDGETS),
                        np.median(pushes), pushes.mean(),
                    ]
                )  # fmt: skip
    return header, rows


def outcomes_table(sets: dict[str, Conditions]) -> Table:
    reasons = sorted(
        {
            r["stop_reason"]
            for conditions in sets.values()
            for by_seed in conditions.values()
            for r in by_seed.values()
        }
    )
    header = [
        "set", "condition", "episodes",
        *(f"stop_{reason.replace(' ', '_')}" for reason in reasons),
        "final_distance_cm_median", "final_yaw_deg_median", "probe_pushes_mean",
        "mpc_pushes_mean", "sim_time_s_mean", "wall_time_min_mean",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        for condition in ordered(conditions):
            records = list(conditions[condition].values())
            stops = Counter(r["stop_reason"] for r in records)
            rows.append(
                [
                    name, condition, len(records),
                    *(stops.get(reason, 0) for reason in reasons),
                    np.median([r["position_error"] * 100 for r in records]),
                    np.median(np.rad2deg([r["yaw_error"] for r in records])),
                    np.mean([r["probe_pushes"] for r in records]),
                    np.mean([r["mpc_pushes"] for r in records]),
                    np.mean([r["sim_time"] for r in records]),
                    np.mean([r["wall_time"] for r in records]) / 60,
                ]
            )  # fmt: skip
    return header, rows


def placement_comparisons(conditions: Conditions) -> list[tuple[str, str]]:
    """(condition, reference): each eta source against eta known, each prober
    against no probing, and the learned prober against the others at the same
    number of probes."""
    pairs = [(c, "true_eta") for c in ETA_SOURCES]
    for condition in ordered(conditions):
        parsed = prober_condition(condition)
        if parsed is None:
            continue
        pairs.append((condition, "none"))
        if parsed[0] != "learned":
            pairs.append((f"learned:{parsed[1]}", condition))
    return [(c, ref) for c, ref in pairs if c in conditions and ref in conditions]


def paired_placement_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "condition", "reference", "position_tolerance_cm",
        "yaw_tolerance_deg", "seeds", "pushes_diff_mean", "pushes_diff_ci95_low",
        "pushes_diff_ci95_high", "seeds_fewer", "seeds_same", "seeds_more",
        "wilcoxon_p", f"condition_at_goal_within_{max(BUDGETS)}",
        f"reference_at_goal_within_{max(BUDGETS)}", "only_condition_reaches",
        "only_reference_reaches", "mcnemar_p",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        for condition, reference in placement_comparisons(conditions):
            seeds = sorted(set(conditions[condition]) & set(conditions[reference]))
            for position, yaw in TOLERANCES:
                a, b = (
                    np.array(
                        [capped_pushes(conditions[c][s], position, yaw) for s in seeds]
                    )
                    for c in (condition, reference)
                )
                diff = a - b
                only_condition = int(np.sum((a < NEVER) & (b == NEVER)))
                only_reference = int(np.sum((b < NEVER) & (a == NEVER)))
                discordant = only_condition + only_reference
                mcnemar = (
                    stats.binomtest(only_condition, discordant, 0.5).pvalue
                    if discordant
                    else None
                )
                rows.append(
                    [
                        name, condition, reference, position * 100, yaw,
                        len(seeds), *mean_ci(diff), np.sum(diff < 0),
                        np.sum(diff == 0), np.sum(diff > 0), wilcoxon_p(diff),
                        np.mean(a < NEVER), np.mean(b < NEVER), only_condition,
                        only_reference, mcnemar,
                    ]
                )  # fmt: skip
    return header, rows


def estimation_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "condition", "probes", "after_pushes", "episodes",
        "error_mean", "error_se", "error_median",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        for condition in ordered(conditions):
            parsed = prober_condition(condition)
            for pushes in range(1, ESTIMATION_PUSHES + 1):
                values = [
                    e
                    for r in conditions[condition].values()
                    if (e := error_after(r, pushes)) is not None
                ]
                if values:
                    rows.append(
                        [
                            name, condition, parsed[1] if parsed else 0, pushes,
                            len(values), np.mean(values),
                            stats.sem(values) if len(values) > 1 else None,
                            np.median(values),
                        ]
                    )  # fmt: skip
    return header, rows


def estimation_comparisons(conditions: Conditions) -> list[tuple[str, str, int]]:
    """(condition, reference, pushes): after k probes, the learned prober
    against the others, and every prober against the MPC's first k pushes
    without probing."""
    pairs = []
    for condition in ordered(conditions):
        parsed = prober_condition(condition)
        if parsed is None:
            continue
        prober, probes = parsed
        if prober != "learned":
            pairs.append((f"learned:{probes}", condition, probes))
        pairs.append((condition, "none", probes))
    return [(c, ref, k) for c, ref, k in pairs if c in conditions and ref in conditions]


def estimation_row(
    name: str, comparison: tuple[str, str, int], per_seed: dict[int, list[float]]
) -> list[object]:
    """A seed in several sets counts once, at its mean difference."""
    diff = np.array([np.mean(v) for v in per_seed.values()])
    t_p = float(stats.ttest_1samp(diff, 0.0).pvalue) if len(diff) > 1 else None
    return [
        name, *comparison, len(diff), *mean_ci(diff), np.sum(diff < 0),
        np.sum(diff > 0), t_p, wilcoxon_p(diff),
    ]  # fmt: skip


def paired_estimation_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "condition", "reference", "after_pushes", "seeds",
        "error_diff_mean", "error_diff_ci95_low", "error_diff_ci95_high",
        "seeds_lower", "seeds_higher", "paired_t_p", "wilcoxon_p",
    ]  # fmt: skip
    pooled: dict[tuple[str, str, int], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    rows = []
    for name, conditions in sets.items():
        for comparison in estimation_comparisons(conditions):
            condition, reference, pushes = comparison
            per_seed: dict[int, list[float]] = {}
            for seed in sorted(set(conditions[condition]) & set(conditions[reference])):
                a = error_after_same_kind(conditions[condition][seed], pushes)
                b = error_after_same_kind(conditions[reference][seed], pushes)
                if a is not None and b is not None:
                    per_seed[seed] = [a - b]
                    pooled[comparison][seed].append(a - b)
            if per_seed:
                rows.append(estimation_row(name, comparison, per_seed))
    for comparison, per_seed in sorted(pooled.items()):
        rows.append(estimation_row("pooled", comparison, per_seed))
    return header, rows


TABLES: dict[str, Callable[[dict[str, Conditions]], Table]] = {
    "sets": sets_table,
    "success": success_table,
    "outcomes": outcomes_table,
    "paired_placement": paired_placement_table,
    "estimation": estimation_table,
    "paired_estimation": paired_estimation_table,
}


def cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}" if np.isfinite(value) else ""
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_csv(path: Path, table: Table) -> None:
    header, rows = table
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows([cell(v) for v in row] for row in rows)


def set_folders(named: list[list[str]] | None) -> dict[str, list[Path]]:
    """Set name -> record folders, from --set arguments or DEFAULT_SETS."""
    if named:
        return {name: [Path(d) for d in dirs] for name, *dirs in named}
    return {
        name: [PLACEMENT_RUNS / d for d in dirs] for name, dirs in DEFAULT_SETS.items()
    }


def load_sets(folders: dict[str, list[Path]]) -> dict[str, Conditions]:
    return {name: by_condition(load(dirs)) for name, dirs in folders.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--set",
        nargs="+",
        action="append",
        metavar="NAME FOLDER",
        help="a result set: its name, then its record folders (repeatable); "
        "default: DEFAULT_SETS",
    )
    parser.add_argument(
        "--out", type=Path, default=paths.ANALYSIS / "placement", help="folder"
    )
    args = parser.parse_args()
    folders = set_folders(args.set)
    sets = load_sets(folders)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, table in TABLES.items():
        rows = table(sets)
        outputs.append(args.out / f"{name}.csv")
        write_csv(outputs[-1], rows)
        print(f"wrote {outputs[-1]} ({len(rows[1])} rows)")
    inputs = [d for dirs in folders.values() for d in dirs]
    print(f"wrote {write_provenance(args.out, 'summarize_placement', inputs, outputs)}")


if __name__ == "__main__":
    main()
