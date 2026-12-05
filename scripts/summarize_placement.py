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
                      push budget (probes included); over the episodes that reach
                      it, total pushes to reach it and placement pushes (probes
                      excluded)
  outcomes            stop reasons at the episode tolerance, final errors, times
  paired_placement    per comparison and tolerance, on shared seeds:
                      success within the full budget, with the exact McNemar test
                      on the seeds only one condition reaches; and, on the seeds
                      both reach, condition - reference (positive: the condition
                      needs more) in total pushes to reach the tolerance (probes
                      included) and in placement pushes (probes excluded), each
                      with its 95% t interval, paired t-test p, and Wilcoxon
                      signed-rank p as a check
  confirmatory        the confirmatory run's pre-specified tests (docs/system.md)
  estimation          the filter's range-normalized MAP error after each push
                      (probes first), over episodes that made that many pushes
  paired_estimation   MAP error after k pushes, condition - reference, on seeds
                      where both made k pushes (negative: the condition's pushes
                      estimate better); "none" after k is the MPC's first k
                      placement pushes; set "pooled" averages a seed's
                      differences over sets first (near and far share eta by seed)
  sensitivity         per set and fixed-eta condition (nominal_eta, farthest_eta):
                      the range-normalized error of the fixed eta, and extra
                      pushes against true_eta at COMPARISON_TOLERANCE on the
                      seeds both reach, with its 95% t interval and paired t p,
                      and the Spearman rank correlation between the two
  probe_estimation    per set, for each prober at its largest probe count and for
                      no probing: the mean parameter error after each of the
                      first PROBE_ESTIMATION_PUSHES pushes over all seeds (an
                      episode that ended keeps its final estimate, as in the
                      estimation figure), and each prober minus no probing on
                      paired seeds, with its 95% t interval and paired t p
  estimator_error     per set, the estimator's error with no probing after k
                      placement pushes (an episode that ended keeps its final
                      estimate): median and 90th percentile, how many episodes
                      were still running, and the median grid floor (the error
                      of the grid point nearest the true eta, below which the
                      MAP cannot go)
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from src import paths
from src.estimation.params import GridSpec, grid_spans, make_grid
from src.experiment import reference_object
from src.provenance import write_provenance

Record = dict[str, Any]
Conditions = dict[str, dict[int, Record]]  # condition -> seed -> record
Table = tuple[list[str], list[list[object]]]  # header, rows

PLACEMENT_RUNS = paths.RUNS / "placement"
# Set name -> record folders under PLACEMENT_RUNS.
DEFAULT_SETS = {
    "near": ("main/near",),
    "far": ("main/far",),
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
PROBE_ESTIMATION_PUSHES = 3  # the probe budget; later, episodes start to end
COMPARISON_TOLERANCE = (0.01, 10.0)  # (m, deg): where conditions are compared
FIXED_ETA_SOURCES = ("nominal_eta", "farthest_eta")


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


def placement_pushes(record: Record, pushes: int) -> int:
    """Of `pushes` pushes to reach a tolerance, the ones after probing."""
    return pushes - min(record["probe_pushes"], pushes)


def error_after(record: Record, pushes: int) -> float | None:
    """The filter's normalized MAP error after `pushes` pushes, or None if the
    episode has no filter or ended sooner."""
    errors = record.get("estimation_errors", [])
    return errors[pushes - 1] if len(errors) >= pushes else None


@cache
def _grid_points() -> tuple[np.ndarray, np.ndarray]:
    """The estimator's hypothesis grid as an (N, 3) array, and its spans."""
    grid = make_grid(GridSpec(), reference_object().parts)
    return np.array([g.as_array() for g in grid]), grid_spans(grid)


def grid_floor(record: Record) -> float:
    """The parameter error of the grid point nearest the episode's true eta:
    the MAP is a grid point, so its error cannot be smaller."""
    points, spans = _grid_points()
    offsets = (points - np.asarray(record["true_eta"])) / spans
    return float(np.linalg.norm(offsets, axis=1).min())


def error_or_last(record: Record, pushes: int) -> float:
    """The filter's MAP error after `pushes` pushes; an episode that ended
    sooner keeps its final estimate."""
    errors = record["estimation_errors"]
    return errors[min(pushes, len(errors)) - 1]


def error_after_same_kind(record: Record, pushes: int) -> float | None:
    """As error_after, but None for a probing episode that stopped probing
    sooner (its push `pushes` was not a probe)."""
    if record["probes"] and record["probe_pushes"] < pushes:
        return None
    return error_after(record, pushes)


# The report's condition numbers: the eta sources 1-4, then each prober at
# 1, 2, 3 probes (learned 5-7, random 8-10, long_fast 11-13).
ETA_SOURCE_NUMBERS = {"none": 1, "true_eta": 2, "nominal_eta": 3, "farthest_eta": 4}


def condition_number(name: str) -> int | None:
    """The report's number for condition `name`, or None outside the 13."""
    if name in ETA_SOURCE_NUMBERS:
        return ETA_SOURCE_NUMBERS[name]
    parsed = prober_condition(name)
    if parsed is None or not 1 <= parsed[1] <= 3:
        return None
    return 4 + 3 * PROBERS.index(parsed[0]) + parsed[1]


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


def paired_t_p(differences: np.ndarray) -> float | None:
    """Two-sided one-sample t-test of a zero mean difference; None when it is
    undefined (fewer than two differences, or all equal)."""
    if len(differences) < 2 or np.all(differences == differences[0]):
        return None
    return float(stats.ttest_1samp(differences, 0.0).pvalue)


def mcnemar_p(only_condition: int, only_reference: int) -> float | None:
    """Exact two-sided McNemar test: a binomial test on the discordant seeds."""
    discordant = only_condition + only_reference
    if not discordant:
        return None
    return float(stats.binomtest(only_condition, discordant, 0.5).pvalue)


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
        f"reached_within_{max(BUDGETS)}", "pushes_to_reach_median",
        "pushes_to_reach_mean", "placement_pushes_mean",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        for condition in ordered(conditions):
            records = list(conditions[condition].values())
            for position, yaw in TOLERANCES:
                pushes = np.array([capped_pushes(r, position, yaw) for r in records])
                reached = pushes[pushes < NEVER]
                placement = [
                    placement_pushes(r, int(k))
                    for r, k in zip(records, pushes, strict=True)
                    if k < NEVER
                ]
                rows.append(
                    [
                        name, condition, position * 100, yaw, len(records),
                        *(np.mean(pushes <= b) for b in BUDGETS), len(reached),
                        np.median(reached) if len(reached) else None,
                        reached.mean() if len(reached) else None,
                        np.mean(placement) if placement else None,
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
    """(condition, reference): every condition against "none" (the MPC with
    the estimator and no probing); each eta source against "true_eta" (what a
    parameter error costs); and the learned prober against the others at the
    same number of probes."""
    pairs = [(c, "none") for c in ordered(conditions) if c != "none"]
    pairs += [(c, "true_eta") for c in ETA_SOURCES]
    for condition in ordered(conditions):
        parsed = prober_condition(condition)
        if parsed is not None and parsed[0] != "learned":
            pairs.append((f"learned:{parsed[1]}", condition))
    return [(c, ref) for c, ref in pairs if c in conditions and ref in conditions]


def paired_pushes(
    conditions: Conditions,
    condition: str,
    reference: str,
    position: float,
    yaw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pushes to reach the tolerance on the seeds both conditions ran, in seed
    order; NEVER where an episode never reaches it."""
    seeds = sorted(set(conditions[condition]) & set(conditions[reference]))
    return tuple(  # type: ignore[return-value]
        np.array([capped_pushes(conditions[c][s], position, yaw) for s in seeds])
        for c in (condition, reference)
    )


def paired_placement_pushes(
    conditions: Conditions, condition: str, reference: str, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Placement pushes (probes excluded) for paired_pushes' result `a`, `b`."""
    seeds = sorted(set(conditions[condition]) & set(conditions[reference]))
    return tuple(  # type: ignore[return-value]
        np.array(
            [
                placement_pushes(conditions[c][s], int(k))
                for s, k in zip(seeds, pushes, strict=True)
            ]
        )
        for c, pushes in ((condition, a), (reference, b))
    )


def efficiency_cells(diff: np.ndarray) -> list[object]:
    """Mean difference, its 95% t interval, paired t p and Wilcoxon p."""
    if not len(diff):
        return [None] * 5
    return [*mean_ci(diff), paired_t_p(diff), wilcoxon_p(diff)]


def paired_placement_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "condition", "reference", "position_tolerance_cm",
        "yaw_tolerance_deg", "seeds", f"condition_success_within_{max(BUDGETS)}",
        f"reference_success_within_{max(BUDGETS)}", "only_condition_succeeds",
        "only_reference_succeeds", "mcnemar_p", "both_succeed",
        "total_pushes_diff_mean", "total_pushes_diff_ci95_low",
        "total_pushes_diff_ci95_high", "total_pushes_paired_t_p",
        "total_pushes_wilcoxon_p", "placement_pushes_diff_mean",
        "placement_pushes_diff_ci95_low", "placement_pushes_diff_ci95_high",
        "placement_pushes_paired_t_p", "placement_pushes_wilcoxon_p",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        for condition, reference in placement_comparisons(conditions):
            for position, yaw in TOLERANCES:
                a, b = paired_pushes(conditions, condition, reference, position, yaw)
                only_condition = int(np.sum((a < NEVER) & (b == NEVER)))
                only_reference = int(np.sum((b < NEVER) & (a == NEVER)))
                both = (a < NEVER) & (b < NEVER)
                pa, pb = paired_placement_pushes(conditions, condition, reference, a, b)
                rows.append(
                    [
                        name, condition, reference, position * 100, yaw, len(a),
                        np.mean(a < NEVER), np.mean(b < NEVER), only_condition,
                        only_reference, mcnemar_p(only_condition, only_reference),
                        int(both.sum()), *efficiency_cells((a - b)[both]),
                        *efficiency_cells((pa - pb)[both]),
                    ]
                )  # fmt: skip
    return header, rows


# The confirmatory run's tests, fixed before it ran (docs/system.md): set,
# condition, reference, and tolerance (m, deg).
CONFIRMATORY = ("far_confirmatory", "learned:1", "none", (0.01, 10.0))
ALPHA = 0.05
NO_HARM_PUSHES = 1.0  # a probe "does not hurt" if the CI's upper end is below


def confirmatory_table(sets: dict[str, Conditions]) -> Table:
    """Primary: success within the full budget, exact McNemar at ALPHA.
    Secondary: the paired difference in pushes to reach the tolerance with
    never-reaching episodes counted as NEVER, and its 95% t interval."""
    header = [
        "set", "condition", "reference", "position_tolerance_cm",
        "yaw_tolerance_deg", "seeds", f"condition_success_within_{max(BUDGETS)}",
        f"reference_success_within_{max(BUDGETS)}", "only_condition_succeeds",
        "only_reference_succeeds", "mcnemar_p", "primary_significant",
        "pushes_diff_mean_never_as_21", "pushes_diff_ci95_low",
        "pushes_diff_ci95_high", "does_not_hurt",
    ]  # fmt: skip
    name, condition, reference, (position, yaw) = CONFIRMATORY
    conditions = sets.get(name, {})
    if condition not in conditions or reference not in conditions:
        return header, []
    a, b = paired_pushes(conditions, condition, reference, position, yaw)
    only_condition = int(np.sum((a < NEVER) & (b == NEVER)))
    only_reference = int(np.sum((b < NEVER) & (a == NEVER)))
    p = mcnemar_p(only_condition, only_reference)
    mean, low, high = mean_ci(a - b)
    row = [
        name, condition, reference, position * 100, yaw, len(a),
        np.mean(a < NEVER), np.mean(b < NEVER), only_condition, only_reference,
        p, p is not None and p < ALPHA, mean, low, high,
        high is not None and high < NO_HARM_PUSHES,
    ]  # fmt: skip
    return header, [row]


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


def fixed_eta_costs(
    conditions: Conditions, condition: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per seed both `condition` and "true_eta" reach COMPARISON_TOLERANCE: the
    range-normalized error of the fixed eta `condition` planned with, and its
    extra pushes against "true_eta"."""
    position, yaw = COMPARISON_TOLERANCE
    a, b = paired_pushes(conditions, condition, "true_eta", position, yaw)
    seeds = sorted(set(conditions[condition]) & set(conditions["true_eta"]))
    errors = np.array([conditions[condition][s]["plan_eta_error"] for s in seeds])
    both = (a < NEVER) & (b < NEVER)
    return errors[both], (a - b)[both]


def sensitivity_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "condition", "seeds_both_succeed", "eta_error_min",
        "eta_error_median", "eta_error_max", "extra_pushes_vs_true_mean",
        "extra_pushes_ci95_low", "extra_pushes_ci95_high", "paired_t_p",
        "spearman_rho", "spearman_p",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        if "true_eta" not in conditions:
            continue
        for condition in FIXED_ETA_SOURCES:
            if condition not in conditions:
                continue
            errors, extra = fixed_eta_costs(conditions, condition)
            rho = stats.spearmanr(errors, extra) if len(errors) > 2 else None
            rows.append(
                [
                    name, condition, len(errors), errors.min(), np.median(errors),
                    errors.max(), *mean_ci(extra), paired_t_p(extra),
                    rho.statistic if rho else None, rho.pvalue if rho else None,
                ]
            )  # fmt: skip
    return header, rows


def probe_estimation_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "condition", "after_pushes", "seeds", "error_mean",
        "diff_vs_none_mean", "diff_ci95_low", "diff_ci95_high", "paired_t_p",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        none = conditions.get("none", {})
        if not none or not all(r.get("estimation_errors") for r in none.values()):
            continue
        largest: dict[str, str] = {}
        for condition in ordered(conditions):
            parsed = prober_condition(condition)
            if parsed is not None:
                largest[parsed[0]] = condition
        for condition in ["none", *largest.values()]:
            seeds = sorted(set(conditions[condition]) & set(none))
            for pushes in range(1, PROBE_ESTIMATION_PUSHES + 1):
                own = np.array(
                    [error_or_last(conditions[condition][s], pushes) for s in seeds]
                )
                base = np.array([error_or_last(none[s], pushes) for s in seeds])
                diff = own - base
                comparison = (
                    [None] * 4
                    if condition == "none"
                    else [*mean_ci(diff), paired_t_p(diff)]
                )
                rows.append(
                    [name, condition, pushes, len(seeds), own.mean(), *comparison]
                )
    return header, rows


def estimator_error_table(sets: dict[str, Conditions]) -> Table:
    header = [
        "set", "after_pushes", "seeds", "episodes_running", "error_median",
        "error_p90", "grid_floor_median",
    ]  # fmt: skip
    rows = []
    for name, conditions in sets.items():
        records = [
            r for r in conditions.get("none", {}).values() if r.get("estimation_errors")
        ]
        if not records:
            continue
        floor = float(np.median([grid_floor(r) for r in records]))
        for pushes in range(1, ESTIMATION_PUSHES + 1):
            errors = [error_or_last(r, pushes) for r in records]
            running = sum(len(r["estimation_errors"]) >= pushes for r in records)
            rows.append(
                [
                    name, pushes, len(errors), running, np.median(errors),
                    np.percentile(errors, 90), floor,
                ]
            )  # fmt: skip
    return header, rows


TABLES: dict[str, Callable[[dict[str, Conditions]], Table]] = {
    "sets": sets_table,
    "success": success_table,
    "outcomes": outcomes_table,
    "paired_placement": paired_placement_table,
    "confirmatory": confirmatory_table,
    "estimation": estimation_table,
    "paired_estimation": paired_estimation_table,
    "sensitivity": sensitivity_table,
    "probe_estimation": probe_estimation_table,
    "estimator_error": estimator_error_table,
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
