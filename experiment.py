"""
experiment.py
=============
The sweep engine. The key design decision, upgraded from earlier drafts:
every agent type being compared at one "sweep point" (one setting of
smoothness/sigma/k/H) is run on the SAME landscape draw and the SAME
starting positions. That makes the comparison PAIRED -- for landscape
draw i, `row["fertility"] - row["baseline"]` is a same-landscape,
same-starts difference, not a comparison across two independently-noisy
landscapes. Paired differences have much lower variance than unpaired
ones for the same amount of compute, which is what makes it feasible to
put honest error bars on modest-sized runs rather than needing enormous
sample sizes -- the same logic behind Huang (2024)'s own `diff` column.

Everything here returns a tidy pandas.DataFrame: one row per (sweep point,
landscape draw), one column per agent type. figures.py turns these into
plots; run_study.py is the only file you need to edit to change what's
being swept.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Sequence, Dict, List
import numpy as np
import pandas as pd

from landscape import generate_landscape
from indicators import fertility, non_brittleness
from agent import Agent


# Step-set regimes for the "small / large / mixed" robustness dimension
# (Section 1.5). Illustrative, not values from the paper -- it asks for
# this sweep without pinning down H itself. Scaled relative to L=2000.
STEP_SETS: Dict[str, List[int]] = {
    "small": [1, 2, 3],
    "large": [50, 100, 150],
    "mixed": [1, 20, 100],
}

# Name -> (accuracy_weight, fertility_weight, brittleness_weight). All
# four use wV=1 (the paper's own normalization); "baseline" is the
# accuracy-only hill-climber, the others are promise-sensitive variants.
# For arbitrary/continuous weight combinations (any wV, wF, wB, not just
# these four named presets) see WeightPoint / run_weight_sweep below.
AGENT_SPECS: Dict[str, tuple] = {
    "baseline": (1.0, 0.0, 0.0),
    "fertility": (1.0, 1.0, 0.0),
    "non_brittleness": (1.0, 0.0, 1.0),
    "both": (1.0, 1.0, 1.0),
}


@dataclass
class SweepPoint:
    """One setting of the landscape/noise/indicator parameters. Which
    agent types get compared at this point is passed separately to
    `run_sweep`, not stored here, since the same set of points is often
    reused with different agent-type comparisons (e.g. Figure 2 only
    needs "baseline" and "both")."""
    smoothness: float
    sigma: float
    r: int = 5
    k: float = 9.0
    H_name: str = "mixed"


def run_point(point: SweepPoint, agent_names: Sequence[str], n_starts: int,
              length: int, vmax: float, rng: np.random.Generator) -> Dict[str, float]:
    """
    Draw ONE landscape under `point`, then run every agent type in
    `agent_names` from the SAME `n_starts` starting positions on it.
    Returns {agent_name: mean true accuracy of commitments}.
    """
    V = generate_landscape(length, point.smoothness, vmax, rng=rng)
    F = fertility(V, point.r)
    B = non_brittleness(V, point.r)
    H = STEP_SETS[point.H_name]

    if n_starts >= length:
        starts = np.arange(length)
    else:
        starts = rng.choice(length, size=n_starts, replace=False)

    result: Dict[str, float] = {}
    for name in agent_names:
        wV, wF, wB = AGENT_SPECS[name]
        scores = np.empty(len(starts))
        for i, start in enumerate(starts):
            # Fresh agent per starting position (see agent.py / README for
            # why): each trial is an independent "started here, no prior
            # history" repetition, matching Huang's own calc_score().
            a = Agent(V, F, B, sigma=point.sigma, k=point.k, wV=wV, wF=wF, wB=wB, rng=rng)
            final_cell = a.search(int(start), H)
            scores[i] = a.true_accuracy_of(final_cell)
        result[name] = float(scores.mean())
    return result


# --------------------------------------------------------------------- #
# Arbitrary (wV, wF, wB) exploration -- not just the four named presets
# --------------------------------------------------------------------- #

@dataclass
class WeightPoint:
    """One point in weight space to test, at fixed landscape/noise settings."""
    wF: float
    wB: float
    wV: float = 1.0
    label: str = ""


def run_weight_sweep(weight_points: Sequence[WeightPoint], smoothness: float, sigma: float,
                      n_landscapes: int, n_starts: int, r: int = 5, k: float = 9.0,
                      H_name: str = "mixed", length: int = 2000, vmax: float = 100.0,
                      base_seed: int = 0, compare_to_baseline: bool = True) -> pd.DataFrame:
    """
    For each (wV, wF, wB) in `weight_points`, run on `n_landscapes`
    landscape draws (paired against a wV=1,wF=0,wB=0 baseline agent on the
    SAME draws, if compare_to_baseline). One row per (weight point, draw).
    This is the general-purpose version of run_sweep/run_point for when
    you want to move wV, wF, and wB continuously rather than pick from the
    four AGENT_SPECS presets -- e.g. for a heatmap over (wF, wB), or to
    check that scaling (wV, wF, wB) together doesn't change anything (see
    the note in agent.py).
    """
    H = STEP_SETS[H_name]
    rows = []
    for wp_id, wp in enumerate(weight_points):
        for draw in range(n_landscapes):
            seed = base_seed + 1000 * wp_id + draw
            rng = np.random.default_rng(seed)
            V = generate_landscape(length, smoothness, vmax, rng=rng)
            F = fertility(V, r)
            B = non_brittleness(V, r)
            starts = (np.arange(length) if n_starts >= length
                      else rng.choice(length, size=n_starts, replace=False))

            scores = np.empty(len(starts))
            base_scores = np.empty(len(starts)) if compare_to_baseline else None
            for i, start in enumerate(starts):
                a = Agent(V, F, B, sigma=sigma, k=k, wV=wp.wV, wF=wp.wF, wB=wp.wB, rng=rng)
                scores[i] = a.true_accuracy_of(a.search(int(start), H))
                if compare_to_baseline:
                    a0 = Agent(V, F, B, sigma=sigma, k=k, wV=1.0, wF=0.0, wB=0.0, rng=rng)
                    base_scores[i] = a0.true_accuracy_of(a0.search(int(start), H))

            row = {"wp_id": wp_id, "draw": draw, "label": wp.label,
                   "wV": wp.wV, "wF": wp.wF, "wB": wp.wB,
                   "mean_true_accuracy": float(scores.mean())}
            if compare_to_baseline:
                row["baseline_mean_true_accuracy"] = float(base_scores.mean())
                row["advantage"] = row["mean_true_accuracy"] - row["baseline_mean_true_accuracy"]
            rows.append(row)
    return pd.DataFrame(rows)


def run_sweep(points: Sequence[SweepPoint], agent_names: Sequence[str],
              n_landscapes: int, n_starts: int,
              length: int = 2000, vmax: float = 100.0,
              base_seed: int = 0) -> pd.DataFrame:
    """
    Run every point in `points` over `n_landscapes` independent landscape
    draws, comparing `agent_names` PAIRED on each draw. One row per
    (point, draw); one column per agent name plus the point's parameters.
    """
    rows = []
    for point_id, point in enumerate(points):
        for draw in range(n_landscapes):
            seed = base_seed + 1000 * point_id + draw
            rng = np.random.default_rng(seed)
            scores = run_point(point, agent_names, n_starts, length, vmax, rng)
            row = {
                "point_id": point_id, "draw": draw,
                "smoothness": point.smoothness, "sigma": point.sigma,
                "r": point.r, "k": point.k, "H_name": point.H_name,
            }
            row.update(scores)
            rows.append(row)
    return pd.DataFrame(rows)


def raw_summary(df: pd.DataFrame, agent_names: Sequence[str],
                 group_cols: Sequence[str]) -> pd.DataFrame:
    """
    Mean +/- standard error of each agent's RAW (not paired-differenced)
    score, per group -- what you want for a figure that plots one line
    per agent type (e.g. Figure 1: accuracy vs. sigma, one line each for
    baseline / fertility / non_brittleness / both).
    """
    id_cols = list(dict.fromkeys(list(group_cols) + ["point_id", "draw"]))
    melted = df.melt(id_vars=id_cols, value_vars=list(agent_names),
                      var_name="agent", value_name="score")
    grouped = melted.groupby(list(group_cols) + ["agent"])["score"]
    out = grouped.agg(mean="mean", std="std", n="count").reset_index()
    out["se"] = out["std"] / np.sqrt(out["n"])
    return out


def paired_summary_multi(df: pd.DataFrame, treatments: Sequence[str],
                          baseline: str = "baseline",
                          group_cols: Sequence[str] = ()) -> pd.DataFrame:
    """Like paired_summary, but for several treatments at once, stacked
    into one table with an 'agent' column -- handy for figures that
    compare several promise-sensitive variants side by side (Figure 4)."""
    parts = []
    for t in treatments:
        s = paired_summary(df, treatment=t, baseline=baseline, group_cols=group_cols).copy()
        s["agent"] = t
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def paired_summary(df: pd.DataFrame, treatment: str, baseline: str = "baseline",
                    group_cols: Sequence[str] = ()) -> pd.DataFrame:
    """
    Collapse a run_sweep() DataFrame into, per group (e.g. per sigma
    value), the mean paired advantage (treatment - baseline) and its
    standard error across landscape draws -- the numbers figures.py plots
    as error bars.
    """
    d = df.copy()
    d["advantage"] = d[treatment] - d[baseline]
    if not group_cols:
        group_cols = ["point_id"]
    grouped = d.groupby(list(group_cols))["advantage"]
    summary = grouped.agg(mean="mean", std="std", n="count").reset_index()
    summary["se"] = summary["std"] / np.sqrt(summary["n"])
    # carry the point's other parameters along for convenience in plotting
    other_cols = [c for c in ["smoothness", "sigma", "k", "H_name"] if c not in group_cols]
    first_vals = d.groupby(list(group_cols))[other_cols].first().reset_index()
    return summary.merge(first_vals, on=list(group_cols))
