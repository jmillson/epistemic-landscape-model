"""
run_study.py
============
THE FILE TO EDIT AND RUN. Everything below the SETTINGS block just wires
the engine (landscape.py / indicators.py / agent.py / experiment.py) and
the plotting (figures.py) together into six studies -- four answering
questions the sketch itself raises, plus a weight-space sweep and a
trajectory visualization for exploring accuracy/fertility/non-brittleness
weights directly -- and one bonus sensitivity check. You shouldn't need to
touch any other file to change what gets tested.

    python run_study.py

writes a `results/` folder containing one CSV of raw data and one PNG
figure per study, and prints a running log plus a headline summary at the
end.

Runtime scales with N_LANDSCAPES_* x N_STARTS x (number of sweep points).
The defaults below run in well under a minute; turn them up for final,
paper-ready numbers (see the README).
"""

import os
import numpy as np

from landscape import generate_landscape
from indicators import fertility, non_brittleness, non_brittleness_quantile
from agent import Agent
from experiment import (SweepPoint, run_sweep, raw_summary, paired_summary,
                         paired_summary_multi, STEP_SETS, WeightPoint, run_weight_sweep)
import figures


# ======================================================================
# SETTINGS -- change values here, then run this file. Nothing below this
# block needs editing for a routine re-run with different parameters.
# ======================================================================

OUTPUT_DIR = "results"

LENGTH = 1500            # (2000) ring size, L in the paper
VMAX = 100              # (100.0) accuracy ceiling, Vmax in the paper
RADIUS = 50                # (5) neighbourhood radius for fertility/non-brittleness, r

# Figure 1 (accuracy vs. noise) and Figure 2 (heatmap) share these axes.
SIGMA_VALUES = [0, 2, 4, 6, 8, 10, 12]         # noise levels to test
SMOOTHNESS_VALUES = [1, 2, 3, 4, 5, 6, 7, 8]    # smoothness levels for the heatmap (Figure 2)

# Figures 1, 3, and 4 each fix the OTHER axis at one representative value.
REPRESENTATIVE_SMOOTHNESS = 4.0   # (4.0) used for Figures 1, 3, 4
REPRESENTATIVE_SIGMA = 6.0        # (6.0) used for Figures 3, 4

K_VALUES = [1, 4, 9]              #(1, 4, 9) fertility steadiness sweep, Figure 3

# Statistical power vs. runtime: more landscapes/starts = tighter error
# bars but a slower run. These defaults are a fast, honest demo, not
# final paper numbers -- see GUIDE.md for what to raise them to.
N_LANDSCAPES_MAIN = 25       # (25) independent landscape draws, Figures 1/3/4
N_LANDSCAPES_HEATMAP = 15    # (15) fewer, since the heatmap has many more cells
N_STARTS = 150                # (150) starting positions averaged per landscape draw

SEED = 0           # (0)

AGENT_NAMES = ["baseline", "fertility", "non_brittleness", "both"]

# --- Figure 5: weight-space heatmap -----------------------------------
# wV is held at 1 (the paper's own normalization). Note: scaling wV, wF,
# and wB all together never changes an agent's decisions -- see agent.py's
# docstring, confirmed directly in Study 6 below -- so only the wF/wV and
# wB/wV RATIOS actually matter, which is why sweeping wF and wB at fixed
# wV=1 already covers the interesting space.
WF_GRID = [0.0, 0.5, 1.0, 1.5, 2.0]      # fertility weight values to test
WB_GRID = [0.0, 0.5, 1.0, 1.5, 2.0]      # non-brittleness weight values to test
N_LANDSCAPES_WEIGHT_HEATMAP = 15      #(15)
N_STARTS_WEIGHT_HEATMAP = 100           #(100)

# --- Figure 6: trajectories ---------------------------------------------
# THE place to directly answer "what happens if I change these weights":
# edit, add, or remove (label, wV, wF, wB) entries and rerun to see both
# where each agent ends up AND the path it took to get there.
TRAJECTORY_WEIGHTS = [
    ("Baseline (accuracy only)",   1.0, 0.0, 0.0),
    ("Fertility-heavy",            0.5, 2.0, 0.0),
    ("Non-brittleness-heavy",      0.5, 0.0, 2.0),
    ("Balanced promise-sensitive", 0.5, 0.7, 0.7),
]
TRAJECTORY_START = 300         # (300) ring cell every trajectory starts from
TRAJECTORY_H_NAME = "mixed"    # step-size regime used for the trajectory demo


# ======================================================================
# Below here: wiring, not settings.
# ======================================================================

def save_csv(df, name):
    path = os.path.join(OUTPUT_DIR, name)
    df.to_csv(path, index=False)
    print(f"  saved {path}  ({len(df)} rows)")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    print("=" * 72)
    print("STUDY 1 -- does promise-sensitivity help, and does it depend on noise?")
    print("=" * 72)
    points1 = [SweepPoint(smoothness=REPRESENTATIVE_SMOOTHNESS, sigma=s, r=RADIUS)
               for s in SIGMA_VALUES]
    df1 = run_sweep(points1, AGENT_NAMES, n_landscapes=N_LANDSCAPES_MAIN,
                     n_starts=N_STARTS, length=LENGTH, vmax=VMAX, base_seed=SEED)
    save_csv(df1, "study1_accuracy_vs_sigma.csv")
    summary1 = raw_summary(df1, AGENT_NAMES, group_cols=["sigma"])
    fig1_path = os.path.join(OUTPUT_DIR, "figure1_accuracy_vs_sigma.png")
    figures.plot_accuracy_vs_sigma(summary1, REPRESENTATIVE_SMOOTHNESS, fig1_path)
    print(f"  saved {fig1_path}\n")

    # ------------------------------------------------------------------
    print("=" * 72)
    print("STUDY 2 -- in which (smoothness, noise) regimes does it help most?")
    print("=" * 72)
    points2 = [SweepPoint(smoothness=s, sigma=n, r=RADIUS)
               for s in SMOOTHNESS_VALUES for n in SIGMA_VALUES]
    df2 = run_sweep(points2, ["baseline", "both"], n_landscapes=N_LANDSCAPES_HEATMAP,
                     n_starts=N_STARTS, length=LENGTH, vmax=VMAX, base_seed=SEED + 10_000)
    save_csv(df2, "study2_heatmap.csv")
    summary2 = paired_summary(df2, treatment="both", group_cols=["smoothness", "sigma"])
    fig2_path = os.path.join(OUTPUT_DIR, "figure2_heatmap.png")
    figures.plot_advantage_heatmap(summary2, fig2_path)
    print(f"  saved {fig2_path}\n")

    # ------------------------------------------------------------------
    print("=" * 72)
    print("STUDY 3 -- is fertility's benefit a steadier signal, or better targeting?")
    print("=" * 72)
    points3 = [SweepPoint(smoothness=REPRESENTATIVE_SMOOTHNESS, sigma=REPRESENTATIVE_SIGMA,
                           r=RADIUS, k=k) for k in K_VALUES]
    df3 = run_sweep(points3, ["baseline", "fertility"], n_landscapes=N_LANDSCAPES_MAIN,
                     n_starts=N_STARTS, length=LENGTH, vmax=VMAX, base_seed=SEED + 20_000)
    save_csv(df3, "study3_k_sweep.csv")
    summary3 = paired_summary(df3, treatment="fertility", group_cols=["k"])
    fig3_path = os.path.join(OUTPUT_DIR, "figure3_k_sweep.png")
    figures.plot_k_sweep(summary3, fig3_path)
    print(f"  saved {fig3_path}\n")

    # ------------------------------------------------------------------
    print("=" * 72)
    print("STUDY 4 -- does promise-sensitivity substitute for step-based exploration?")
    print("=" * 72)
    points4 = [SweepPoint(smoothness=REPRESENTATIVE_SMOOTHNESS, sigma=REPRESENTATIVE_SIGMA,
                           r=RADIUS, H_name=h) for h in ["small", "mixed", "large"]]
    df4 = run_sweep(points4, AGENT_NAMES, n_landscapes=N_LANDSCAPES_MAIN,
                     n_starts=N_STARTS, length=LENGTH, vmax=VMAX, base_seed=SEED + 30_000)
    save_csv(df4, "study4_H_sweep.csv")
    summary4 = paired_summary_multi(df4, treatments=["fertility", "non_brittleness", "both"],
                                     group_cols=["H_name"])
    fig4_path = os.path.join(OUTPUT_DIR, "figure4_H_sweep.png")
    figures.plot_H_sweep(summary4, fig4_path)
    print(f"  saved {fig4_path}\n")

    # ------------------------------------------------------------------
    print("=" * 72)
    print("STUDY 5 -- how does the outcome change across the full (wF, wB) grid?")
    print("=" * 72)
    weight_points = [WeightPoint(wF=wf, wB=wb, wV=1.0, label=f"wF={wf:g},wB={wb:g}")
                      for wf in WF_GRID for wb in WB_GRID]
    df5 = run_weight_sweep(weight_points, smoothness=REPRESENTATIVE_SMOOTHNESS,
                            sigma=REPRESENTATIVE_SIGMA, n_landscapes=N_LANDSCAPES_WEIGHT_HEATMAP,
                            n_starts=N_STARTS_WEIGHT_HEATMAP, r=RADIUS, length=LENGTH, vmax=VMAX,
                            base_seed=SEED + 50_000)
    save_csv(df5, "study5_weight_heatmap.csv")
    grouped5 = df5.groupby(["wF", "wB"])[["advantage"]].mean().reset_index()
    fig5_path = os.path.join(OUTPUT_DIR, "figure5_weight_heatmap.png")
    figures.plot_weight_heatmap(grouped5, fig5_path)
    best5 = grouped5.iloc[grouped5["advantage"].idxmax()]
    print(f"  saved {fig5_path}")
    print(f"  best combination in this grid: wF={best5['wF']:g}, wB={best5['wB']:g} "
          f"(advantage {best5['advantage']:+.2f})\n")

    # ------------------------------------------------------------------
    print("=" * 72)
    print("STUDY 6 -- trajectories: watching the weights change where the agent goes")
    print("=" * 72)
    rng_traj = np.random.default_rng(SEED + 60_000)
    V_traj = generate_landscape(LENGTH, REPRESENTATIVE_SMOOTHNESS, VMAX, rng=rng_traj)
    F_traj = fertility(V_traj, RADIUS)
    B_traj = non_brittleness(V_traj, RADIUS)
    H_traj = STEP_SETS[TRAJECTORY_H_NAME]

    paths = {}
    for label, wV, wF, wB in TRAJECTORY_WEIGHTS:
        agent = Agent(V_traj, F_traj, B_traj, sigma=REPRESENTATIVE_SIGMA, k=9.0,
                       wV=wV, wF=wF, wB=wB, rng=np.random.default_rng(SEED + 60_002))
        final, path = agent.search(TRAJECTORY_START, H_traj, record_path=True)
        paths[label] = path
        print(f"  {label:30s} (wV={wV:g}, wF={wF:g}, wB={wB:g}): "
              f"{len(path) - 1} moves -> cell {final}, true accuracy = {V_traj[final]:.2f}")

    fig6_path = os.path.join(OUTPUT_DIR, "figure6_trajectories.png")
    figures.plot_trajectories(V_traj, TRAJECTORY_START, paths, fig6_path)
    print(f"  saved {fig6_path}\n")

    # Sanity check for the claim in agent.py's docstring: scaling
    # (wV, wF, wB) together by the same constant should never change an
    # agent's decisions, since it only rescales s(h) uniformly. Confirmed
    # directly here, on this actual landscape, rather than just asserted.
    a1 = Agent(V_traj, F_traj, B_traj, sigma=REPRESENTATIVE_SIGMA, wV=1.0, wF=0.8, wB=0.3,
               rng=np.random.default_rng(777))
    a2 = Agent(V_traj, F_traj, B_traj, sigma=REPRESENTATIVE_SIGMA, wV=3.0, wF=2.4, wB=0.9,
               rng=np.random.default_rng(777))
    f1 = a1.search(TRAJECTORY_START, H_traj)
    f2 = a2.search(TRAJECTORY_START, H_traj)
    same = f1 == f2
    print(f"  ratio-invariance check: weights (1.0, 0.8, 0.3) -> cell {f1}; "
          f"same ratios x3 = (3.0, 2.4, 0.9) -> cell {f2} "
          f"({'identical, as expected' if same else 'DIFFERENT -- investigate!'})\n")

    # ------------------------------------------------------------------
    print("=" * 72)
    print("BONUS CHECK -- strict-minimum vs. 10th-percentile non-brittleness")
    print("=" * 72)
    n_check = 15
    H_check = STEP_SETS["mixed"]
    correlations, base_scores, strict_scores, quantile_scores = [], [], [], []
    for draw in range(n_check):
        rng = np.random.default_rng(SEED + 40_000 + draw)
        V = generate_landscape(LENGTH, REPRESENTATIVE_SMOOTHNESS, VMAX, rng=rng)
        B_strict = non_brittleness(V, RADIUS)
        B_quantile = non_brittleness_quantile(V, RADIUS, q=0.10)
        correlations.append(float(np.corrcoef(B_strict, B_quantile)[0, 1]))

        starts = rng.choice(LENGTH, size=N_STARTS, replace=False)
        for start in starts:
            a_base = Agent(V, None, B_strict, sigma=REPRESENTATIVE_SIGMA, wB=0.0, rng=rng)
            base_scores.append(a_base.true_accuracy_of(a_base.search(int(start), H_check)))

            a_strict = Agent(V, None, B_strict, sigma=REPRESENTATIVE_SIGMA, wB=1.0, rng=rng)
            strict_scores.append(a_strict.true_accuracy_of(a_strict.search(int(start), H_check)))

            a_quant = Agent(V, None, B_quantile, sigma=REPRESENTATIVE_SIGMA, wB=1.0, rng=rng)
            quantile_scores.append(a_quant.true_accuracy_of(a_quant.search(int(start), H_check)))

    strict_adv = float(np.mean(strict_scores) - np.mean(base_scores))
    quantile_adv = float(np.mean(quantile_scores) - np.mean(base_scores))
    print(f"  correlation between the two non-brittleness fields:  {np.mean(correlations):.3f}")
    print(f"  strict-minimum advantage over baseline:               {strict_adv:+.2f}")
    print(f"  10th-percentile advantage over baseline:              {quantile_adv:+.2f}")
    print(f"  divergence between the two variants:                  {abs(strict_adv - quantile_adv):.2f}\n")

    # ------------------------------------------------------------------
    print("=" * 72)
    print("HEADLINE SUMMARY")
    print("=" * 72)
    s1 = summary1.set_index("agent")
    print(f"At smoothness={REPRESENTATIVE_SMOOTHNESS:g}, averaged across sigma "
          f"{min(SIGMA_VALUES):g}-{max(SIGMA_VALUES):g}:")
    for agent in AGENT_NAMES:
        rows = summary1[summary1["agent"] == agent]
        print(f"  {agent:16s}: mean true accuracy = {rows['mean'].mean():.2f}")
    best_k_row = summary3.iloc[summary3["mean"].idxmax()]
    print(f"\nFertility's advantage peaks at k={best_k_row['k']:g} "
          f"(+{best_k_row['mean']:.2f}, se={best_k_row['se']:.2f}); "
          f"at k=1 it is {summary3[summary3['k'] == 1]['mean'].iloc[0]:+.2f} "
          "-- whatever advantage survives at k=1 is target-selection, not steadiness.")
    print(f"\nAcross the wF x wB grid (Study 5), the best combination tested was "
          f"wF={best5['wF']:g}, wB={best5['wB']:g} (advantage {best5['advantage']:+.2f} "
          f"over baseline) -- edit WF_GRID/WB_GRID above to search a finer or wider grid.")
    print(f"\nAll figures and raw CSVs are in ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
