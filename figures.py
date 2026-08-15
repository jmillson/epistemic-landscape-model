"""
figures.py
==========
Publication-style matplotlib figures. Each function takes a summary table
produced by experiment.py (raw_summary / paired_summary / paired_summary_multi)
and a save path. Kept separate from run_study.py on purpose: experiment.py
runs the model, figures.py draws pictures of the results, run_study.py
decides what to run today and with what settings. If you want to restyle
every figure at once (colors, fonts, DPI), this is the only file you touch.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from landscape import signed_ring_offset

AGENT_LABELS = {
    "baseline": "Baseline (accuracy only)",
    "fertility": "Fertility-sensitive",
    "non_brittleness": "Non-brittleness-sensitive",
    "both": "Both (fertility + non-brittleness)",
}
AGENT_COLORS = {
    "baseline": "#444444",
    "fertility": "#1b7837",
    "non_brittleness": "#2166ac",
    "both": "#b2182b",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _style_axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25)


def plot_accuracy_vs_sigma(summary, smoothness_value, save_path, agent_order=None):
    """
    Figure 1: mean true accuracy vs. noise level (sigma), one line per
    agent type, +/- 1 standard error shaded.
    `summary` = experiment.raw_summary(df, agent_names, group_cols=["sigma"]).
    """
    agent_order = agent_order or ["baseline", "fertility", "non_brittleness", "both"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    for agent in agent_order:
        sub = summary[summary["agent"] == agent].sort_values("sigma")
        color = AGENT_COLORS.get(agent, None)
        ax.plot(sub["sigma"], sub["mean"], marker="o", label=AGENT_LABELS.get(agent, agent), color=color)
        ax.fill_between(sub["sigma"], sub["mean"] - sub["se"], sub["mean"] + sub["se"],
                         color=color, alpha=0.15)
    _style_axes(ax, "Noise level (\u03c3)", "Mean true accuracy of final commitment",
                f"Does promise-sensitivity help? (smoothness = {smoothness_value:g})")
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_advantage_heatmap(summary, save_path, treatment_label="Both vs. baseline"):
    """
    Figure 2: mean paired advantage (treatment - baseline) as a function
    of smoothness (x-axis) and sigma (y-axis).
    `summary` = experiment.paired_summary(df, treatment=..., group_cols=["smoothness","sigma"]).
    """
    pivot = summary.pivot(index="sigma", columns="smoothness", values="mean").sort_index().sort_index(axis=1)
    v = float(np.nanmax(np.abs(pivot.values))) or 1.0

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:g}" for r in pivot.index])
    ax.set_xlabel("Smoothness")
    ax.set_ylabel("Noise level (\u03c3)")
    ax.set_title(f"Advantage over baseline: {treatment_label}")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean true-accuracy advantage\n(red = promise-sensitivity helps)")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_k_sweep(summary, save_path):
    """
    Figure 3: fertility's advantage over baseline vs. k -- isolates
    whether fertility's benefit comes from a steadier signal (rises with
    k) or from target selection alone (flat, nonzero even at k=1).
    `summary` = experiment.paired_summary(df, treatment="fertility", group_cols=["k"]).
    """
    summary = summary.sort_values("k")
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    ax.errorbar(summary["k"], summary["mean"], yerr=summary["se"],
                marker="o", capsize=4, color=AGENT_COLORS["fertility"], linewidth=2)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(summary["k"])
    _style_axes(ax, "Fertility variance-reduction constant (k)",
                "Fertility advantage over baseline\n(mean true accuracy, paired)",
                "Steadier signal, or better targeting?")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_H_sweep(summary, save_path, agent_order=None, h_order=("small", "mixed", "large")):
    """
    Figure 4: advantage over baseline vs. step-size regime, grouped bars
    per agent type -- tests whether promise-sensitivity substitutes for
    step-based exploration (advantage shrinking as steps get larger would
    indicate substitution).
    `summary` = experiment.paired_summary_multi(df, treatments=[...], group_cols=["H_name"]).
    """
    agent_order = agent_order or ["fertility", "non_brittleness", "both"]
    h_order = list(h_order)
    x = np.arange(len(h_order))
    width = 0.8 / len(agent_order)

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    for i, agent in enumerate(agent_order):
        sub = summary[summary["agent"] == agent].set_index("H_name").loc[h_order]
        ax.bar(x + i * width, sub["mean"], width, yerr=sub["se"], capsize=3,
               label=AGENT_LABELS.get(agent, agent), color=AGENT_COLORS.get(agent))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x + width * (len(agent_order) - 1) / 2)
    ax.set_xticklabels([h.capitalize() for h in h_order])
    _style_axes(ax, "Step-size regime (H)", "Advantage over baseline\n(mean true accuracy, paired)",
                "Does promise-sensitivity substitute for step-based exploration?")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_weight_heatmap(grouped, save_path, value_col="advantage",
                         title="Advantage over baseline across weight combinations"):
    """
    Figure 5: mean outcome as a function of (wF, wB) -- the continuous
    generalization of the four AGENT_SPECS presets. `grouped` must already
    be aggregated to one row per (wF, wB), e.g.
        experiment.run_weight_sweep(...).groupby(["wF","wB"])[["advantage"]].mean().reset_index()
    `value_col` is typically "advantage" (mean_true_accuracy - baseline)
    or "mean_true_accuracy" directly.
    """
    pivot = grouped.pivot(index="wB", columns="wF", values=value_col).sort_index().sort_index(axis=1)
    v = float(np.nanmax(np.abs(pivot.values))) or 1.0

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:g}" for r in pivot.index])
    ax.set_xlabel("Fertility weight (wF)")
    ax.set_ylabel("Non-brittleness weight (wB)")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    label = "Mean true-accuracy advantage\n(red = beats baseline)" if value_col == "advantage" \
        else "Mean true accuracy"
    cbar.set_label(label)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_trajectories(V_true, start, paths, save_path, margin=20,
                       title="Where different weightings send the agent"):
    """
    Figure 6: the true landscape (zoomed to a window covering every path),
    with each weight combination's actual search path overlaid -- this is
    the direct, visual answer to "changing the weights changes where the
    agent moves."

    V_true : the landscape's true accuracy array.
    start  : the shared starting cell every path in `paths` began from.
    paths  : dict {label: [positions...]}, e.g. from
        agent.search(start, H, record_path=True) for several Agent
        instances built with different (wV, wF, wB) on the SAME landscape.
    """
    length = len(V_true)
    offsets_by_label = {label: [signed_ring_offset(p, start, length) for p in path]
                         for label, path in paths.items()}
    all_offsets = [o for offs in offsets_by_label.values() for o in offs]
    lo, hi = min(all_offsets) - margin, max(all_offsets) + margin
    window = np.arange(lo, hi + 1)
    landscape_window = V_true[(start + window) % length]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(window, landscape_window, color="#bbbbbb", linewidth=1.5, zorder=1,
            label="True landscape (V*)")
    ax.scatter([0], [V_true[start]], color="black", s=80, zorder=5, marker="o", label="Start")

    palette = plt.get_cmap("tab10").colors
    for i, (label, offs) in enumerate(offsets_by_label.items()):
        heights = V_true[(start + np.array(offs)) % length]
        color = palette[i % len(palette)]
        ax.plot(offs, heights, marker="o", markersize=5, linewidth=1.5,
                color=color, alpha=0.85, label=label, zorder=3)
        ax.scatter([offs[-1]], [heights[-1]], color=color, s=160, marker="*",
                   zorder=6, edgecolor="black", linewidth=0.6)

    _style_axes(ax, f"Position relative to start (cell {start})", "True accuracy", title)
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
