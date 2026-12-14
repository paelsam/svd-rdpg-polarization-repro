"""Figures 3, 4 and 5 of the article from the CSV files in results/.

Figure 3 (figures/fig3_heatmaps.png): mean d_hat over the (p_intra, p_inter)
grid for k = 2, 3, 4, from results/prob_grid_results.csv. Figures 4 and 5
(figures/fig4_kde_fixed.png, figures/fig5_quantiles.png): distribution of the
per-topic slope and relative differences between controversial and
non-controversial topics, from results/graph_metrics_with_slope_2.csv.

The plotting code is that of the manuscript's make_fig3.py and make_fig45.py
(which in turn follow ProbGridHeatmap.ipynb cell 9 and TwitterGraphs.ipynb
cell 15). Output at 300 dpi.

Usage:
    uv run scripts/04_make_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- Figure 3
P_VALUES = np.round(np.arange(0.1, 1.01, 0.1), 1)
BLOCK_SIZE = 100
PANEL_K = [2, 3, 4]


def prob_grid_to_matrix(df, p_values, k, block_size):
    sub = df[df["k"] == k] if "k" in df.columns else df
    if "block_size" in sub.columns:
        sub = sub[sub["block_size"] == block_size]
    mean_d = sub.groupby(["p_intra", "p_inter"])["d_hat"].mean().reset_index()
    pivot = mean_d.pivot(index="p_inter", columns="p_intra", values="d_hat")
    return pivot.reindex(index=p_values, columns=p_values).to_numpy()


def plot_d_hat_panel(df, k_values=PANEL_K, p_values=P_VALUES, block_size=BLOCK_SIZE, save_path=None):
    n_levels = max(k_values)
    # Muted sequential palette (light to dark blue-gray); excluded cells in light gray with hatching.
    cmap = ListedColormap(plt.cm.Blues(np.linspace(0.25, 0.9, n_levels)))
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm(np.arange(0.5, n_levels + 1.5, 1.0), cmap.N)

    fig, axes = plt.subplots(1, len(k_values), figsize=(15, 5.2), constrained_layout=True)
    excluded = {}
    for ax, k in zip(axes, k_values):
        matrix = prob_grid_to_matrix(df, p_values, k=k, block_size=block_size)
        outliers = matrix > k + 0.5
        excluded[k] = int(outliers.sum())
        im = ax.imshow(np.ma.masked_where(outliers, matrix), origin="lower", cmap=cmap, norm=norm)
        for (i, j) in zip(*np.where(outliers)):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                       edgecolor="#8c8c8c", linewidth=0))
        ticks = np.arange(len(p_values))
        labels = [f"{p:.1f}" for p in p_values]
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)
        ax.set_xlabel(r"$p_{intra}$", fontsize=13)
        ax.set_ylabel(r"$p_{inter}$", fontsize=13)
        ax.set_title(f"k = {k}", fontsize=14)
    cbar = fig.colorbar(im, ax=axes, ticks=list(range(1, n_levels + 1)), shrink=0.85, pad=0.02)
    cbar.set_label(r"Mean of $\hat{d}$", fontsize=13)
    axes[0].legend(
        handles=[Patch(facecolor="#d9d9d9", edgecolor="#8c8c8c", hatch="///", label=r"Mean of $\hat{d}$ greater than $k$ (excluded)")],
        loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=11,
    )
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return excluded


# ------------------------------------------------------------ Figures 4, 5
PANEL_BINS = [5, 8, 12, 24]
# Muted palette: slate blue for positive differences / controversial, gray for negative / non-controversial.
C_POS, C_NEG = "#4f6d8a", "#a6a6a6"


def relative_difference(data, n_bins, scheme):
    x = data["embedding_dimension_slope"]
    if scheme == "fixed":
        binned = pd.cut(x, bins=n_bins, duplicates="drop")
    else:
        binned = pd.qcut(x, q=n_bins, duplicates="drop")
    freq = pd.crosstab(binned, data["controversial"]).reindex(columns=[False, True], fill_value=0)
    relative = freq.div(freq.sum(axis=0).replace(0, np.nan), axis=1)
    return relative[True] - relative[False]


def plot_difference(ax, diff, title):
    diff.plot(kind="bar", ax=ax, color=[C_POS if v > 0 else C_NEG for v in diff], edgecolor="#4d4d4d", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(r"$\beta$ bin")
    ax.set_ylabel(r"Relative difference $\delta_k$")
    ax.tick_params(axis="x", labelrotation=60, labelsize=7)
    for label in ax.get_xticklabels():
        label.set_ha("right")


def plot_slope_panels(slopes, out4, out5):
    # Figure 4: KDE and fixed-width discretization
    fig = plt.figure(figsize=(17, 7), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    ax_kde = fig.add_subplot(grid[:, 0])
    for value, label, color in [(True, "Controversial", C_POS), (False, "Non-controversial", C_NEG)]:
        sns.kdeplot(data=slopes[slopes["controversial"] == value], x="embedding_dimension_slope",
                    fill=True, alpha=0.35, linewidth=1.2, label=label, color=color, ax=ax_kde)
    ax_kde.set_title("(a) Kernel density estimate", fontsize=11)
    ax_kde.set_xlabel(r"Slope $\beta$ of the embedding dimension")
    ax_kde.set_ylabel("Density")
    ax_kde.legend()
    for (row, col, tag), n_bins in zip([(0, 1, "b"), (0, 2, "c"), (1, 1, "d"), (1, 2, "e")], PANEL_BINS):
        plot_difference(fig.add_subplot(grid[row, col]), relative_difference(slopes, n_bins, "fixed"),
                        f"({tag}) Fixed width, {n_bins} bins")
    fig.savefig(out4, dpi=300, bbox_inches="tight")

    # Figure 5: quantile discretization
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), constrained_layout=True)
    for ax, tag, n_bins in zip(axes.ravel(), "abcd", PANEL_BINS):
        plot_difference(ax, relative_difference(slopes, n_bins, "quantile"),
                        f"({tag}) Quantiles, {n_bins} bins")
    fig.savefig(out5, dpi=300, bbox_inches="tight")

    # Sanity numbers quoted in the text
    for value in (True, False):
        s = slopes.loc[slopes["controversial"] == value, "embedding_dimension_slope"]
        print("controversial" if value else "non-controversial", "n=", len(s), "median=", s.median(),
              "min=", s.min(), "max=", s.max(), "neg=", (s < 0).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    grid = pd.read_csv(args.results_dir / "prob_grid_results.csv")
    out3 = args.figures_dir / "fig3_heatmaps.png"
    print("excluded cells per k:", plot_d_hat_panel(grid, save_path=out3))
    print(f"wrote {out3}")

    slopes = pd.read_csv(args.results_dir / "graph_metrics_with_slope_2.csv")
    slopes["controversial"] = slopes["controversial"].astype(bool)
    out4, out5 = args.figures_dir / "fig4_kde_fixed.png", args.figures_dir / "fig5_quantiles.png"
    plot_slope_panels(slopes, out4, out5)
    print(f"wrote {out4} and {out5}")


if __name__ == "__main__":
    main()
