"""Figure 3 of the article: example retweet networks from the case study data.

Two topics (one controversial, one non-controversial) over the three periods
p1, p2, p3. Each panel shows the largest weakly connected component of the
retweet network (self-loops removed), with node size proportional to in-degree
and the estimated embedding dimension d_hat in the title. The slope beta of
each topic is read from results/graph_metrics_with_slope_2.csv and d_hat from
results/graphs_summary_metrics.csv.

Needs the edge lists in data/TwitterNetworks (see
scripts/02_download_finnish_networks.py) and the two CSV files in results/.
The plotting code is that of the manuscript's make_fig_example_networks.py.
Output at 300 dpi (the manuscript figure was produced at 200 dpi).

Usage:
    uv run scripts/05_make_example_networks.py
    uv run scripts/05_make_example_networks.py --controversial SDP --non-controversial luonto
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

COLORS = {"Controversial": "#c46f3c", "Non-controversial": "#3b6ea8"}
PERIODS = ["p1", "p2", "p3"]


def load_network(data_dir: Path, name: str, period: str) -> nx.DiGraph:
    df = pd.read_csv(data_dir / f"{name}_{period}.edgelist", dtype=str)
    G = nx.DiGraph()
    G.add_edges_from(zip(df["retweeter"], df["retweeted"]))
    return G


def plot_example_networks(topics, data_dir: Path, summary: pd.DataFrame, slopes: pd.DataFrame,
                          out: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2), constrained_layout=True)
    for row, (name, label) in enumerate(topics):
        for col, p in enumerate(PERIODS):
            ax = axes[row, col]
            G = load_network(data_dir, name, p)
            d_hat = int(summary[(summary.name == name) & (summary.variant == p)].embedding_dimension.iloc[0])
            lcc = max(nx.weakly_connected_components(G), key=len)
            H = G.subgraph(lcc).copy()
            H.remove_edges_from(list(nx.selfloop_edges(H)))
            pos = nx.spring_layout(H, seed=1, k=1.2 / np.sqrt(H.number_of_nodes()), iterations=150)
            indeg = dict(H.in_degree())
            size = [4 + 2.2 * indeg[v] for v in H]
            nx.draw_networkx_edges(H, pos, ax=ax, arrows=False, width=0.25, edge_color="#8c8c8c", alpha=0.35)
            nx.draw_networkx_nodes(H, pos, ax=ax, node_size=size, node_color=COLORS[label],
                                   edgecolors="white", linewidths=0.2, alpha=0.9)
            ax.set_title(f"{p}" + r"$\quad\hat{d}$ = " + f"{d_hat}", fontsize=14)
            ax.set_axis_off()
        beta = slopes.loc[name, "embedding_dimension_slope"]
        axes[row, 0].text(-0.04, 0.5, f"#{name}\n{label.lower()}\n" + r"$\beta$ = " + f"{beta:.1f}",
                          transform=axes[row, 0].transAxes, rotation=90, va="center", ha="right",
                          fontsize=13, color=COLORS[label])
    fig.savefig(out, dpi=dpi, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controversial", default="perussuomalaiset", help="name of the controversial topic")
    parser.add_argument("--non-controversial", default="ihmisoikeudet", help="name of the non-controversial topic")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "TwitterNetworks")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "fig_example_networks.png")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        raise SystemExit(f"{args.data_dir} not found: run scripts/02_download_finnish_networks.py first")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(args.results_dir / "graphs_summary_metrics.csv")
    slopes = pd.read_csv(args.results_dir / "graph_metrics_with_slope_2.csv").set_index("name")
    topics = [(args.controversial, "Controversial"), (args.non_controversial, "Non-controversial")]
    plot_example_networks(topics, args.data_dir, summary, slopes, args.out, args.dpi)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
