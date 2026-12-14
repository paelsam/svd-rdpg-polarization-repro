"""Case study (Figures 4 and 5): d_hat per network and slope per topic.

Taken from ``TwitterGraphs.ipynb`` (cells 1, 3, 4 and 5) with paths as
arguments. Step 1 keeps the topics that have networks in at least two periods
(p1, p2, p3), reads each ``{name}_{period}.edgelist`` as a directed graph with
unit weights, computes its metrics and the embedding dimension of its binary
adjacency matrix, and writes results/graphs_summary_metrics.csv (one row per
network). Step 2 orders the periods p1 < p2 < p3, fits
``np.polyfit(range(T), d_hat, 1)`` per topic and writes
results/graph_metrics_with_slope_2.csv (one row per topic; ``controversial``
is 1/0 and ``controversial_numbers`` is 1 for controversial, 2 otherwise, as in
the paper's file).

Two details differ from the notebook on purpose: topics are visited in sorted
order (the notebook iterated a ``set``, whose order changes between Python
processes), and the per-topic file keeps only the columns of the paper's file.

Usage:
    uv run scripts/03_compute_case_study.py
"""

from __future__ import annotations

import argparse
import pathlib
import re
import time

import networkx as nx
import numpy as np
import pandas as pd

from svd_rdpg.estimator import embedding_dimension, truncated_svd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def find_name_variants(data_path: pathlib.Path) -> dict[str, list[str]]:
    """Map topic name -> periods present, for topics with more than one period (cell 3)."""
    DATA_FILES = sorted(data_path.glob("*.edgelist"))

    unique_names = set()
    for file in DATA_FILES:
        match = re.match(r"(.*?)(?:_p[123])?\.edgelist", file.name)
        if match:
            unique_names.add(match.group(1))

    name_variants = {name: [] for name in sorted(unique_names)}
    for file in DATA_FILES:
        name_variant = file.stem.split("_")
        name_variants[name_variant[0]].append(name_variant[1])

    print(f"Total unique names (before filtering): {len(name_variants)}")

    # Filter names to only those that have more than one variant
    name_variants = {name: variants for name, variants in name_variants.items() if len(variants) > 1}

    print(f"Total unique names (after filtering): {len(name_variants)}")

    total_networks = sum(len(variants) for variants in name_variants.values())
    print(f"Total networks: {total_networks}")
    return name_variants


def summarize_graphs(name_variants: dict[str, list[str]], data_path: pathlib.Path, n_jobs: int = -1) -> pd.DataFrame:
    """One row per network with its metrics and embedding dimension (cell 4)."""
    network_info = pd.read_csv(data_path / "network_info.csv")
    graphs_summary = []
    for name, variants in name_variants.items():
        info_rows = network_info[network_info["file_name"].str.contains(name)]
        controversial_list = info_rows["controversial"].tolist()
        single_hashtag_list = info_rows["single_hashtag"].tolist()

        for i, variant in enumerate(variants):
            graph_key = f"{name}_{variant}"
            df = pd.read_csv(data_path / f"{graph_key}.edgelist")
            graph = nx.from_pandas_edgelist(
                df,
                source="retweeter",
                target="retweeted",
                edge_attr="weight",
                create_using=nx.DiGraph(),  # type: ignore
            )  # type: ignore

            nx.set_edge_attributes(graph, 1, "weight")  # type: ignore

            communities = nx.community.louvain_communities(graph, seed=42)
            partition = {node: idx for idx, community in enumerate(communities) for node in community}
            nx.set_node_attributes(graph, partition, "community")
            modularity = nx.community.modularity(graph, communities)
            assortativity = nx.attribute_assortativity_coefficient(graph, "community")

            degrees = [d for n, d in graph.degree()]
            summary = {
                "name": name,
                "variant": variant,
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "controversial": controversial_list[i] if i < len(controversial_list) else None,
                "single_hashtag": single_hashtag_list[i] if i < len(single_hashtag_list) else None,
                "density": nx.density(graph),
                "clustering_coefficient": nx.average_clustering(graph),
                "modularity": modularity,
                "assortativity": assortativity,
                "mean_degree": np.mean(degrees) if degrees else 0.0,
            }

            print(f"{name}: {variant}", flush=True)

            A = nx.to_numpy_array(graph)
            singular_values = truncated_svd(A)
            d_hat = embedding_dimension(singular_values, n_jobs=n_jobs)
            summary["embedding_dimension"] = d_hat

            graphs_summary.append(summary)
    return pd.DataFrame(graphs_summary)


def topic_slopes(graphs_summary_df: pd.DataFrame) -> pd.DataFrame:
    """One row per topic with the slope of the embedding dimension over the periods (cell 5)."""
    # Verify the order of variants
    graphs_summary_df["variant"] = pd.Categorical(graphs_summary_df["variant"], categories=["p1", "p2", "p3"], ordered=True)

    # Sort to ensure consistency
    graphs_summary_df = graphs_summary_df.sort_values(["name", "variant"])

    # Sort by single_hashtag to have those with at least one 1 in single_hashtag first
    graphs_summary_df["single_hashtag"] = graphs_summary_df["single_hashtag"].astype(str)
    graphs_summary_df = graphs_summary_df.sort_values(["name", "single_hashtag"], ascending=[True, False])

    # Group by name
    trend_result = graphs_summary_df.groupby("name").first().reset_index()[["name"]]

    # Add Variants and Controversial columns to trend_result (variants and controversial in one row separated by commas)
    def get_variants_and_controversial(name):
        subset = graphs_summary_df[graphs_summary_df["name"] == name]
        variants = ";".join(subset["variant"].astype(str).tolist())
        controversial = ";".join(subset["controversial"].astype(str).tolist())
        return pd.Series({"variants": variants, "controversial": controversial})

    trend_result[["variants", "controversial"]] = trend_result["name"].apply(get_variants_and_controversial)

    # Create function to get trends for any column
    def get_column_trend(name, column):
        subset = graphs_summary_df[graphs_summary_df["name"] == name]
        values = subset[column].tolist()
        return ";".join(map(str, values))

    for column in ["nodes", "edges", "embedding_dimension"]:
        trend_result[f"{column}"] = trend_result["name"].apply(lambda name: get_column_trend(name, column))

    # Filter to only those names with more or equal than 2 variants
    variant_counts = graphs_summary_df.groupby("name")["variant"].nunique()
    print(f"Number of total unique names: {len(trend_result)}")
    trend_result = trend_result[trend_result["name"].isin(variant_counts[variant_counts >= 2].index)]
    print(f"Number of unique names with at least 2 variants: {len(trend_result)}")

    trend_result["controversial"] = trend_result["controversial"].apply(lambda x: 1 if "1" in x else 0)

    trend_result.reset_index(drop=True, inplace=True)

    def calculate_slope(name):
        subset = graphs_summary_df[graphs_summary_df["name"] == name]
        y = subset["embedding_dimension"].values
        x = np.arange(len(y))
        if len(x) < 2:
            return np.nan
        slope, _ = np.polyfit(x, y, 1)
        return slope

    trend_result["embedding_dimension_slope"] = trend_result["name"].apply(calculate_slope)
    trend_result["controversial_numbers"] = trend_result["controversial"].apply(lambda x: 1 if x == 1 else 2)
    return trend_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=pathlib.Path, default=ROOT / "data" / "TwitterNetworks")
    parser.add_argument("--results-dir", type=pathlib.Path, default=ROOT / "results")
    parser.add_argument("--n-jobs", type=int, default=-1, help="workers for the profile likelihood (default -1 = all cores)")
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = args.results_dir / "graphs_summary_metrics.csv"
    slope_csv = args.results_dir / "graph_metrics_with_slope_2.csv"

    t0 = time.time()
    name_variants = find_name_variants(args.data_dir)
    graphs_summary_df = summarize_graphs(name_variants, args.data_dir, n_jobs=args.n_jobs)
    graphs_summary_df.to_csv(summary_csv, index=False)
    print(f"wrote {summary_csv} ({len(graphs_summary_df)} networks, {time.time() - t0:.0f} s)")

    # Read the file back, as the notebook does, so that the dtypes are those of the CSV.
    trend_result = topic_slopes(pd.read_csv(summary_csv))
    trend_result.to_csv(slope_csv, index=False)
    print(f"wrote {slope_csv} ({len(trend_result)} topics)")


if __name__ == "__main__":
    main()
