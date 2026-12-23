# Reproduction: embedding dimension of the SVD-RDPG as a polarization measure

Code and data to reproduce the results and figures of the article (Figures 3
to 6): a stochastic block model experiment on the relation between the
estimated embedding dimension and the number of blocks, and a case study on
183 retweet networks of the 2019 Finnish parliamentary elections.

## Method

A graph is represented by its binary adjacency matrix, whose singular values are
computed in full. The embedding dimension `d_hat` is the point where the
decreasing sequence of singular values splits into a signal group and a noise
group, chosen by the profile-likelihood rule of Zhu and Ghodsi (2006): for every
candidate `q` the two groups are modelled as normal with separate means and a
pooled variance `((q-1) s1 + (p-q-1) s2) / (p-2)`, and `d_hat` is the `q` with
the largest log-likelihood (`src/svd_rdpg/estimator.py`). In the SBM experiment
`d_hat` is estimated on graphs with `k` blocks of 100 nodes over a grid of
within-block and between-block probabilities (`src/svd_rdpg/sbm.py`). In the
case study `d_hat` is estimated for every network and, for each topic with
networks in at least two periods, the slope of `d_hat` over the periods
(`np.polyfit`) is compared between controversial and non-controversial topics.

## Install

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

    uv sync

Library versions are pinned in `pyproject.toml` (numpy 1.26.4, scipy 1.13.1,
networkx 3.5, pandas 2.3.3, matplotlib 3.10.7, seaborn 0.13.2). The optional
GPU backend needs CuPy: `uv sync --extra gpu`.

## Run

    uv run scripts/01_run_sbm_grid.py                 # SBM grid, k = 2, 3, 4, 100 runs per cell
    uv run scripts/02_download_finnish_networks.py    # Zenodo data -> data/TwitterNetworks/
    uv run scripts/03_compute_case_study.py           # d_hat per network, slope per topic
    uv run scripts/04_make_figures.py                 # figures/fig3_heatmaps.png, fig4_kde_fixed.png, fig5_quantiles.png
    uv run scripts/05_make_example_networks.py        # figures/fig_example_networks.png (needs data/TwitterNetworks/)

Script 01 writes `results/prob_grid_results_recomputed.csv` and prints how many
rows differ from the paper's `results/prob_grid_results.csv`. Script 03
overwrites `results/graphs_summary_metrics.csv` and
`results/graph_metrics_with_slope_2.csv`. Script 04 reads only `results/`, so
the figures can be rebuilt without running 01-03. Script 05 reads `results/`
and the edge lists downloaded by script 02. `--help` lists the options of each
script.

The file names in `figures/` predate the final numbering of the article. The
figures of the article correspond to:

- Figure 3: `fig_example_networks.png` (example retweet networks)
- Figure 4: `fig3_heatmaps.png` (SBM heatmaps)
- Figure 5: `fig4_kde_fixed.png` (slope density and fixed-width bins)
- Figure 6: `fig5_quantiles.png` (quantile bins)

Figures 1 and 2 are diagrams drawn in LaTeX and are not part of this repository.

## Files in `results/`

- `prob_grid_results.csv`: the SBM results reported in the paper, rows for
  k = 2, 3, 4 only (columns `k, block_size, p_intra, p_inter, run, seed, d_hat`;
  100 runs per cell, seeds 42-141).
- `graphs_summary_metrics.csv`: one row per network (160 networks: the topics
  with at least two periods) with its metrics and `embedding_dimension`.
- `graph_metrics_with_slope_2.csv`: one row per topic (58 topics: 14 with two
  periods, 44 with three) with the slope `embedding_dimension_slope` and the
  label `controversial` (1/0).

## Data

The case study uses the dataset "Polarized and nonpolarized Twitter networks
from the 2019 Finnish Parliamentary Elections" by Salloum, Chen and Kivelä
(2021), Zenodo, DOI [10.5281/zenodo.8434372](https://doi.org/10.5281/zenodo.8434372),
licence CC BY 4.0 (as stated on Zenodo). Script 02 downloads the 183
`*.edgelist` files and `network_info.csv` into `data/TwitterNetworks/` and
verifies their MD5 checksums; the data are not part of this repository.

## Citation

Citation of the article: to be added once published.
