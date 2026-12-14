"""Stochastic block model grid of the article (Figure 3).

``create_polarized_matrix`` and ``run_prob_grid_experiment`` are taken verbatim
from ``ProbGridHeatmap.ipynb`` (cells 2, 4 and 5). The only additions are the
``use_gpu`` and ``n_jobs`` arguments, passed through to the estimator.

For every cell ``(k, p_intra, p_inter)`` and every ``run`` a graph is drawn
with ``networkx.stochastic_block_model`` (``k`` blocks of ``block_size`` nodes,
seed ``seed_base + run``), its binary adjacency matrix is built with
``networkx.to_numpy_array`` and the embedding dimension is estimated from the
singular values.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .estimator import embedding_dimension, truncated_svd

#: Parameters of the grid reported in the article.
P_VALUES = np.array([i / 10 for i in range(1, 11)])
BLOCK_SIZE = 100
K_VALUES = [2, 3, 4]
RUNS = 100
SEED_BASE = 42


def create_polarized_matrix(k: int, p_intra: float, p_inter: float) -> np.ndarray:
    """Block probability matrix with ``p_intra`` on the diagonal and ``p_inter`` elsewhere."""
    P = np.full((k, k), p_inter)
    np.fill_diagonal(P, p_intra)
    return P


def _cell_key(k, p_intra, p_inter, block_size):
    return (int(k), round(float(p_intra), 10), round(float(p_inter), 10), int(block_size))


def run_prob_grid_experiment(
    p_values: np.ndarray = P_VALUES,
    k_values: list[int] = K_VALUES,
    block_size: int = BLOCK_SIZE,
    runs: int = RUNS,
    seed_base: int = SEED_BASE,
    existing: pd.DataFrame | None = None,
    use_gpu: bool = False,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Estimate ``d_hat`` for every ``(k, p_intra, p_inter, run)`` of the grid.

    Returns a data frame with columns ``k, block_size, p_intra, p_inter, run,
    seed, d_hat``. Cells already present in ``existing`` are not recomputed.
    ``use_gpu`` selects the CuPy float32 SVD; ``n_jobs`` is passed to
    :func:`svd_rdpg.estimator.embedding_dimension`.
    """
    if existing is not None and "k" not in existing.columns:
        existing = existing.assign(k=2)
    if existing is not None and "block_size" not in existing.columns:
        existing = existing.assign(block_size=BLOCK_SIZE)

    results = existing.to_dict("records") if existing is not None else []
    done = (
        {
            _cell_key(k, p_intra, p_inter, bs)
            for k, p_intra, p_inter, bs in zip(
                existing["k"], existing["p_intra"], existing["p_inter"], existing["block_size"]
            )
        }
        if existing is not None
        else set()
    )
    cells = [(p_intra, p_inter) for p_inter in p_values for p_intra in p_values]
    pending = [
        (k, p_intra, p_inter)
        for k in k_values
        for p_intra, p_inter in cells
        if _cell_key(k, p_intra, p_inter, block_size) not in done
    ]
    total = len(pending) * runs
    n_done = 0

    for k, p_intra, p_inter in pending:
        sizes = [block_size] * k
        P = create_polarized_matrix(k, p_intra, p_inter)
        p_intra = round(float(p_intra), 10)
        p_inter = round(float(p_inter), 10)
        for run in range(runs):
            seed = seed_base + run
            G = nx.stochastic_block_model(sizes, P, seed=seed)
            d_hat = embedding_dimension(truncated_svd(nx.to_numpy_array(G), use_gpu=use_gpu), n_jobs=n_jobs)
            results.append(
                {
                    "k": k,
                    "block_size": block_size,
                    "p_intra": p_intra,
                    "p_inter": p_inter,
                    "run": run,
                    "seed": seed,
                    "d_hat": d_hat,
                }
            )
            n_done += 1
            if total and (n_done % 50 == 0 or n_done == total):
                print(f"{n_done}/{total} graphs", flush=True)

    return pd.DataFrame(results)
