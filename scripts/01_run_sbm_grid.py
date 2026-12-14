"""Recompute the SBM grid of the article (Figure 3): d_hat for k = 2, 3, 4.

Writes results/prob_grid_results_recomputed.csv (same columns as the paper's
results/prob_grid_results.csv) and, if the paper's file is present, prints the
number of rows whose d_hat differs from it.

Usage:
    uv run scripts/01_run_sbm_grid.py                 # full grid, 100 runs
    uv run scripts/01_run_sbm_grid.py --runs 2        # smoke test
    uv run scripts/01_run_sbm_grid.py --backend gpu   # CuPy float32 SVD, as in the paper
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from svd_rdpg.sbm import BLOCK_SIZE, K_VALUES, P_VALUES, RUNS, SEED_BASE, run_prob_grid_experiment

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKEND = "cpu"
KEY = ["k", "block_size", "p_intra", "p_inter", "run"]


def compare_with_reference(df: pd.DataFrame, reference: Path) -> None:
    ref = pd.read_csv(reference)
    merged = df.merge(ref, on=KEY, how="left", suffixes=("", "_ref"))
    missing = merged["d_hat_ref"].isna()
    diff = (~missing) & (merged["d_hat"] != merged["d_hat_ref"])
    print(f"comparison with {reference}:")
    for k in sorted(merged["k"].unique()):
        sel = merged["k"] == k
        print(f"  k={k}: {int(sel.sum())} rows, {int((diff & sel).sum())} differ, {int((missing & sel).sum())} not in reference")
    print(f"  total: {len(merged)} rows, {int(diff.sum())} differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=RUNS, help=f"runs per cell (default {RUNS}; seeds {SEED_BASE}..)")
    parser.add_argument("--backend", choices=["cpu", "gpu"], default=DEFAULT_BACKEND,
                        help=f"SVD backend: cpu = numpy float64, gpu = CuPy float32 (default {DEFAULT_BACKEND})")
    parser.add_argument("--gpu", action="store_const", const="gpu", dest="backend", help="same as --backend gpu")
    parser.add_argument("--n-jobs", type=int, default=-1, help="workers for the profile likelihood (default -1 = all cores)")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "prob_grid_results_recomputed.csv")
    parser.add_argument("--reference", type=Path, default=ROOT / "results" / "prob_grid_results.csv",
                        help="paper's CSV to compare with (skipped if missing)")
    args = parser.parse_args()

    t0 = time.time()
    df = run_prob_grid_experiment(
        p_values=P_VALUES,
        k_values=K_VALUES,
        block_size=BLOCK_SIZE,
        runs=args.runs,
        seed_base=SEED_BASE,
        use_gpu=args.backend == "gpu",
        n_jobs=args.n_jobs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(df)} rows, backend={args.backend}, {time.time() - t0:.0f} s)")
    if args.reference.exists():
        compare_with_reference(df, args.reference)


if __name__ == "__main__":
    main()
