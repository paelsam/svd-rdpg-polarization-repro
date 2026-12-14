"""Embedding dimension of a graph from the singular values of its adjacency matrix.

The functions are taken verbatim from the notebooks used for the article
(``ProbGridHeatmap.ipynb``, cell 3, and ``TwitterGraphs.ipynb``, cell 2). The
only changes are docstrings, type hints and the explicit ``use_gpu`` argument of
:func:`truncated_svd` (the notebook used the GPU whenever CuPy was importable).

``embedding_dimension`` implements the profile-likelihood rule of Zhu and Ghodsi
(2006): for each candidate ``q`` the singular values are split into the first
``q`` and the remaining ``p - q``; both groups are modelled as normal with their
own mean and a pooled variance ``((q - 1) s1 + (p - q - 1) s2) / (p - 2)``; the
estimate is the ``q`` with the largest log-likelihood.
"""

from __future__ import annotations

import concurrent.futures as cf
from functools import partial

import numpy as np
from numpy.linalg import svd
from scipy.stats import norm

try:
    from joblib import Parallel, delayed

    _HAVE_JOBLIB = True
except Exception:
    _HAVE_JOBLIB = False


try:
    import cupy as cp

    _HAVE_CUPY = True
except Exception:
    cp = None
    _HAVE_CUPY = False

#: Largest matrix size sent to the GPU; bigger matrices use the CPU path.
GPU_SVD_MAX_N = 10000


def _free_gpu_memory() -> None:
    if _HAVE_CUPY:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()


def _truncated_svd_cpu(A, k=None, include_u_v=False):
    S = svd(A, compute_uv=False, full_matrices=False)
    if k is None:
        k = len(S)
    S_k = S[:k]
    if include_u_v:
        U, _, Vh = svd(A, full_matrices=False)
        return S_k, U[:, :k], Vh[:k, :]
    return S_k


def _truncated_svd_gpu(A, k=None, include_u_v=False):
    A_gpu = cp.asarray(A, dtype=cp.float32)
    try:
        if include_u_v:
            U, S, Vh = cp.linalg.svd(A_gpu, full_matrices=False)
            if k is None:
                k = int(S.shape[0])
            return (
                cp.asnumpy(S[:k]),
                cp.asnumpy(U[:, :k]),
                cp.asnumpy(Vh[:k, :]),
            )
        S = cp.linalg.svd(A_gpu, compute_uv=False)
        if k is None:
            k = int(S.shape[0])
        return cp.asnumpy(S[:k])
    finally:
        _free_gpu_memory()


def truncated_svd(A: np.ndarray, k: int | None = None, include_u_v: bool = False, use_gpu: bool = False):
    """Compute the SVD of ``A`` and return its top ``k`` singular values.

    With ``use_gpu=False`` the SVD is ``numpy.linalg.svd`` in float64. With
    ``use_gpu=True`` it is ``cupy.linalg.svd`` in float32 (as in the notebook)
    for matrices with at most ``GPU_SVD_MAX_N`` rows; larger matrices and GPU
    out-of-memory errors fall back to the CPU path. ``include_u_v=True`` also
    returns the truncated ``U`` and ``Vh``.
    """
    n = A.shape[0]
    if use_gpu:
        if not _HAVE_CUPY:
            raise RuntimeError("use_gpu=True but CuPy is not installed (install the 'gpu' extra)")
        if n <= GPU_SVD_MAX_N:
            try:
                return _truncated_svd_gpu(A, k, include_u_v)
            except cp.cuda.memory.OutOfMemoryError:
                _free_gpu_memory()
    return _truncated_svd_cpu(A, k, include_u_v)


def compute_ll_for_q(sv: np.ndarray, p: int, q: int) -> tuple[int, float]:
    """Return ``(q, log-likelihood)`` of the split of ``sv`` after the first ``q`` values."""
    q = int(q)
    S1 = sv[:q]
    S2 = sv[q:]

    if len(S2) == 0 or p <= 2:
        return (q, float(-np.inf))

    mu1 = np.mean(S1) if len(S1) else 0.0
    mu2 = np.mean(S2) if len(S2) else 0.0

    if len(S1) > 1:
        s1_squared = np.var(S1, ddof=1)
    else:
        s1_squared = 0.0

    if len(S2) > 1:
        s2_squared = np.var(S2, ddof=1)
    else:
        s2_squared = 0.0

    sigma2 = ((q - 1) * s1_squared + (p - q - 1) * s2_squared) / (p - 2)
    if not np.isfinite(sigma2) or sigma2 <= 0:
        return (q, float(-np.inf))

    sigma = np.sqrt(sigma2)

    ll = 0.0
    if len(S1):
        ll += float(np.sum(norm.logpdf(S1, mu1, sigma)))
    if len(S2):
        ll += float(np.sum(norm.logpdf(S2, mu2, sigma)))

    return (q, ll)


def embedding_dimension(singular_values, k: int | None = None, n_jobs: int = -1) -> int:
    """Estimate the embedding dimension with the profile-likelihood rule.

    ``singular_values`` must be in decreasing order; only the first ``k`` are
    used (all by default). The candidates ``q = 1 .. p-1`` are evaluated with
    :func:`compute_ll_for_q`, serially if ``n_jobs == 1`` and otherwise in
    parallel (joblib/loky, or a process pool when joblib is missing). The
    result does not depend on ``n_jobs``.
    """
    if k is None:
        k = len(singular_values)

    sv = np.array(singular_values[:k], dtype=float)
    p = len(sv)

    if p <= 2:
        return 1

    qs = list(range(1, p))

    if n_jobs == 1:
        best_ll = float(-np.inf)
        d_hat = 1
        for q in qs:
            _, ll = compute_ll_for_q(sv, p, q)
            if ll > best_ll:
                best_ll = ll
                d_hat = q
        return d_hat

    if _HAVE_JOBLIB:
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(compute_ll_for_q)(sv, p, q) for q in qs
        )
    else:
        max_workers = None if n_jobs in (None, -1) else int(n_jobs)
        func = partial(compute_ll_for_q, sv, p)
        with cf.ProcessPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(func, qs))

    if not results:
        return 1

    best_q, _best_ll = max(results, key=lambda t: t[1])  # type: ignore
    return int(best_q)
