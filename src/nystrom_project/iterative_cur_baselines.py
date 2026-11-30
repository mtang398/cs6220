"""Controls for IterativeCUR, specified in docs/iterativecur-experiment-plan.md.

The doubling method is our rank-adaptive sketched-LUPP control. The fresh
method changes only sketch recycling. Neither implements a new stopping
certificate: exact residual auditing remains separate from construction.
"""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy import linalg, sparse

from .iterative_cur import CURResult, CURStep, _dense, _lu_rows


@dataclass
class CURControlResult(CURResult):
    sketch_widths: list[int] = field(default_factory=list)
    requested_ranks: list[int] = field(default_factory=list)
    cumulative_seconds: list[float] = field(default_factory=list)


def sketched_lu_cur_doubling(A, tolerance, block_size=50, *, seed=0, max_rank=None):
    """Rebuild coupled sketched-LUPP CUR at b, 2b, 4b, ... until stopping.

    Every trial uses a fresh Gaussian sketch of width floor(1.1 * trial_rank).
    All trial costs are charged. Final factors are the final trial, not a
    union of earlier selections. A numerical final-block shrink follows the
    same LUPP/core conventions as the practical IterativeCUR implementation.
    """
    return _run(A, tolerance, block_size, seed, max_rank, doubling=True)


def iterative_cur_fresh(A, tolerance, block_size=50, *, seed=0, max_rank=None):
    """IterativeCUR with a fresh Gaussian sketch for each selection block.

    The first sketch matches iterative_cur for the same seed and block size.
    Each current sketch drives selection and the post-update stopping test;
    it is replaced only if another block is needed. Factors grow cumulatively.
    """
    return _run(A, tolerance, block_size, seed, max_rank, doubling=False)


def _run(A, tolerance, block_size, seed, max_rank, *, doubling):
    started = perf_counter()
    timings = dict(sketch_seconds=0., selection_seconds=0., core_seconds=0.,
                   residual_seconds=0.)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be positive and finite')
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    if sparse.issparse(A):
        if np.iscomplexobj(A.data):
            raise ValueError('only real matrices are supported')
        A = A.astype(float).tocsr()
        values = A.data
    else:
        if np.iscomplexobj(A):
            raise ValueError('only real matrices are supported')
        A = np.asarray(A, dtype=float)
        values = A
    if A.ndim != 2 or min(A.shape) == 0 or not np.all(np.isfinite(values)):
        raise ValueError('A must be a nonempty finite matrix')
    m, n = A.shape
    limit = min(m, n) if max_rank is None else max_rank
    if not isinstance(limit, (int, np.integer)) or not 0 <= limit <= min(m, n):
        raise ValueError('max_rank must be between zero and min(A.shape)')
    rng = np.random.default_rng(seed)
    I, J = np.empty(0, dtype=int), np.empty(0, dtype=int)
    C, U, R = np.empty((m, 0)), np.empty((0, 0)), np.empty((0, n))
    history, widths, requests, elapsed = [], [], [], []
    estimate, status = 1., 'rank_limit'
    trial_rank = min(block_size, limit)
    zero = not np.any(values)
    # Include one initial sketch even for zero/budget-zero input, as in the
    # faithful implementation; no extra full-matrix residual is evaluated.
    while True:
        width = max(1, 11 * (trial_rank if doubling and trial_rank else block_size) // 10)
        stage = perf_counter()
        G = rng.standard_normal((width, m))
        GA = np.asarray(G @ A)
        norm_sketch = linalg.norm(GA, 'fro')
        timings['sketch_seconds'] += perf_counter() - stage
        widths.append(width)
        if zero:
            estimate, status = 0., 'zero_matrix'
            break
        if norm_sketch == 0:
            estimate, status = float('inf'), 'zero_sketch'
            break
        if limit == 0 or tolerance >= 1:
            break
        if doubling:
            I, J = np.empty(0, dtype=int), np.empty(0, dtype=int)
            C, U, R = np.empty((m, 0)), np.empty((0, 0)), np.empty((0, n))
            count = trial_rank
        else:
            count = min(block_size, limit - len(J))
        requests.append(trial_rank if doubling else len(J) + count)
        stage = perf_counter()
        residual_sketch = GA - (GA[:, J] @ U) @ R
        timings['residual_seconds'] += perf_counter() - stage
        stage = perf_counter()
        available_j = np.setdiff1d(np.arange(n), J, assume_unique=True)
        new_j = available_j[_lu_rows(residual_sketch[:, available_j].T, count)]
        timings['selection_seconds'] += perf_counter() - stage
        if len(new_j) == 0:
            status = 'numerical_breakdown'
            break
        stage = perf_counter()
        row_residual = _dense(A[:, new_j]) - C @ (U @ R[:, new_j])
        timings['residual_seconds'] += perf_counter() - stage
        stage = perf_counter()
        available_i = np.setdiff1d(np.arange(m), I, assume_unique=True)
        new_i = available_i[_lu_rows(row_residual[available_i, :], len(new_j))]
        timings['selection_seconds'] += perf_counter() - stage
        if len(new_i) == 0:
            status = 'numerical_breakdown'
            break
        new_j = new_j[:len(new_i)]
        I, J = np.r_[I, new_i], np.r_[J, new_j]
        stage = perf_counter()
        C, R = _dense(A[:, J]), _dense(A[I, :])
        U, _, core_rank, _ = linalg.lstsq(
            C[I, :], np.eye(len(I)), cond=np.finfo(float).eps * len(I),
            lapack_driver='gelsy', check_finite=False)
        timings['core_seconds'] += perf_counter() - stage
        stage = perf_counter()
        residual_sketch = GA - (GA[:, J] @ U) @ R
        estimate = float(linalg.norm(residual_sketch, 'fro') / norm_sketch)
        timings['residual_seconds'] += perf_counter() - stage
        history.append(CURStep(len(J), estimate, core_rank))
        elapsed.append(perf_counter() - started)
        if not np.isfinite(estimate):
            status = 'numerical_breakdown'
            break
        if estimate <= tolerance:
            break
        if (doubling and trial_rank == limit) or (not doubling and len(J) == limit):
            break
        if doubling:
            trial_rank = min(2 * trial_rank, limit)
    if estimate <= tolerance and status != 'zero_matrix':
        status = 'estimated_tolerance'
    timings['total_seconds'] = perf_counter() - started
    return CURControlResult(C, U, R, I, J, history, estimate, status, widths[-1],
                            len(widths), timings, widths, requests, elapsed)
