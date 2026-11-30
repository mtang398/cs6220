"""Chernoff calibration of the independent CUR stopping monitor.

Derived implementation: copied selection/core/monitor loop from
iterative_cur_validated.py (SHA256
2d649d364b0cb1faadbb926d8c0b646bf3ec6ac06b07bf5f60f2e9955b26156a).
Only threshold calibration changes; see docs/iterativecur-theory.md.
This isolated module leaves frozen reproduction and baseline sources intact.
The bound concerns exact arithmetic, with a monitor-independent candidate path.
"""
from time import perf_counter

import numpy as np
from scipy import linalg, sparse

from .iterative_cur import CURStep, _dense, _lu_rows
from .iterative_cur_validated import ValidatedCURResult, MONITOR_STREAM_TAG


def chernoff_multiplier(monitor_rows, horizon, delta):
    """Return sqrt(q) with q-1-log(q) >= 2 log(T/delta)/w.

    Bisect t=-log(q), retaining the upper t endpoint (lower q endpoint).
    expm1 avoids cancellation near zero. The final multiplier is rounded
    toward zero. This is a floating-point calibration, not interval arithmetic.
    """
    if not isinstance(monitor_rows, (int, np.integer)) or monitor_rows < 1:
        raise ValueError('monitor_rows must be a positive integer')
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('horizon must be a positive integer')
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must lie strictly between zero and one')
    target = 2 * (np.log(horizon) - np.log(delta)) / monitor_rows
    lo, hi = 0., target + 1.
    for _ in range(100):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if np.expm1(-mid) + mid >= target:
            hi = mid
        else:
            lo = mid
    factor = float(np.nextafter(np.exp(-hi / 2), 0.))
    if factor == 0:
        raise ValueError('threshold underflows at this monitor width and risk')
    return factor


def calibrated_cur(A, tolerance, block_size=50, *, seed=0, max_rank=None,
                            validation_seed=0, monitor_rows=128, delta=0.05,
                            adjusted=True):
    """Same selected candidates and monitor as validated IterativeCUR.

    Only the threshold is recalibrated with the Chernoff exponent. The
    default 128 monitor rows, risk delta=.05, and horizon min(A.shape) match
    the existing conservative monitor. adjusted=False is not this candidate.
    """
    started = perf_counter()
    timings = dict(sketch_seconds=0., selection_seconds=0., core_seconds=0.,
                   residual_seconds=0., monitor_setup_seconds=0.,
                   monitor_update_seconds=0.)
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
    if not isinstance(monitor_rows, (int, np.integer)) or monitor_rows < 1:
        raise ValueError('monitor_rows must be a positive integer')
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must lie strictly between zero and one')
    T = min(m, n)
    if not adjusted:
        raise ValueError('calibrated_cur requires adjusted=True')
    xi = chernoff_multiplier(monitor_rows, T, delta)
    threshold = xi * tolerance
    monitor_history = []
    cumulative_seconds = []
    test_count = 0
    monitor_error = float('inf')
    c = (11 * block_size) // 10
    stage = perf_counter()
    G = np.random.default_rng(seed).standard_normal((c, m))
    GA = np.asarray(G @ A)
    norm_sketch = linalg.norm(GA, 'fro')
    timings['sketch_seconds'] = perf_counter() - stage
    stage = perf_counter()
    norm_A = linalg.norm(values)
    monitor_rng = np.random.default_rng(np.random.SeedSequence(
        [seed, validation_seed, MONITOR_STREAM_TAG]))
    H = monitor_rng.standard_normal((monitor_rows, m)) / np.sqrt(monitor_rows)
    HA = np.asarray(H @ A)
    timings['monitor_setup_seconds'] = perf_counter() - stage
    I = np.empty(0, dtype=int)
    J = np.empty(0, dtype=int)
    C, U, R = np.empty((m, 0)), np.empty((0, 0)), np.empty((0, n))
    history = []
    def finish(status, estimate):
        timings['total_seconds'] = perf_counter() - started
        return ValidatedCURResult(
            C=C, U=U, R=R, rows=I, columns=J, history=history,
            estimated_relative_error=estimate, status=status, sketch_rows=c,
            full_matrix_sketch_applications=2, timings=timings,
            monitor_rows=monitor_rows, monitor_error=monitor_error,
            monitor_history=monitor_history, test_count=test_count, delta=delta,
            horizon=T, threshold=threshold, threshold_factor=xi, adjusted=adjusted,
            validation_seed=validation_seed, cumulative_seconds=cumulative_seconds)

    if not np.any(values):
        timings['total_seconds'] = perf_counter() - started
        monitor_error = 0.
        return finish('zero_matrix', 0.)
    if norm_sketch == 0:
        timings['total_seconds'] = perf_counter() - started
        return finish('zero_sketch', float('inf'))
    residual_sketch = GA.copy()
    estimate = 1.
    status = 'rank_limit'
    while len(J) < limit:
        stage = perf_counter()
        count = min(block_size, limit - len(J))
        available_j = np.setdiff1d(np.arange(n), J, assume_unique=True)
        new_j = available_j[_lu_rows(residual_sketch[:, available_j].T, count)]
        timings['selection_seconds'] += perf_counter() - stage
        if len(new_j) == 0:
            status = 'numerical_breakdown'
            break
        # Algorithm 3.1 line 9: true residual restricted to the new columns.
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
        # Remark 4.3: a deficient residual may require a smaller final block.
        new_j = new_j[:len(new_i)]
        I, J = np.r_[I, new_i], np.r_[J, new_j]
        stage = perf_counter()
        C, R = _dense(A[:, J]), _dense(A[I, :])
        core = C[I, :]
        U, _, core_rank, _ = linalg.lstsq(
            core, np.eye(len(I)), cond=np.finfo(float).eps * len(I),
            lapack_driver='gelsy', check_finite=False)
        timings['core_seconds'] += perf_counter() - stage
        stage = perf_counter()
        # GC is available without any additional pass over A or multiplication G@C.
        residual_sketch = GA - (GA[:, J] @ U) @ R
        estimate = float(linalg.norm(residual_sketch, 'fro') / norm_sketch)
        timings['residual_seconds'] += perf_counter() - stage
        stage = perf_counter()
        monitor_residual = HA - (HA[:, J] @ U) @ R
        monitor_error = float(linalg.norm(monitor_residual, 'fro') / norm_A)
        test_count += 1
        monitor_history.append(monitor_error)
        timings['monitor_update_seconds'] += perf_counter() - stage
        history.append(CURStep(len(J), estimate, core_rank))
        cumulative_seconds.append(perf_counter() - started)
        if not np.isfinite(estimate) or not np.isfinite(monitor_error):
            status = 'numerical_breakdown'
            break
        if monitor_error <= threshold:
            status = 'independent_tolerance'
            break
    timings['total_seconds'] = perf_counter() - started
    return finish(status, estimate)

