"""Independent stopping variant of IterativeCUR; Section 3.3 of 2509.21963v2.

Selection follows the unchanged practical implementation. The finite-horizon
threshold uses independent monitor vectors and exact ||A||_F; no original
results or default stopping rule are modified. Dense C/R storage and full
QR core recomputation match the faithful implementation.
"""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy import linalg, sparse

from .iterative_cur import CURResult, CURStep, _dense, _lu_rows

MONITOR_STREAM_TAG = 622031


@dataclass
class ValidatedCURResult(CURResult):
    monitor_rows: int = 0
    monitor_error: float = float('inf')
    monitor_history: list[float] = field(default_factory=list)
    test_count: int = 0
    delta: float = 0.05
    horizon: int = 0
    threshold: float = 0.
    threshold_factor: float = 1.
    adjusted: bool = True
    validation_seed: int = 0
    cumulative_seconds: list[float] = field(default_factory=list)


def iterative_cur_validated(A, tolerance, block_size=50, *, seed=0, max_rank=None,
                            validation_seed=0, monitor_rows=128, delta=0.05,
                            adjusted=True):
    """Practical IterativeCUR with an independent cached Gaussian monitor.

    adjusted=True uses a finite-horizon union-bound threshold derived from
    paper Section 3.3, with T=min(A.shape) and per-test risk delta/T.
    adjusted=False uses the same independent monitor at the nominal tolerance;
    this ablation carries no risk certificate. Selection never uses H.
    Final exact Frobenius validation remains a separate operation.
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
    log_risk = np.log(T / delta)
    if adjusted and monitor_rows <= 4 * log_risk:
        raise ValueError('adjusted monitoring requires w > 4 log(T/delta)')
    xi = float(np.sqrt(1 - 2 * np.sqrt(log_risk / monitor_rows))) if adjusted else 1.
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

