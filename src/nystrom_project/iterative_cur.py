"""Practical IterativeCUR, Pritchard et al., arXiv:2509.21963v2, Algorithm 3.1.

Uses LUPP for dependent index selection and a QR-based cross pseudoinverse.
The reused-sketch stopping estimate is not the independent, risk-controlled
variant of Section 3.3. Exact validation is a separate, untimed operation.
"""
from dataclasses import dataclass, field
from time import perf_counter
import warnings

import numpy as np
from scipy import linalg, sparse


@dataclass
class CURStep:
    rank: int
    estimated_relative_error: float
    core_rank: int


@dataclass
class CURResult:
    C: np.ndarray
    U: np.ndarray
    R: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    history: list[CURStep]
    estimated_relative_error: float
    status: str
    sketch_rows: int
    full_matrix_sketch_applications: int = 1
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def rank(self):
        """Number of selected rows/columns (not a numerical rank estimate)."""
        return len(self.columns)

    def reconstruct(self):
        return self.C @ (self.U @ self.R)


def _dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def _lu_rows(x, count):
    """First row pivots of LUPP; shrink a numerically deficient final block.

    A column selection applies this function to the transpose. LAPACK's piv
    contains sequential swaps, not the final row permutation. The cutoff is
    machine-epsilon * max(shape) * max(abs(x)), solely for numerical breakdown.
    """
    if count == 0 or not np.any(x):
        return np.empty(0, dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', linalg.LinAlgWarning)
        lu, swaps = linalg.lu_factor(x, check_finite=False)
    cutoff = np.finfo(float).eps * max(x.shape) * np.max(np.abs(x))
    order = np.arange(x.shape[0])
    accepted = 0
    for k in range(min(count, len(swaps))):
        if abs(lu[k, k]) <= cutoff:
            break
        j = swaps[k]
        order[k], order[j] = order[j], order[k]
        accepted += 1
    return order[:accepted]


def iterative_cur(A, tolerance, block_size=50, *, seed=0, max_rank=None):
    """Compute cross CUR with one Gaussian sketch, following Algorithm 3.1.

    Accepts real dense or scipy sparse matrices. Selected C/R factors are
    stored densely in this implementation, including for sparse input.
    max_rank is an optional explicit experimental rank budget; the default
    is min(A.shape). A shortened last block respects this budget/dimensions.
    Status 'estimated_tolerance' refers only to ||GA-GCUR||_F/||GA||_F.
    No full residual is formed here. Use relative_frobenius_error separately.
    QR complete orthogonal factorization (LAPACK GELSY) computes the cross
    pseudoinverse, with machine precision as its numerical rank cutoff.
    """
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
    c = (11 * block_size) // 10
    stage = perf_counter()
    G = np.random.default_rng(seed).standard_normal((c, m))
    GA = np.asarray(G @ A)
    norm_sketch = linalg.norm(GA, 'fro')
    timings['sketch_seconds'] = perf_counter() - stage
    I = np.empty(0, dtype=int)
    J = np.empty(0, dtype=int)
    C, U, R = np.empty((m, 0)), np.empty((0, 0)), np.empty((0, n))
    history = []
    if not np.any(values):
        timings['total_seconds'] = perf_counter() - started
        return CURResult(C, U, R, I, J, history, 0., 'zero_matrix', c, timings=timings)
    if norm_sketch == 0:
        timings['total_seconds'] = perf_counter() - started
        return CURResult(C, U, R, I, J, history, float('inf'), 'zero_sketch', c, timings=timings)
    residual_sketch = GA.copy()
    estimate = 1.
    status = 'rank_limit'
    while estimate > tolerance and len(J) < limit:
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
        history.append(CURStep(len(J), estimate, core_rank))
        if not np.isfinite(estimate):
            status = 'numerical_breakdown'
            break
    if estimate <= tolerance:
        status = 'estimated_tolerance'
    timings['total_seconds'] = perf_counter() - started
    return CURResult(C, U, R, I, J, history, estimate, status, c, timings=timings)


def relative_frobenius_error(A, result, *, block_rows=256):
    """Independent full-data error, evaluated in row blocks outside solve timing."""
    if block_rows < 1:
        raise ValueError('block_rows must be positive')
    A = A.tocsr() if sparse.issparse(A) else np.asarray(A)
    if A.shape != (result.C.shape[0], result.R.shape[1]):
        raise ValueError('matrix and factors have different shapes')
    UR = result.U @ result.R
    numerator = denominator = 0.
    for start in range(0, A.shape[0], block_rows):
        stop = min(start + block_rows, A.shape[0])
        block = _dense(A[start:stop, :])
        error = block - result.C[start:stop, :] @ UR
        numerator = np.hypot(numerator, linalg.norm(error, 'fro'))
        denominator = np.hypot(denominator, linalg.norm(block, 'fro'))
    return float(numerator / denominator) if denominator else float(numerator)
