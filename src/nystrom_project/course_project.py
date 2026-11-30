"""Plain FP64 partial elimination and selected-column Nystrom PCG.

This module intentionally uses dense cached kernels and standard SciPy routines.
It has no mixed precision, custom kernels, adaptive updates or memory packing.
"""
from time import perf_counter
import hashlib
import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import LinearOperator, cg
from .preconditioners import LowRankPreconditioner


def gaussian(X, Y, bandwidth):
    K = cdist(X, Y, 'sqeuclidean')
    K /= bandwidth
    K /= bandwidth
    K *= -.5
    np.exp(K, out=K)
    return K


def select(K, rank, rule, seed):
    n = len(K)
    rank = min(int(rank), n-1)
    rng = np.random.default_rng(seed)
    if rule == 'uniform':
        return rng.permutation(n)[:rank]
    chosen = np.empty(rank, dtype=np.int64)
    used = np.zeros(n, dtype=bool)
    if rule == 'fps':
        similarity = np.zeros(n)
        j = int(rng.integers(n))
        for i in range(rank):
            chosen[i] = j
            used[j] = True
            np.maximum(similarity, K[:, j], out=similarity)
            similarity[used] = np.inf
            j = int(np.argmin(similarity))
        return chosen
    if rule != 'rpcholesky':
        raise ValueError(rule)
    diagonal = np.diag(K).copy()
    F = np.empty((n, rank))
    for i in range(rank):
        weights = np.maximum(diagonal, 0)
        weights[used] = 0
        mass = float(weights.sum())
        if mass <= 64*np.finfo(float).eps*n:
            return chosen[:i]
        j = int(rng.choice(n, p=weights/mass))
        column = K[:, j].copy()
        if i:
            column -= F[:, :i] @ F[j, :i]
        pivot = float(column[j])
        if pivot <= 0:
            raise np.linalg.LinAlgError('Nonpositive RPCholesky pivot')
        F[:, i] = column/np.sqrt(pivot)
        diagonal -= F[:, i]**2
        diagonal = np.maximum(diagonal, 0)
        used[j] = True
        diagonal[used] = 0
        chosen[i] = j
    return chosen


class SchurSystem:
    def __init__(self, K, lam, indices):
        self.n, self.lam = len(K), lam
        self.I = np.asarray(indices)
        mask = np.ones(self.n, dtype=bool)
        mask[self.I] = False
        self.J = np.flatnonzero(mask)
        C = np.array(K[np.ix_(self.I, self.I)], order='F')
        C.flat[::len(self.I)+1] += lam
        self.L = linalg.cholesky(C, lower=True, overwrite_a=True, check_finite=False)
        self.B = K[np.ix_(self.I, self.J)]
        self.D = K[np.ix_(self.J, self.J)]

    def core(self, v):
        return linalg.cho_solve((self.L, True), v, check_finite=False)

    def apply(self, v):
        return self.D@v+self.lam*v-self.B.T@self.core(self.B@v)

    def reduce(self, r):
        return r[self.J]-self.B.T@self.core(r[self.I])

    def lift(self, r, y):
        x = np.empty(self.n)
        x[self.J] = y
        x[self.I] = self.core(r[self.I]-self.B@y)
        return x

    @property
    def stored_bytes(self):
        return sum(a.nbytes for a in [self.I, self.J, self.L, self.B, self.D])


def solve_case(X, b, bandwidth, lam, method, *, rank=128, selector='fps',
               seed=0, rtol=1e-8, maxiter=2000):
    start = perf_counter()
    K = gaussian(X, X, bandwidth)
    kernel_seconds = perf_counter()-start
    normb = float(np.linalg.norm(b))
    n = len(b)
    full = lambda v: K@v+lam*v
    I = np.empty(0, dtype=np.int64)
    selection_seconds = 0.
    if method in ['schur', 'nystrom']:
        t = perf_counter()
        I = select(K, rank, selector, seed)
        if not len(I):
            raise np.linalg.LinAlgError('Selected space has zero numerical rank')
        selection_seconds = perf_counter()-t
    t = perf_counter()
    pre = None
    factor_rank = None
    if method == 'schur':
        system = SchurSystem(K, lam, I)
        action, reduce, lift = system.apply, system.reduce, system.lift
        size = len(system.J)
        stored = system.stored_bytes
    elif method == 'nystrom':
        factor = LowRankPreconditioner.from_sketch(K[:, I], K[np.ix_(I, I)], lam)
        pre = LinearOperator((n,n), matvec=factor.apply, dtype=np.float64)
        factor_rank = factor.rank
        action, reduce, lift = full, lambda r:r, lambda r,y:y
        size, stored = n, factor.storage_bytes+I.nbytes
    elif method == 'cg':
        action, reduce, lift = full, lambda r:r, lambda r,y:y
        size, stored = n, 0
    elif method == 'direct':
        C = np.array(K, order='F')
        C.flat[::n+1] += lam
        L = linalg.cholesky(C, lower=True, overwrite_a=True, check_finite=False)
        stored = L.nbytes
    else:
        raise ValueError(method)
    factor_seconds = perf_counter()-t
    setup_seconds = perf_counter()-start
    iterations, actions, verifications = 0, 0, 0
    history = []
    if method == 'direct':
        x = linalg.cho_solve((L,True), b, check_finite=False)
        residual = b-full(x)
        relative = float(np.linalg.norm(residual)/normb)
        verifications = 1
        cycle = 0
    else:
        def mv(v):
            nonlocal actions
            actions += 1
            return action(v)
        def callback(x):
            nonlocal iterations
            iterations += 1
        operator = LinearOperator((size,size), matvec=mv, dtype=np.float64)
        x, residual = np.zeros(n), b.copy()
        for cycle in range(4):
            rhs = reduce(residual)
            y, info = cg(operator, rhs, M=pre, atol=.5*rtol*normb,
                         rtol=0., maxiter=max(1,maxiter-iterations), callback=callback)
            x += lift(residual, y)
            residual = b-full(x)
            verifications += 1
            relative = float(np.linalg.norm(residual)/normb)
            history.append(dict(iterations=iterations,relative_residual=relative,cg_info=int(info)))
            if relative <= rtol or iterations >= maxiter:
                break
    total = perf_counter()-start
    return x, dict(status='converged' if relative<=rtol else 'not_converged',
        total_seconds=total, kernel_seconds=kernel_seconds,
        selection_seconds=selection_seconds, factor_seconds=factor_seconds,
        setup_seconds=setup_seconds, solve_seconds=total-setup_seconds,
        iterations=iterations, actions=actions, verifications=verifications,
        correction_cycles=cycle, true_relative_residual=relative,
        requested_rank=rank if method in ['schur','nystrom'] else 0,
        selected_count=len(I), effective_nystrom_rank=factor_rank,
        selected_indices_sha256=hashlib.sha256(I.tobytes()).hexdigest(),
        persistent_array_bytes=K.nbytes+stored, history=history)
