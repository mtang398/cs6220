"""Static final-skeleton feasibility; not a block-adaptive CUR benchmark.

Run with OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 for bounded BLAS concurrency.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy import linalg, sparse
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/iterativecur/analysis/c67-support-coverage'
DATA = ROOT / 'literature/IterativeCUR_code/src/matrix_generation/sparse_matrices/c-67.mat'
coverage = json.loads((RUN / 'coverage.json').read_text())
A = sparse.csc_matrix(loadmat(DATA, simplify_cells=True)['Problem']['A'])
P = np.array([i for side, i in coverage['selected_vertices'] if side == 'row'])
Q = np.array([i for side, i in coverage['selected_vertices'] if side == 'column'])
other_rows, other_cols = np.ones(A.shape[0], bool), np.ones(A.shape[1], bool)
other_rows[P], other_cols[Q] = False, False
panel_c, panel_r = A[P, :][:, other_cols], A[other_rows, :][:, Q]
cols = np.flatnonzero(other_cols)[np.flatnonzero(panel_c.getnnz(axis=0))]
rows = np.flatnonzero(other_rows)[np.flatnonzero(panel_r.getnnz(axis=1))]
_, Tc, jc = linalg.qr(A[P, :][:, cols].toarray(), mode='economic', pivoting=True)
_, Tr, ir = linalg.qr(A[rows, :][:, Q].T.toarray(), mode='economic', pivoting=True)
for triangular in (Tc, Tr):
    assert abs(triangular.diagonal()).min() > (
        max(triangular.shape) * np.finfo(float).eps * abs(triangular[0, 0]))
coeff_c = linalg.solve_triangular(Tc[:, :len(P)], Tc[:, len(P):])
coeff_r = linalg.solve_triangular(Tr[:, :len(Q)], Tr[:, len(Q):])
coefficient_frobenius_c = float(np.linalg.norm(coeff_c))
coefficient_frobenius_r = float(np.linalg.norm(coeff_r))
delta = coverage['history'][-1]['uncovered_relative_frobenius_norm']
certificate = delta * np.sqrt(2 + coefficient_frobenius_c ** 2
                             + coefficient_frobenius_r ** 2)
I, J = np.r_[P, rows[ir[:len(Q)]]], np.r_[Q, cols[jc[:len(P)]]]
assert len(I) == len(J) == 1500
assert len(np.unique(I)) == len(np.unique(J)) == 1500
C, R = A[:, J], A[I, :]
column_norms = np.sqrt(np.asarray(C.power(2).sum(axis=0)).ravel())
row_norms = np.sqrt(np.asarray(R.power(2).sum(axis=1)).ravel())
Cn, Rn = C @ sparse.diags(1 / column_norms), sparse.diags(1 / row_norms) @ R
Gc, Gr = (Cn.T @ Cn).toarray(), (Rn @ Rn.T).toarray()
cross = (Cn.T @ A @ Rn.T).toarray()
Uc = linalg.cho_solve(linalg.cho_factor(Gc), cross)
U = linalg.cho_solve(linalg.cho_factor(Gr), Uc.T).T
normal_residual = np.linalg.norm(Gc @ U @ Gr - cross) / np.linalg.norm(cross)
active_rows = np.flatnonzero(C.getnnz(axis=1))
active_cols = np.flatnonzero(R.getnnz(axis=0))
# Form only the nonzero-support rectangle of CUR, never a full dense A.
approximation = np.asarray((Cn[active_rows, :] @ U) @ Rn[:, active_cols])
inside_residual = A[active_rows, :][:, active_cols].toarray() - approximation
row_mask, col_mask = np.zeros(A.shape[0], bool), np.zeros(A.shape[1], bool)
row_mask[active_rows], col_mask[active_cols] = True, True
entries = A.tocoo()
outside = ~(row_mask[entries.row] & col_mask[entries.col])
error = np.hypot(np.linalg.norm(inside_residual), np.linalg.norm(entries.data[outside]))
relative_error = float(error / sparse.linalg.norm(A))
np.savez(RUN / 'static-skeleton.npz', I=I, J=J, P=P, Q=Q)
result = {
    'purpose': 'Static final-skeleton feasibility, not full adaptive method or timing comparison.',
    'row_count': len(I), 'column_count': len(J),
    'column_panel_min_qr_pivot': float(abs(Tc.diagonal()).min()),
    'row_panel_min_qr_pivot': float(abs(Tr.diagonal()).min()),
    'column_id_off_identity_frobenius_norm': coefficient_frobenius_c,
    'row_id_off_identity_frobenius_norm': coefficient_frobenius_r,
    'projection_relative_error_bound': float(certificate),
    'relative_normal_equation_residual': float(normal_residual),
    'explicit_relative_frobenius_error': relative_error,
    'active_output_shape': list(approximation.shape),
    'column_nnz': C.nnz, 'row_nnz': R.nnz,
    'construction_seconds': None,
    'nested_block_selection_verified': False,
    'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (DATA, RUN / 'coverage.json', Path(__file__))},
}
(RUN / 'static-skeleton-audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
