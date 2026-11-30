"""Inspect saved CUR factors and input structure; does not run a benchmark."""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy import sparse
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/iterativecur/single-seed/c67-induced-matching-block250'
DATA = ROOT / 'literature/IterativeCUR_code/src/matrix_generation/sparse_matrices/c-67.mat'
CERT = RUN / 'raw/candidate-certificate.mat'
# Explicit matrix type preserves two-dimensional coordinates for scalar slices.
A = sparse.csc_matrix(loadmat(DATA, simplify_cells=True)['Problem']['A'])
info = loadmat(CERT, simplify_cells=True)['info']
I = np.asarray(info['selected_rows'], dtype=int) - 1
J = np.asarray(info['selected_columns'], dtype=int) - 1
nA = float(sparse.linalg.norm(A))
sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in (DATA, CERT)}


def save(name, values):
    values['source_sha256'] = sources
    (RUN / name).write_text(json.dumps(values, indent=2) + '\n')


def blocks(rows, cols):
    remaining_rows = np.ones(A.shape[0], dtype=bool)
    remaining_cols = np.ones(A.shape[1], dtype=bool)
    remaining_rows[rows] = False
    remaining_cols[cols] = False
    return (A[remaining_rows, :][:, cols], A[rows, :][:, remaining_cols],
            A[remaining_rows, :][:, remaining_cols])


def relative_norm(matrix):
    return float(sparse.linalg.norm(matrix)) / nA


d = np.asarray(A[I, J]).ravel()
B, F, H = blocks(I, J)
correction = B @ sparse.diags(1 / d) @ F
pivots = sparse.csc_matrix((d, (I, J)), shape=A.shape)
cur = A[:, J] @ sparse.diags(1 / d) @ A[I, :]
assert np.isclose(relative_norm(A - cur), relative_norm(H - correction))
save('mechanism-audit.json', {
    'purpose': 'Decompose saved factors; no new selection, timing or formal baseline.',
    'selected_count': len(I),
    'selected_entries_only_relative_error': relative_norm(A - pivots),
    'cur_relative_error': relative_norm(A - cur),
    'remaining_block_relative_norm': relative_norm(H),
    'cur_remaining_correction_relative_norm': relative_norm(correction),
    'remaining_residual_relative_norm': relative_norm(H - correction),
    'selected_rows_off_core_relative_norm': relative_norm(F),
    'selected_columns_off_core_relative_norm': relative_norm(B),
    'input_nnz': A.nnz, 'cur_explicit_nnz': cur.nnz,
})

diagonal = A.diagonal()
indices = np.argsort(-abs(diagonal), kind='stable')[:1500]
W = A[indices, :][:, indices]
B, F, H = blocks(indices, indices)
E = W - sparse.diags(diagonal[indices])
eta = float(np.max(np.asarray(abs(E).sum(axis=1)).ravel() / abs(diagonal[indices])))
p = np.sqrt(np.asarray(B.power(2).sum(axis=0)).ravel())
q = np.sqrt(np.asarray(F.power(2).sum(axis=1)).ravel()) / abs(diagonal[indices])
assert eta < 1
tail = float(np.sum(p) * eta / (1 - eta) * np.max(q) / nA)
save('core-structure-audit.json', {
    'purpose': 'Fixed top-1500 diagonal structure and bound; no constructor or timing comparison.',
    'count': len(indices), 'core_nnz': W.nnz, 'off_diagonal_nnz': E.nnz,
    'eta': eta, 'remaining_block_relative_norm': relative_norm(H),
    'diagonal_correction_bound_relative': float(p @ q / nA),
    'neumann_extra_bound_relative': tail,
    'total_error_bound_relative': float(relative_norm(H) + p @ q / nA + tail),
})

h, coupling = nA * nA, 0.0
deltas = []
for i, j in zip(I, J):
    pivot = float(A[i, j])
    column, row = A[:, j].tocoo(), A[i, :].tocoo()
    b = np.linalg.norm(column.data[column.row != i])
    f = np.linalg.norm(row.data[row.col != j])
    previous = np.sqrt(max(h, 0)) + coupling
    h -= pivot * pivot + b * b + f * f
    coupling += b * f / abs(pivot)
    deltas.append((np.sqrt(max(h, 0)) + coupling - previous) / nA)
final = float((np.sqrt(max(h, 0)) + coupling) / nA)
assert np.isclose(coupling, info['correction_bound'], rtol=1e-12)
assert np.isclose(final, info['relative_error_bound'], rtol=1e-6)
save('marginal-bound-audit.json', {
    'purpose': 'Marginal-bound identity on saved sequence; no new selection or timing.',
    'count': len(I), 'strict_bound_increases': int(np.sum(np.asarray(deltas) > 1e-12)),
    'max_increase_relative': float(max(deltas)),
    'max_decrease_relative': float(-min(deltas)),
    'final_accumulated_bound': final,
    'largest_increase_position_one_based': int(np.argmax(deltas) + 1),
    'correction_bound_matches_saved': True,
})
gram_stats = {}
for name, rows, cols in [('saved', I, J), ('top_diagonal', indices, indices)]:
    item, degrees = {}, []
    for label, factor in [('columns', A[:, cols]),
                          ('transposed_rows', A[rows, :].T)]:
        factor = factor.tocsr()
        degree = np.diff(factor.indptr)
        degrees.append(degree.astype(np.int64))
        private = factor[degree == 1, :]
        energy = np.asarray(private.power(2).sum(axis=0)).ravel()
        shared = factor[degree > 1, :]
        item[label] = {
            'shared_rows': int(np.sum(degree > 1)),
            'shared_nnz': shared.nnz,
            'zero_private_energy_columns': int(np.sum(energy == 0)),
            'min_private_energy': float(np.min(energy)),
            'max_private_energy': float(np.max(energy)),
        }
    entries = A.tocoo()
    item['naive_cross_product_scalar_terms'] = int(np.dot(
        degrees[0][entries.row], degrees[1][entries.col]))
    gram_stats[name] = item
gram_stats['purpose'] = (
    'Structural inspection only, not timing or formal baseline. '
    'Zero private energy prevents this diagonal Woodbury split.')
save('gram-structure-audit.json', gram_stats)
diagonal_magnitudes = np.sort(abs(A.diagonal()))[::-1]
save('coverage-lower-bound-audit.json', {
    'purpose': ('Lower bound on uncovered energy for any row/column vertex cover '
                'of the stated total size; not a general rank approximation bound.'),
    'lower_bounds': {
        str(k): float(np.linalg.norm(diagonal_magnitudes[k:]) / nA)
        for k in (1250, 1500)
    },
    'reason': ('Diagonal positions are disjoint bipartite edges; each selected '
               'row or column can cover at most one such position.'),
})
print('Reproduced five mechanism audits from the input matrix and saved indices.')
