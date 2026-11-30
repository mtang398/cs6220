"""Inspect greedy support coverage of the published c-67 input.

This is a candidate-selection diagnostic, not a complete CUR constructor or
timing comparison. Covered vertices and CUR rows/columns are different counts.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy import sparse
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'literature/IterativeCUR_code/src/matrix_generation/sparse_matrices/c-67.mat'
OUT = ROOT / 'results/iterativecur/analysis/c67-support-coverage'
A = sparse.csr_matrix(loadmat(DATA, simplify_cells=True)['Problem']['A'])
norm_A = sparse.linalg.norm(A)
weights = A.copy()
weights.data = (weights.data / norm_A) ** 2
by_column = weights.tocsc()
row_energy = np.asarray(weights.sum(axis=1)).ravel()
column_energy = np.asarray(weights.sum(axis=0)).ravel()
rows = np.zeros(A.shape[0], dtype=bool)
columns = np.zeros(A.shape[1], dtype=bool)
selected, history = [], []

for count in range(1, 1501):
    i, j = int(np.argmax(row_energy)), int(np.argmax(column_energy))
    # Row first and smallest original index resolve exact ties deterministically.
    if row_energy[i] >= column_energy[j]:
        assert not rows[i]
        start, end = weights.indptr[i:i + 2]
        neighbors, values = weights.indices[start:end], weights.data[start:end]
        active = ~columns[neighbors]
        assert np.isclose(row_energy[i], values[active].sum(), rtol=1e-10, atol=1e-15)
        column_energy[neighbors[active]] -= values[active]
        row_energy[i] = -np.inf
        rows[i] = True
        selected.append(['row', i])
    else:
        assert not columns[j]
        start, end = by_column.indptr[j:j + 2]
        neighbors = by_column.indices[start:end]
        values = by_column.data[start:end]
        active = ~rows[neighbors]
        assert np.isclose(column_energy[j], values[active].sum(), rtol=1e-10, atol=1e-15)
        row_energy[neighbors[active]] -= values[active]
        column_energy[j] = -np.inf
        columns[j] = True
        selected.append(['column', j])
    if count % 250 == 0:
        remaining = A[~rows, :][:, ~columns]
        column_panel = A[rows, :][:, ~columns]
        row_panel = A[~rows, :][:, columns]
        history.append({
            'covered_vertices': count,
            'covered_rows': int(rows.sum()),
            'covered_columns': int(columns.sum()),
            'uncovered_relative_frobenius_norm': float(sparse.linalg.norm(remaining) / norm_A),
            'column_extraction_panel_shape': list(column_panel.shape),
            'column_extraction_panel_nnz': column_panel.nnz,
            'column_extraction_active_columns': int(np.count_nonzero(column_panel.getnnz(axis=0))),
            'row_extraction_panel_shape': list(row_panel.shape),
            'row_extraction_panel_nnz': row_panel.nnz,
            'row_extraction_active_rows': int(np.count_nonzero(row_panel.getnnz(axis=1))),
        })
        print(json.dumps(history[-1]), flush=True)

OUT.mkdir(parents=True, exist_ok=True)
result = {
    'purpose': 'Inspect proposed selection on unchanged paper input; not CUR output, construction timing, or a formal baseline.',
    'selection': 'Largest uncovered squared-entry energy among rows and columns; deterministic exact-tie rule.',
    'index_base': 0,
    'input_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
    'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'history': history,
    'selected_vertices': selected,
}
(OUT / 'coverage.json').write_text(json.dumps(result, indent=2) + '\n')
