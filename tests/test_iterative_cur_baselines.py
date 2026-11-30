import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import linalg, sparse
from nystrom_project.iterative_cur import iterative_cur, relative_frobenius_error
from nystrom_project.iterative_cur_baselines import (
    iterative_cur_fresh, sketched_lu_cur_doubling)


def select_rows(A, count):
    p, _, _ = linalg.lu(A, p_indices=True)
    return np.argsort(p)[:count]


@pytest.mark.parametrize('doubling', [False, True])
def test_matches_independent_full_residual_and_counts(doubling):
    A = np.random.default_rng(90).normal(size=(21, 15))
    method = sketched_lu_cur_doubling if doubling else iterative_cur_fresh
    result = method(A, 1e-15, 3, seed=19, max_rank=8)
    rng = np.random.default_rng(19)
    I, J = [], []
    approx = np.zeros_like(A)
    ranks = [3, 6, 8]
    estimates = []
    for target in ranks:
        if doubling:
            I, J, approx = [], [], np.zeros_like(A)
        count = target - len(J)
        width = 11 * target // 10 if doubling else 3
        G = rng.standard_normal((width, 21))
        residual = A - approx
        available_j = np.array([j for j in range(15) if j not in J])
        new_j = available_j[select_rows((G @ residual[:, available_j]).T, count)]
        available_i = np.array([i for i in range(21) if i not in I])
        new_i = available_i[select_rows(residual[np.ix_(available_i, new_j)], count)]
        I.extend(new_i); J.extend(new_j)
        approx = A[:, J] @ linalg.solve(A[np.ix_(I, J)], A[I, :])
        estimates.append(linalg.norm(G @ (A - approx)) / linalg.norm(G @ A))
    assert_array_equal(result.rows, I)
    assert_array_equal(result.columns, J)
    assert_allclose(result.reconstruct(), approx, atol=1e-11, rtol=1e-11)
    assert_allclose([x.estimated_relative_error for x in result.history], estimates,
                    atol=1e-12, rtol=1e-11)
    assert result.full_matrix_sketch_applications == 3
    assert result.sketch_widths == ([3, 6, 8] if doubling else [3, 3, 3])
    assert result.requested_ranks == ranks
    assert result.status == 'rank_limit'
    assert np.all(np.diff(result.cumulative_seconds) > 0)
    assert result.timings['total_seconds'] >= result.cumulative_seconds[-1]
    assert_allclose(relative_frobenius_error(A, result),
                    linalg.norm(A - approx) / linalg.norm(A), rtol=1e-11)


def test_fresh_first_block_matches_faithful_and_final_block_shrinks():
    rng = np.random.default_rng(91)
    A = rng.normal(size=(30, 7)) @ rng.normal(size=(7, 22))
    old = iterative_cur(A, 1e-12, 5, seed=7, max_rank=5)
    fresh = iterative_cur_fresh(A, 1e-12, 5, seed=7, max_rank=5)
    assert_array_equal(old.rows, fresh.rows)
    assert_array_equal(old.columns, fresh.columns)
    assert_allclose(old.U, fresh.U)
    for method in (iterative_cur_fresh, sketched_lu_cur_doubling):
        result = method(sparse.csr_matrix(A), 1e-10, 5, seed=7)
        assert result.status == 'estimated_tolerance'
        assert result.rank == 7
        assert relative_frobenius_error(A, result) < 1e-10
        assert len(set(result.rows)) == len(set(result.columns)) == 7
