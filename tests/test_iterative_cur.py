import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import linalg, sparse
from nystrom_project.iterative_cur import iterative_cur, relative_frobenius_error


def test_multiblock_matches_explicit_residual_reference():
    """Independent full residual implementation catches sketch/pivot orientation."""
    rng = np.random.default_rng(82)
    A = rng.normal(size=(19, 13))
    result = iterative_cur(A, 1e-15, 3, seed=17, max_rank=8)
    G = np.random.default_rng(17).standard_normal((3, 19))
    I, J = [], []
    approx = np.zeros_like(A)
    for count in (3, 3, 2):
        residual = A - approx
        js = np.array([j for j in range(13) if j not in J])
        # scipy lu returns A = P L U; argsort(p_indices) recovers pivot row order.
        p, _, _ = linalg.lu((G @ residual[:, js]).T, p_indices=True)
        jj = js[np.argsort(p)[:count]]
        ii_candidates = np.array([i for i in range(19) if i not in I])
        p, _, _ = linalg.lu(residual[np.ix_(ii_candidates, jj)], p_indices=True)
        ii = ii_candidates[np.argsort(p)[:count]]
        I.extend(ii); J.extend(jj)
        approx = A[:, J] @ linalg.solve(A[np.ix_(I, J)], A[I, :])
    assert_array_equal(result.rows, I)
    assert_array_equal(result.columns, J)
    assert result.status == 'rank_limit'
    assert [x.rank for x in result.history] == [3, 6, 8]
    assert_allclose(result.reconstruct(), approx, rtol=2e-12, atol=2e-12)
    assert_allclose(result.estimated_relative_error,
                    linalg.norm(G @ (A - approx)) / linalg.norm(G @ A), rtol=2e-12)
    assert_allclose(relative_frobenius_error(A, result, block_rows=4),
                    linalg.norm(A - approx) / linalg.norm(A), rtol=2e-12)


def test_exact_low_rank_shrinks_final_block_and_preserves_cross():
    rng = np.random.default_rng(31)
    A = rng.normal(size=(32, 7)) @ rng.normal(size=(7, 25))
    result = iterative_cur(A, 1e-11, 5, seed=8)
    assert result.status == 'estimated_tolerance'
    assert result.rank == 7
    assert [x.rank for x in result.history] == [5, 7]
    assert relative_frobenius_error(A, result) < 1e-11
    assert_allclose(result.C, A[:, result.columns])
    assert_allclose(result.R, A[result.rows, :])
    assert_allclose(result.reconstruct()[result.rows, :], result.R, atol=2e-12)


def test_rectangular_sparse_full_rank_and_zero():
    A = sparse.diags([1., 2., 3., 4., 5.], shape=(5, 9), format='csr')
    result = iterative_cur(A, 1e-12, 3, seed=2)
    assert result.rank == 5
    assert relative_frobenius_error(A, result, block_rows=2) < 1e-12
    zero = iterative_cur(np.zeros((4, 6)), 1e-12, 3)
    assert zero.rank == 0 and zero.status == 'zero_matrix'
    assert relative_frobenius_error(np.zeros((4, 6)), zero) == 0
