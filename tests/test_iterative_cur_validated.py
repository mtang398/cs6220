import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import linalg
from nystrom_project.iterative_cur import iterative_cur
from nystrom_project.iterative_cur_validated import iterative_cur_validated, MONITOR_STREAM_TAG


def test_same_selection_path_and_direct_independent_monitor():
    A = np.random.default_rng(31).normal(size=(25, 19))
    original = iterative_cur(A, 1e-30, 3, seed=4, max_rank=8)
    result = iterative_cur_validated(A, 1e-30, 3, seed=4, max_rank=8,
                                    validation_seed=9, monitor_rows=64)
    assert_array_equal(result.rows, original.rows)
    assert_array_equal(result.columns, original.columns)
    assert_allclose(result.U, original.U)
    H = np.random.default_rng(np.random.SeedSequence(
        [4, 9, MONITOR_STREAM_TAG])).standard_normal((64, 25)) / 8
    expected = linalg.norm(H @ (A - result.reconstruct())) / linalg.norm(A)
    assert_allclose(result.monitor_error, expected, rtol=1e-12)
    assert result.status == 'rank_limit'
    assert result.test_count == len(result.history) == 3
    assert result.horizon == 19
    assert result.full_matrix_sketch_applications == 2
    assert_allclose(result.threshold_factor, np.sqrt(1 - 2 * np.sqrt(np.log(19/.05)/64)))
    assert result.timings['monitor_setup_seconds'] > 0
    assert result.timings['monitor_update_seconds'] > 0


def test_monitor_stopping_and_unadjusted_ablation():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(20, 5)) @ rng.normal(size=(5, 17))
    for adjusted in (False, True):
        result = iterative_cur_validated(A, 1e-10, 3, seed=8, monitor_rows=64,
                                        adjusted=adjusted)
        assert result.status == 'independent_tolerance'
        assert result.monitor_error <= result.threshold
        assert result.rank == 5
        assert result.adjusted == adjusted
        if not adjusted:
            assert result.threshold == 1e-10
        assert linalg.norm(A - result.reconstruct()) / linalg.norm(A) < 1e-10


def test_invalid_monitor_width_rejected_before_sketching():
    with pytest.raises(ValueError, match='w > 4'):
        iterative_cur_validated(np.eye(20), 1e-4, monitor_rows=4)
