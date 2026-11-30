import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from nystrom_project.calibrated_cur import calibrated_cur, chernoff_multiplier
from nystrom_project.iterative_cur_validated import iterative_cur_validated


def test_scalar_calibration_preserves_exponent_and_relaxes_old_bound():
    for T in [1, 256, 512, 1024, 8192]:
        c = chernoff_multiplier(128, T, .05)
        q = c*c
        target = 2*np.log(T/.05)/128
        assert q-1-np.log(q) >= target - 2e-16
        assert_allclose(q-1-np.log(q), target, rtol=2e-13)
        old = np.sqrt(1-2*np.sqrt(np.log(T/.05)/128))
        assert old < c < 1
    # Chernoff calibration also exists outside the quadratic bound's domain.
    assert 0 < chernoff_multiplier(8, 512, .05) < 1


def test_unchanged_candidate_path_and_monitor_prefix():
    rng = np.random.default_rng(431)
    u = np.linalg.qr(rng.normal(size=(32, 32)))[0]
    v = np.linalg.qr(rng.normal(size=(40, 32)))[0]
    A = (u * np.exp(-np.linspace(0, 10, 32))) @ v.T
    # First force a common endpoint; all candidates/monitor values must agree.
    args = dict(block_size=3, seed=3, validation_seed=10003, monitor_rows=128)
    old = iterative_cur_validated(A, 1e-30, max_rank=12, **args)
    new = calibrated_cur(A, 1e-30, max_rank=12, **args)
    assert_array_equal(new.rows, old.rows)
    assert_array_equal(new.columns, old.columns)
    assert_allclose(new.monitor_history, old.monitor_history, rtol=0, atol=0)
    assert_allclose(new.U, old.U, rtol=0, atol=0)
    # Choose a tolerance that puts one recorded candidate between thresholds.
    index = 1
    midfactor = (old.threshold_factor + new.threshold_factor)/2
    tol = old.monitor_history[index]/midfactor
    old = iterative_cur_validated(A, tol, **args)
    new = calibrated_cur(A, tol, **args)
    assert new.test_count < old.test_count
    assert_array_equal(new.rows, old.rows[:new.rank])
    assert_array_equal(new.columns, old.columns[:new.rank])
    assert_allclose(new.monitor_history, old.monitor_history[:new.test_count], rtol=0, atol=0)
    assert new.status == 'independent_tolerance'
