import numpy as np
import pandas as pd
import pytest

from src.evaluation import calibrate, ks_distance, lmax_error, mean_ranks


def test_calibrate_recovers_root():
    assert np.isclose(calibrate(lambda x: x ** 2, 4.0, (0.0, 10.0)), 2.0, atol=1e-4)


def test_calibrate_rejects_bad_bracket():
    with pytest.raises(Exception):
        calibrate(lambda x: x, 100.0, (0.0, 1.0))


def test_lmax_error_definition():
    m = np.array([1.0, 2.0, 3.0])
    assert lmax_error(m, m) == 0
    assert np.isclose(lmax_error(m + 1, m), 1 / 2)


def test_ks_rescale_removes_scale():
    x = np.random.default_rng(0).normal(size=5000)
    assert ks_distance(3 * x, x) > 0.2
    assert ks_distance(3 * x, x, rescale=True) < 1e-3


def test_mean_ranks_ties_share_average():
    t = pd.DataFrame({"a": [1.0, 1.0, 3.0], "b": [3.0, 2.0, 1.0]}, index=["m1", "m2", "m3"])
    r = mean_ranks(t)
    assert np.isclose(r["m1"], (1.5 + 3) / 2) and np.isclose(r["m3"], (3 + 1) / 2)
