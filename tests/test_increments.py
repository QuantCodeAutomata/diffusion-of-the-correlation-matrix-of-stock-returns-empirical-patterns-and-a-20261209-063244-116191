import numpy as np

from src.increments import corr_cov, eigh_desc, increments, lambda_max, n_eff, series_patterns


def test_s0_eigenvalues_are_those_of_difference(C0):
    rng = np.random.default_rng(1)
    A = rng.normal(size=(23, 23))
    C1 = C0 + 0.1 * (A @ A.T) / 23
    w0, O = eigh_desc(C0)
    w1, _ = eigh_desc(C1)
    S = increments(O.T @ C1 @ O, w0, w1)
    assert np.allclose(np.linalg.eigvalsh(S["S0"]), np.linalg.eigvalsh(C1 - C0))


def test_s1_s2_vanish_without_rotation_and_s2_properties(C0):
    w0, O = eigh_desc(C0)
    d = np.linspace(0.5, 1.5, 23)
    C1 = O @ np.diag(w0 * d) @ O.T  # eigenvalues change, eigenvectors fixed
    S = increments(O.T @ C1 @ O, w0, w0 * d)
    assert np.allclose(S["S1"], 0, atol=1e-9)
    assert np.allclose(S["S2"], 0, atol=1e-9)
    rng = np.random.default_rng(2)
    B = rng.normal(size=(23, 40))
    C2 = B @ B.T / 40
    w2, _ = eigh_desc(C2)
    S = increments(O.T @ C2 @ O, w0, w2)
    ev = np.linalg.eigvalsh(S["S2"])
    assert ev.min() >= -1 - 1e-9 and abs(ev.sum()) < 1e-8  # bounded below by -1, zero trace
    assert np.allclose(np.diag(S["S2"]), 0)


def test_corr_cov_unit_diagonal():
    M = np.array([[4.0, 1.0], [1.0, 9.0]])
    assert np.allclose(np.diag(corr_cov(M)), 1) and np.isclose(corr_cov(M)[0, 1], 1 / 6)


def test_n_eff_bounds():
    assert np.isclose(n_eff(np.array([[1.0, 0, 0, 0]])), 1.0)
    assert np.isclose(n_eff(np.ones((1, 5))), 5.0)
    assert np.isclose(lambda_max(np.array([[1.0, -3.0]])), 3.0)


def test_series_patterns_constant_series_is_zero(omega0):
    C = np.broadcast_to(np.diag(omega0), (80, 23, 23)).copy()
    pat = series_patterns(C, [1, 5], keep_lags=(5,))
    assert all(np.allclose(pat["lmax"][k], 0, atol=1e-9) for k in pat["lmax"])
    assert pat["samples"][("S0", 5)].shape == (75 * 23,)


def test_series_patterns_lmax_grows_with_lag(C0):
    from src.comparison import fcl_series_patterns

    pat = fcl_series_patterns(0.09, C0, seed=3, n_days=1500)
    for k in ("S0", "S1", "S2"):
        assert pat["lmax"][k][0] < pat["lmax"][k][9] < pat["lmax"][k][49]
