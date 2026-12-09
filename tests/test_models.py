import numpy as np

from src import config as cfg
from src.estimation import estimate_h_gamma, intraday_ema_update, reduced_correlation
from src.models_matrix import project_correlation, simulate_fcl_series, simulate_wishart, simulate_wright_fisher, wf_equilibrium_statistics
from src.models_rotation import _rotate_rows, gram_schmidt_rows, kac_reversion_angle, simulate_gram_schmidt, simulate_kac, simulate_sde_rotations


def test_intraday_ema_matches_sequential_recursion():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(72, 4))
    E0 = np.eye(4)
    E = E0.copy()
    for b in range(72):
        E = (1 - 0.2 / 72) * E + 0.2 * np.outer(r[b], r[b])
    assert np.allclose(intraday_ema_update(E0, r, 0.2, 72), E)


def test_gamma_unit_diagonal_and_cp_symmetric_psd():
    rng = np.random.default_rng(1)
    ret = rng.normal(scale=0.001, size=(60, 10, 30))
    W = rng.normal(size=(60, 5, 30))
    h, g = estimate_h_gamma(ret, W)
    assert np.allclose(np.diagonal(g, axis1=1, axis2=2), 1)
    C = reduced_correlation(h[20:], g[20:])
    assert np.allclose(C, np.swapaxes(C, 1, 2)) and np.linalg.eigvalsh(C).min() > -1e-9


def test_fcl_series_mean_and_stationary_variance(C0):
    C = simulate_fcl_series(0.0877, C0, 4000, 1 / 60, seed=1)
    assert C.shape == (4000, 23, 23)
    d = np.sqrt(np.diagonal(C, axis1=1, axis2=2) / np.diag(C0))  # = exp(x/2)
    x = 2 * np.log(d)
    assert abs(x.var() - 0.0877 ** 2 / (2 / 60)) < 0.15 * 0.0877 ** 2 * 30


def test_wishart_shape_and_psd(omega0):
    P = simulate_wishart(0.0656, omega0, 20, 5, 1, 30)
    assert P.shape == (20, 5, 23, 23) and np.linalg.eigvalsh(P).min() > 0


def test_projection_gives_correlation_matrix():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 6, 6))
    A = (A + np.swapaxes(A, 1, 2)) / 2
    P = project_correlation(A)
    assert np.allclose(np.diagonal(P, axis1=1, axis2=2), 1) and np.linalg.eigvalsh(P).min() > -1e-9


def test_wright_fisher_equilibrium_std_matches_theory(omega0):
    s = wf_equilibrium_statistics(1.0, 0.9, 23, omega0, 40, 0.005, 1.0, 20, 0.05, 1)
    assert abs(s["corr_std"] - s["corr_std_theory"]) < 0.04
    assert simulate_wright_fisher(1e-3, omega0, 5, 3, 0, cfg.WF_K, cfg.WF_A, 4).shape == (5, 3, 23, 23)


def test_gram_schmidt_rows_orthonormal_and_identity_fixed():
    rng = np.random.default_rng(0)
    V = np.eye(8) + 0.2 * rng.normal(size=(4, 8, 8))
    O = gram_schmidt_rows(V)
    assert np.allclose(O @ np.swapaxes(O, 1, 2), np.eye(8), atol=1e-10)
    assert np.allclose(gram_schmidt_rows(np.eye(8)), np.eye(8))
    assert (np.einsum("pii->pi", O) > 0).all()  # no sign flips or permutations


def test_rotation_walks_preserve_spectrum(omega0):
    for P in (simulate_gram_schmidt(0.02, omega0, 10, 5, 1, 0.01),
              simulate_kac(0.1, omega0, 10, 5, 1, 15, 10, 0.2),
              simulate_sde_rotations(0.025, omega0, 10, 5, 1, 0.02, 5)):
        assert P.shape == (10, 5, 23, 23)
        assert np.allclose(np.linalg.eigvalsh(P)[..., ::-1], omega0, atol=1e-8)


def test_kac_reversion_angle_aligns_towards_identity():
    th = 0.3
    O = np.eye(4)
    O[[0, 1], [0, 1]] = np.cos(th)
    O[0, 1], O[1, 0] = -np.sin(th), np.sin(th)
    i, j, phi = kac_reversion_angle(O[None])
    assert {int(i[0]), int(j[0])} == {0, 1}
    rotated = O[None].copy()
    _rotate_rows(rotated, i, j, phi)
    assert np.isclose(np.trace(rotated[0]), 4.0)  # the full reversion angle restores the identity
