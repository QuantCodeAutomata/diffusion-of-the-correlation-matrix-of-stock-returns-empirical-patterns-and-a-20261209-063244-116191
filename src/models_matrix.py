"""Stochastic-FCL, Wishart and mean-reverting Wright-Fisher models of the correlation-matrix diffusion
(paper Section 3, Appendix C, Appendix D.1, D.2)."""

import numpy as np
from scipy import stats
from scipy.signal import lfilter


def simulate_fcl_series(sigma: float, C0: np.ndarray, n_days: int, alpha: float, seed: int) -> np.ndarray:
    """Stochastic-FCL model (Eqs. 9 and 17): C_sim(t) = D^{1/2} C0 D^{1/2}, D = diag(exp(x_i(t))),
    x_i(t+1) = (1 - alpha) x_i(t) + sigma eps_i(t), x_i(0) ~ N(0, sigma^2 / (2 alpha)). Returns (n_days, K, K).

    The noise is fixed by ``seed`` and x is linear in sigma, so the series is a monotone function of sigma.
    """
    K = C0.shape[0]
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n_days, K))
    u0 = rng.standard_normal(K) / np.sqrt(2.0 * alpha)
    # u(t+1) = (1 - alpha) u(t) + eps(t): linear filter whose first input row carries the initial state u(0) = u0
    u = lfilter([1.0], [1.0, -(1.0 - alpha)], np.vstack([u0, eps[1:]]), axis=0)
    x = sigma * u
    half = np.exp(x / 2.0)
    return half[:, :, None] * C0[None] * half[:, None, :]


def simulate_wishart(sigma: float, omega0: np.ndarray, n_paths: int, n_lags: int, seed: int, L: int) -> np.ndarray:
    """Wishart model (Eq. 19): P(t, tau) = Omega_0^{1/2} (I + sigma^2 B^T(tau) B(tau)) / (1 + sigma^2 tau L) Omega_0^{1/2},
    B(tau) an L x K matrix of independent Brownian motions (one daily-increment path per t). Returns (n_paths, n_lags, K, K)."""
    K = len(omega0)
    rng = np.random.default_rng(seed)
    sq = np.sqrt(omega0)
    B = np.zeros((n_paths, L, K))
    P = np.empty((n_paths, n_lags, K, K))
    for d in range(n_lags):
        tau = d + 1
        B += rng.standard_normal((n_paths, L, K))
        W = (np.eye(K) + sigma ** 2 * np.swapaxes(B, 1, 2) @ B) / (1.0 + sigma ** 2 * tau * L)
        P[:, d] = sq[:, None] * W * sq[None, :]
    return P


def _psd_sqrt(A: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(A)
    return (V * np.sqrt(np.clip(w, 0.0, None))[..., None, :]) @ np.swapaxes(V, -1, -2)


def project_correlation(A: np.ndarray) -> np.ndarray:
    """Projection used after each Euler step: negative eigenvalues set to zero, then the diagonal brought back to 1."""
    w, V = np.linalg.eigh(A)
    A = (V * np.clip(w, 0.0, None)[..., None, :]) @ np.swapaxes(V, -1, -2)
    d = 1.0 / np.sqrt(np.clip(np.diagonal(A, axis1=-2, axis2=-1), 1e-12, None))
    return A * d[..., :, None] * d[..., None, :]


def wf_euler_step(A: np.ndarray, k: float, a: float, du: float, rng: np.random.Generator) -> np.ndarray:
    """One corrected-Euler step of the mean-reverting Wright-Fisher correlation diffusion (Eq. 20) with kappa = k I, c = I.

    dA = 2k (I - A) du + a sum_n [sqrt(A - A e_n A) dW e_n + e_n dW^T sqrt(A - A e_n A)]. The matrix square root is
    replaced by B_n = A^{1/2} (I - v_n v_n^T), v_n = A^{1/2} e_n (a projector since A_nn = 1), which has the same
    covariance B_n B_n^T = A - A e_n A, hence the same law of B_n w_n for Gaussian w_n; one eigendecomposition per
    step serves all n. The step is followed by the projection of ``project_correlation``.
    """
    n, K, _ = A.shape
    R = _psd_sqrt(A)
    W = rng.standard_normal((n, K, K)) * np.sqrt(du)
    c = np.sum(R * W, axis=1)  # c_n = v_n . w_n, columns of R are the v_n
    Z = R @ (W - R * c[:, None, :])  # column n is B_n w_n
    A_new = A + 2.0 * k * (np.eye(K) - A) * du + a * (Z + np.swapaxes(Z, 1, 2))
    return project_correlation(A_new)


def simulate_wright_fisher(u: float, omega0: np.ndarray, n_paths: int, n_lags: int, seed: int,
                           k: float, a: float, steps_per_day: int) -> np.ndarray:
    """Wright-Fisher model: A started at I, ``steps_per_day`` corrected-Euler steps per day each advancing the process
    time by u / steps_per_day, P(t, tau) = Omega_0^{1/2} A(t, tau) Omega_0^{1/2}. Returns (n_paths, n_lags, K, K)."""
    K = len(omega0)
    rng = np.random.default_rng(seed)
    sq = np.sqrt(omega0)
    A = np.broadcast_to(np.eye(K), (n_paths, K, K)).copy()
    P = np.empty((n_paths, n_lags, K, K))
    for d in range(n_lags):
        for _ in range(steps_per_day):
            A = wf_euler_step(A, k, a, u / steps_per_day, rng)
        P[:, d] = sq[:, None] * A * sq[None, :]
    return P


def wf_equilibrium_statistics(r: float, a: float, K: int, omega0: np.ndarray, n_paths: int, du: float,
                              burn_in: float, n_samples: int, sample_every: float, seed: int) -> dict:
    """Equilibrium statistics of the Wright-Fisher diffusion (Table 5) with k = r (K - 2) a^2 / 2.

    Returns the standard deviation of the off-diagonal correlations, the mean smallest and largest eigenvalue of
    S2 = A - I, the skewness of the pooled eigenvalues, their Kolmogorov-Smirnov distance to the semicircle law
    with the same variance, and |lambda|max of S0 = Omega_0^{1/2} (A - I) Omega_0^{1/2}.
    """
    k = r * (K - 2) * a ** 2 / 2.0
    rng = np.random.default_rng(seed)
    A = np.broadcast_to(np.eye(K), (n_paths, K, K)).copy()
    for _ in range(int(round(burn_in / du))):
        A = wf_euler_step(A, k, a, du, rng)
    sq = np.sqrt(omega0)
    eigs, lmax0, offdiag = [], [], []
    mask = ~np.eye(K, dtype=bool)
    for _ in range(n_samples):
        for _ in range(int(round(sample_every / du))):
            A = wf_euler_step(A, k, a, du, rng)
        S2 = A - np.eye(K)
        eigs.append(np.linalg.eigvalsh(S2))
        lmax0.append(np.max(np.abs(np.linalg.eigvalsh(sq[:, None] * S2 * sq[None, :])), axis=1))
        offdiag.append(A[:, mask].ravel())
    eig = np.concatenate(eigs)
    pooled = eig.ravel()
    ks = stats.kstest(pooled, stats.semicircular(loc=0.0, scale=2.0 * pooled.std()).cdf).statistic
    return {
        "r": r, "k": k, "corr_std": float(np.concatenate(offdiag).std()),
        "corr_std_theory": 1.0 / np.sqrt(r * (K - 2) + 1.0),
        "eig_min": float(eig.min(axis=1).mean()), "eig_max": float(eig.max(axis=1).mean()),
        "eig_min_pooled": float(eig.min()), "eig_max_pooled": float(eig.max()),
        "skewness": float(stats.skew(pooled)), "ks_semicircle": float(ks),
        "lmax_S0": float(np.concatenate(lmax0).mean()),
    }
