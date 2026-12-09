"""Daily conditional matrices h(t), gamma(t) and the reduced correlation matrix C_p(t) (paper Section 2, Appendix B).

Three exponential moving averages of period 1/alpha_C = 5 days filter the products of five-minute returns
(Eqs. 12-13), the factor projection (Eq. 14) is filtered once more (Eq. 15) and normalised (Eq. 16).
"""

import numpy as np

from src import config as cfg


def intraday_ema_update(E: np.ndarray, r: np.ndarray, alpha: float, bars_per_day: int) -> np.ndarray:
    """One trading day of the five-minute EMA of Eq. 12, E <- (1 - alpha/B) E + alpha r r^T, for all bars at once.

    r has shape (n_bars, N); the n_bars sequential updates collapse to
    E_end = d^n E + (alpha) sum_b d^(n-1-b) r_b r_b^T with d = 1 - alpha/B, a single matrix product.
    """
    n = r.shape[0]
    d = 1.0 - alpha / bars_per_day
    w = alpha * d ** np.arange(n - 1, -1, -1)
    return d ** n * E + (r * w[:, None]).T @ r


def estimate_h_gamma(returns: np.ndarray, weights: np.ndarray, alpha: float = cfg.ALPHA_C,
                     bars_per_day: int = cfg.BARS_PER_DAY_PAPER) -> tuple[np.ndarray, np.ndarray]:
    """Normalised h(t) and gamma(t) for every day (Eqs. 12-16).

    returns: (n_days, n_bars, N) five-minute returns of the day; NaN (stock absent) counts as zero.
    weights: (n_days, K, N) factor weights omega_ai(t) of the day.
    Returns h, gamma of shape (n_days, K, K) with gamma_aa = 1.
    """
    n_days, _, N = returns.shape
    K = weights.shape[1]
    assert weights.shape == (n_days, K, N)
    E = np.zeros((N, N))
    E_tilde = np.zeros((N, N))
    Eh3 = np.zeros((K, K))
    Eg3 = np.zeros((K, K))
    h = np.empty((n_days, K, K))
    gamma = np.empty((n_days, K, K))
    for t in range(n_days):
        r = np.nan_to_num(returns[t].astype(np.float64))
        E = intraday_ema_update(E, r, alpha, bars_per_day)  # Eq. 12
        E_tilde = (1.0 - alpha) * E_tilde + alpha * E  # Eq. 13
        W = weights[t]
        Eh = W @ E_tilde @ W.T  # Eq. 14
        Eg = (W * np.diag(E_tilde)) @ W.T
        Eh3 = (1.0 - alpha) * Eh3 + alpha * Eh  # Eq. 15
        Eg3 = (1.0 - alpha) * Eg3 + alpha * Eg
        s = np.sqrt(np.clip(np.diag(Eg3), 1e-300, None))  # Eq. 16
        h[t] = Eh3 / (s[:, None] * s[None, :])
        gamma[t] = Eg3 / (s[:, None] * s[None, :])
    return h, gamma


def inv_sqrt_psd(G: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """Symmetric inverse square root of batched positive semi-definite matrices (..., K, K)."""
    w, V = np.linalg.eigh(G)
    return (V / np.sqrt(np.clip(w, floor, None))[..., None, :]) @ np.swapaxes(V, -1, -2)


def reduced_correlation(h: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """C_p(t) = gamma^{-1/2}(t) h(t) gamma^{-1/2}(t) (Eq. 1) for every day."""
    G = inv_sqrt_psd(gamma)
    C = G @ h @ G
    return 0.5 * (C + np.swapaxes(C, -1, -2))
