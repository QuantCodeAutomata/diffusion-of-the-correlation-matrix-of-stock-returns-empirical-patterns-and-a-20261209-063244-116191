"""Normalised variogram of a daily series (paper Section 3, Appendix A, Eqs. 10-11)."""

import numpy as np


def normalised_variogram(s: np.ndarray, lags, tau0: int) -> np.ndarray:
    """V(tau) = Var[s(u) - s(u - tau)] / {(tau / tau0) Var[s(u) - s(u - tau0)]} (Eq. 10), Var over all overlapping pairs.

    s: (T,) or (T, n_series); returns (n_lags,) or (n_lags, n_series).
    """
    s = np.asarray(s, float)
    assert max(max(lags), tau0) < s.shape[0], "lag longer than the series"
    ref = np.var(s[tau0:] - s[:-tau0], axis=0)
    return np.array([np.var(s[t:] - s[:-t], axis=0) / ((t / tau0) * ref) for t in lags])


def ou_variogram(lags, relaxation_days: float, tau0: int) -> np.ndarray:
    """Variogram of an Ornstein-Uhlenbeck process of relaxation time 1/alpha observed without filter (Eq. 11):
    V(tau) = tau0 (1 - exp(-alpha tau)) / [tau (1 - exp(-alpha tau0))]."""
    lags = np.asarray(lags, float)
    alpha = 1.0 / relaxation_days
    return tau0 * (1 - np.exp(-alpha * lags)) / (lags * (1 - np.exp(-alpha * tau0)))
