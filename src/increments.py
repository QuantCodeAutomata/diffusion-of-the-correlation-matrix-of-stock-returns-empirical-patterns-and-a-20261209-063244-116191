"""Increments S^0, S^1, S^2 of the reduced correlation matrix and their diffusion patterns (paper Eqs. 2-5, 18)."""

import numpy as np

KINDS = ("S0", "S1", "S2")
_TINY = 1e-12  # guard of divisions by vanishing eigenvalues or variances


def eigh_desc(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns, matching order) of symmetric matrices (..., K, K)."""
    w, V = np.linalg.eigh(C)
    return w[..., ::-1].copy(), V[..., ::-1].copy()


def corr_cov(M: np.ndarray) -> np.ndarray:
    """CorrCov(M)_ij = M_ij / sqrt(M_ii M_jj) for batched matrices (Eq. 4)."""
    d = np.sqrt(np.clip(np.diagonal(M, axis1=-2, axis2=-1), _TINY, None))
    return M / (d[..., :, None] * d[..., None, :])


def increments(M: np.ndarray, omega_t: np.ndarray, omega_tau: np.ndarray) -> dict[str, np.ndarray]:
    """The three increments in the basis of the initial eigenvectors.

    M = O^T(t) C(t+tau) O(t) (..., K, K); omega_t = eigenvalues of C(t); omega_tau = eigenvalues of C(t+tau),
    both descending (..., K). Returns S0 = M - Omega(t) (Eq. 2), S1 = (Omega(t)/Omega(t+tau))^{1/2} M
    (Omega(t)/Omega(t+tau))^{1/2} - Omega(t) (Eq. 3, element-wise ratio of diagonal matrices) and
    S2 = CorrCov[M] - I (Eq. 4).
    """
    K = M.shape[-1]
    eye = np.eye(K)
    S0 = M - omega_t[..., :, None] * eye
    ratio = np.sqrt(omega_t / np.clip(omega_tau, _TINY, None))
    S1 = ratio[..., :, None] * M * ratio[..., None, :] - omega_t[..., :, None] * eye
    S2 = corr_cov(M) - eye
    return {"S0": S0, "S1": S1, "S2": S2}


def lambda_max(eig: np.ndarray) -> float:
    """Mean over the rows of the largest eigenvalue in absolute value; eig has shape (n, K)."""
    return float(np.mean(np.max(np.abs(eig), axis=-1)))


def n_eff(eig: np.ndarray) -> float:
    """Mean over the rows of N_eff = (sum_k |lambda_k|)^2 / sum_k lambda_k^2 (Eq. 5)."""
    num = np.sum(np.abs(eig), axis=-1) ** 2
    den = np.sum(eig ** 2, axis=-1)
    return float(np.mean(num / np.clip(den, _TINY ** 2, None)))


def lag_eigenvalues(M: np.ndarray, omega_t: np.ndarray, omega_tau: np.ndarray, kinds=KINDS) -> dict[str, np.ndarray]:
    """Eigenvalues (n, K) of the requested increments for one lag."""
    S = increments(M, omega_t, omega_tau)
    return {k: np.linalg.eigvalsh(S[k]) for k in kinds}


def _empty_patterns(n_lags: int, kinds) -> dict:
    return {"lmax": {k: np.full(n_lags, np.nan) for k in kinds},
            "neff": {k: np.full(n_lags, np.nan) for k in kinds}, "samples": {}}


def series_patterns(C: np.ndarray, lags, keep_lags=(), kinds=KINDS) -> dict:
    """Diffusion patterns of a series of matrices C (T, K, K), analysed as the data (Section 2.2).

    For each lag tau, all valid date pairs (t, t+tau) are used. Returns {"lmax": {kind: array over lags},
    "neff": {kind: array over lags}, "samples": {(kind, tau): pooled eigenvalues over dates}} where the
    samples are kept only for the lags in ``keep_lags``.
    """
    lags = list(lags)
    assert C.ndim == 3 and C.shape[1] == C.shape[2], "C must have shape (T, K, K)"
    assert max(lags) < C.shape[0], "lag longer than the series"
    omega, O = eigh_desc(C)
    out = _empty_patterns(len(lags), kinds)
    for i, tau in enumerate(lags):
        n = C.shape[0] - tau
        M = np.swapaxes(O[:n], 1, 2) @ C[tau:] @ O[:n]
        eig = lag_eigenvalues(M, omega[:n], omega[tau:], kinds)
        for k in kinds:
            out["lmax"][k][i] = lambda_max(eig[k])
            out["neff"][k][i] = n_eff(eig[k])
            if tau in keep_lags:
                out["samples"][(k, tau)] = eig[k].ravel()
    return out


def path_patterns(P: np.ndarray, omega0: np.ndarray, lags, keep_lags=(), kinds=KINDS) -> dict:
    """Diffusion patterns of simulated matrices P (n_paths, n_lags, K, K) written in the basis of the initial
    eigenvectors (Eq. 18): S0 = P - Omega_0, S2 = CorrCov[P] - I, S1 through Eq. 3 with the eigenvalues of P.
    """
    lags = list(lags)
    assert P.shape[1] == len(lags), "P must hold one matrix per lag"
    out = _empty_patterns(len(lags), kinds)
    for i, tau in enumerate(lags):
        Pi = P[:, i]
        omega_tau = np.linalg.eigvalsh(Pi)[:, ::-1]
        omega_t = np.broadcast_to(omega0, omega_tau.shape)
        eig = lag_eigenvalues(Pi, omega_t, omega_tau, kinds)
        for k in kinds:
            out["lmax"][k][i] = lambda_max(eig[k])
            out["neff"][k][i] = n_eff(eig[k])
            if tau in keep_lags:
                out["samples"][(k, tau)] = eig[k].ravel()
    return out


def mean_lmax_s0(P: np.ndarray, omega0: np.ndarray) -> float:
    """Average over the lags of |lambda|max of S0 for simulated matrices (calibration objective)."""
    vals = [lambda_max(np.linalg.eigvalsh(P[:, i] - omega0 * np.eye(P.shape[-1]))) for i in range(P.shape[1])]
    return float(np.mean(vals))
