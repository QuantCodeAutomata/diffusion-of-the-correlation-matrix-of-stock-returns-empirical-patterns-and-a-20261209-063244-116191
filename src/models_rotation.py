"""Mean-reverting random walks on rotation matrices (paper Appendix D.3, Eqs. 21-24).

Every simulator returns P of shape (n_paths, n_lags, K, K): P(t, tau) = O^T(t, tau) Omega_0 O(t, tau)
(Eq. 21) for tau = 1..n_lags days, on independent paths started from O = I.
"""

import numpy as np


def gram_schmidt_rows(V: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalisation of the rows of V (..., K, K) in fixed order, without permutations.

    Implemented through the QR decomposition of V^T with the signs fixed so that the diagonal of R is
    positive, which is exactly classical Gram-Schmidt on the rows.
    """
    Q, R = np.linalg.qr(np.swapaxes(V, -1, -2))
    sign = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    sign[sign == 0] = 1.0
    return np.swapaxes(Q * sign[..., None, :], -1, -2)


def rotation_to_matrix(O: np.ndarray, omega0: np.ndarray) -> np.ndarray:
    """P = O^T Omega_0 O for batched rotation matrices (Eq. 21)."""
    return np.swapaxes(O, -1, -2) @ (omega0[:, None] * O)


def simulate_gram_schmidt(eps: float, omega0: np.ndarray, n_paths: int, n_lags: int, seed: int, mu: float) -> np.ndarray:
    """O <- GS[O + mu I + eps W] once per day, W with iid standard normal entries (Eq. 22)."""
    K = len(omega0)
    rng = np.random.default_rng(seed)
    O = np.broadcast_to(np.eye(K), (n_paths, K, K)).copy()
    P = np.empty((n_paths, n_lags, K, K))
    for d in range(n_lags):
        O = gram_schmidt_rows(O + mu * np.eye(K) + eps * rng.standard_normal((n_paths, K, K)))
        P[:, d] = rotation_to_matrix(O, omega0)
    return P


def _rotate_rows(O: np.ndarray, i: np.ndarray, j: np.ndarray, angle: np.ndarray) -> None:
    """In place on every path: rows i and j of O are rotated by ``angle`` (2x2 Givens rotation)."""
    idx = np.arange(O.shape[0])
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    row_i, row_j = O[idx, i].copy(), O[idx, j].copy()
    O[idx, i] = c * row_i + s * row_j
    O[idx, j] = -s * row_i + c * row_j


def kac_reversion_angle(O: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows (i, j) and angle of the reversion step.

    i maximises |O_ii - 1|, j maximises |O_ij - O_ji|, and the angle phi maximises O_ii + O_jj after rotating
    the rows i and j by phi: O_ii + O_jj -> c (O_ii + O_jj) + s (O_ji - O_ij), hence
    phi = atan2(O_ji - O_ij, O_ii + O_jj).
    """
    idx = np.arange(O.shape[0])
    diag = np.diagonal(O, axis1=1, axis2=2)
    i = np.argmax(np.abs(diag - 1.0), axis=1)
    asym = np.abs(O[idx, i] - O[idx, :, i])
    asym[idx, i] = -1.0
    j = np.argmax(asym, axis=1)
    phi = np.arctan2(O[idx, j, i] - O[idx, i, j], O[idx, i, i] + O[idx, j, j])
    return i, j, phi


def simulate_kac(theta: float, omega0: np.ndarray, n_paths: int, n_lags: int, seed: int,
                 n_rotations: int, n_reversions: int, g: float) -> np.ndarray:
    """Kac walk with drift: per day ``n_rotations`` random pairwise rotations by +-theta (Eq. 23) followed by
    ``n_reversions`` reversion rotations by the fraction g of the angle that brings O closest to the identity."""
    K = len(omega0)
    rng = np.random.default_rng(seed)
    O = np.broadcast_to(np.eye(K), (n_paths, K, K)).copy()
    P = np.empty((n_paths, n_lags, K, K))
    for d in range(n_lags):
        for _ in range(n_rotations):
            i = rng.integers(0, K, n_paths)
            j = (i + rng.integers(1, K, n_paths)) % K
            _rotate_rows(O, i, j, theta * rng.choice([-1.0, 1.0], n_paths))
        for _ in range(n_reversions):
            i, j, phi = kac_reversion_angle(O)
            _rotate_rows(O, i, j, g * phi)
        P[:, d] = rotation_to_matrix(O, omega0)
    return P


def simulate_sde_rotations(eps: float, omega0: np.ndarray, n_paths: int, n_lags: int, seed: int,
                           mu: float, steps_per_day: int) -> np.ndarray:
    """Euler scheme of dO = mu (O^T - O) dt + eps dA (Eq. 24), A antisymmetric Brownian motion, dt = 1/steps_per_day
    day, rows re-orthonormalised by Gram-Schmidt after every step."""
    K = len(omega0)
    dt = 1.0 / steps_per_day
    rng = np.random.default_rng(seed)
    upper = np.triu(np.ones((K, K)), 1)
    O = np.broadcast_to(np.eye(K), (n_paths, K, K)).copy()
    P = np.empty((n_paths, n_lags, K, K))
    for d in range(n_lags):
        for _ in range(steps_per_day):
            dA = rng.standard_normal((n_paths, K, K)) * np.sqrt(dt) * upper
            dA = dA - np.swapaxes(dA, 1, 2)
            O = gram_schmidt_rows(O + mu * (np.swapaxes(O, 1, 2) - O) * dt + eps * dA)
        P[:, d] = rotation_to_matrix(O, omega0)
    return P
