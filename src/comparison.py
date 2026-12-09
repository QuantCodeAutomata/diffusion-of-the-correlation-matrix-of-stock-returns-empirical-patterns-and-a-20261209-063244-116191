"""Registry of the six diffusion models: simulation, single-parameter calibration and patterns (paper Sections 3-4, Appendix D)."""

from functools import partial
from typing import Callable

import numpy as np

from src import config as cfg
from src.evaluation import calibrate, criteria_table
from src.increments import KINDS, mean_lmax_s0, path_patterns, series_patterns
from src.models_matrix import simulate_fcl_series, simulate_wishart, simulate_wright_fisher
from src.models_rotation import simulate_gram_schmidt, simulate_kac, simulate_sde_rotations

MODELS = ("stochastic_fcl", "wishart", "wright_fisher", "gram_schmidt", "kac_walk", "sde_rotations")
PARAM_NAMES = {"stochastic_fcl": "sigma", "wishart": "sigma", "wright_fisher": "u (process time per day)",
               "gram_schmidt": "epsilon", "kac_walk": "theta", "sde_rotations": "epsilon"}
PAPER_PARAMS = {"stochastic_fcl": cfg.FCL_SIGMA_PAPER, "wishart": cfg.WISHART_SIGMA_PAPER, "wright_fisher": cfg.WF_U_PAPER,
                "gram_schmidt": cfg.GS_EPS_PAPER, "kac_walk": cfg.KAC_THETA_PAPER, "sde_rotations": cfg.SDE_EPS_PAPER}
BRACKETS = {"stochastic_fcl": cfg.FCL_SIGMA_BRACKET, "wishart": cfg.WISHART_SIGMA_BRACKET, "wright_fisher": cfg.WF_U_BRACKET,
            "gram_schmidt": cfg.GS_EPS_BRACKET, "kac_walk": cfg.KAC_THETA_BRACKET, "sde_rotations": cfg.SDE_EPS_BRACKET}


def path_simulator(model: str, omega0: np.ndarray, n_paths: int, seed: int) -> Callable[[float], np.ndarray]:
    """Function parameter -> simulated matrices P (n_paths, n_lags, K, K) for a path-based model (Appendix D)."""
    n_lags = len(cfg.LAGS)
    if model == "wishart":
        return partial(simulate_wishart, omega0=omega0, n_paths=n_paths, n_lags=n_lags, seed=seed, L=cfg.WISHART_L)
    if model == "wright_fisher":
        return partial(simulate_wright_fisher, omega0=omega0, n_paths=n_paths, n_lags=n_lags, seed=seed,
                       k=cfg.WF_K, a=cfg.WF_A, steps_per_day=cfg.WF_STEPS_PER_DAY)
    if model == "gram_schmidt":
        return partial(simulate_gram_schmidt, omega0=omega0, n_paths=n_paths, n_lags=n_lags, seed=seed, mu=cfg.GS_MU)
    if model == "kac_walk":
        return partial(simulate_kac, omega0=omega0, n_paths=n_paths, n_lags=n_lags, seed=seed,
                       n_rotations=cfg.KAC_ROTATIONS_PER_DAY, n_reversions=cfg.KAC_REVERSIONS_PER_DAY, g=cfg.KAC_G)
    if model == "sde_rotations":
        return partial(simulate_sde_rotations, omega0=omega0, n_paths=n_paths, n_lags=n_lags, seed=seed,
                       mu=cfg.SDE_MU, steps_per_day=cfg.SDE_STEPS_PER_DAY)
    raise ValueError(f"unknown path model {model}")


def fcl_series_patterns(sigma: float, C0: np.ndarray, seed: int, n_days: int = cfg.FCL_N_DAYS, kinds=KINDS) -> dict:
    """Patterns of one simulated stochastic-FCL series analysed exactly as the data (Section 3)."""
    C = simulate_fcl_series(sigma, C0, n_days, cfg.FCL_ALPHA, seed)
    return series_patterns(C, cfg.LAGS, keep_lags=cfg.LAGS_KS, kinds=kinds)


def model_patterns(model: str, param: float, omega0: np.ndarray, C0: np.ndarray, n_paths: int, seed: int) -> dict:
    """Patterns (|lambda|max, N_eff, eigenvalue samples at the comparison lags) of one model at one parameter value."""
    if model == "stochastic_fcl":
        return fcl_series_patterns(param, C0, seed)
    P = path_simulator(model, omega0, n_paths, seed)(param)
    return path_patterns(P, omega0, cfg.LAGS, keep_lags=cfg.LAGS_KS)


def calibration_objective(model: str, omega0: np.ndarray, C0: np.ndarray, n_paths: int, seed: int) -> Callable[[float], float]:
    """Average over tau = 1..50 of |lambda|max of S0 as a function of the parameter, with a fixed seed."""
    if model == "stochastic_fcl":
        def objective(sigma: float) -> float:
            return float(np.mean(fcl_series_patterns(sigma, C0, seed, kinds=("S0",))["lmax"]["S0"]))
        return objective
    sim = path_simulator(model, omega0, n_paths, seed)
    return lambda x: mean_lmax_s0(sim(x), omega0)


def calibrate_model(model: str, omega0: np.ndarray, C0: np.ndarray, target: float, n_paths: int, seed: int) -> float:
    """Parameter such that the tau-average of |lambda|max of S0 equals ``target`` (Section 4.2)."""
    return calibrate(calibration_objective(model, omega0, C0, n_paths, seed), target, BRACKETS[model], xtol=1e-5 * BRACKETS[model][1])


def evaluate_model(model: str, measured: dict, omega0: np.ndarray, C0: np.ndarray, target: float, n_paths: int,
                   seed: int, param: float | None = None) -> dict:
    """Calibrate (unless ``param`` is given) and analyse one model, then compute its 21 criteria against the measured patterns.

    Returns {"param", "patterns", "criteria", "mean_lmax_S0"}; ``measured`` is the output of ``series_patterns`` on
    the measured daily matrices with samples kept at the lags of the comparison.
    """
    if param is None:
        param = calibrate_model(model, omega0, C0, target, n_paths, seed)
    pat = model_patterns(model, param, omega0, C0, n_paths, seed)
    return {"param": param, "patterns": pat, "criteria": criteria_table(pat, measured),
            "mean_lmax_S0": float(np.mean(pat["lmax"]["S0"]))}
