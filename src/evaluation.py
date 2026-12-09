"""Calibration of the single free parameter and the comparison criteria of the six diffusion models (paper Section 4.3)."""

from typing import Callable

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src import config as cfg
from src.increments import KINDS


def calibrate(objective: Callable[[float], float], target: float, bracket: tuple[float, float],
              xtol: float = 1e-6) -> float:
    """Root of objective(x) = target on ``bracket`` (Brent). The objective must use a fixed random seed so that it
    is a deterministic, monotone function of the parameter; a bracket that does not enclose the target raises."""
    lo, hi = bracket
    f_lo, f_hi = objective(lo) - target, objective(hi) - target
    if f_lo * f_hi > 0:
        raise ValueError(f"target {target} not bracketed: f({lo})={f_lo + target:.4f}, f({hi})={f_hi + target:.4f}")
    return float(optimize.brentq(lambda x: objective(x) - target, lo, hi, xtol=xtol))


def lmax_error(sim_curve: np.ndarray, measured_curve: np.ndarray) -> float:
    """Root-mean-square difference between the simulated and measured |lambda|max(tau) curves over tau = 1..50,
    divided by the average of the measured curve (Section 4.3)."""
    sim_curve, measured_curve = np.asarray(sim_curve, float), np.asarray(measured_curve, float)
    assert sim_curve.shape == measured_curve.shape
    return float(np.sqrt(np.mean((sim_curve - measured_curve) ** 2)) / np.mean(measured_curve))


def ks_distance(sim: np.ndarray, measured: np.ndarray, rescale: bool = False) -> float:
    """Two-sample Kolmogorov-Smirnov distance; with ``rescale`` both samples are divided by their own standard deviation."""
    sim, measured = np.asarray(sim, float).ravel(), np.asarray(measured, float).ravel()
    if rescale:
        sim, measured = sim / sim.std(), measured / measured.std()
    return float(stats.ks_2samp(sim, measured).statistic)


def criteria_table(sim: dict, measured: dict, lags_ks=cfg.LAGS_KS) -> dict[str, float]:
    """The 21 criteria of one model: error on |lambda|max for S0, S1, S2 (3), KS distances at tau = 1, 10, 30 for
    the three increments (9), the same after rescaling to unit variance (9).

    ``sim`` and ``measured`` are outputs of ``series_patterns`` / ``path_patterns`` with samples kept at ``lags_ks``.
    """
    out: dict[str, float] = {}
    for k in KINDS:
        out[f"err_lmax_{k}"] = lmax_error(sim["lmax"][k], measured["lmax"][k])
    for rescale, tag in ((False, "ks"), (True, "ksr")):
        for k in KINDS:
            for tau in lags_ks:
                out[f"{tag}_{k}_tau{tau}"] = ks_distance(sim["samples"][(k, tau)], measured["samples"][(k, tau)], rescale)
    return out


def mean_ranks(table: pd.DataFrame) -> pd.Series:
    """Mean over criteria (columns) of the rank (1 = smallest) of each model (rows); ties share the average rank."""
    return table.rank(axis=0, method="average").mean(axis=1)
