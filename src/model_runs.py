"""Shared run, tabulation and plotting helpers of the model experiments (paper Sections 3-5, Appendix D)."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as cfg  # noqa: E402
from src.comparison import PAPER_PARAMS, PARAM_NAMES, evaluate_model  # noqa: E402
from src.increments import KINDS, eigh_desc  # noqa: E402


def benchmarks(C: np.ndarray, measured: dict, config: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(Omega_0, C_p0, target) of a benchmark configuration.

    'paper': Omega_0 of Table 2 and target 7.57 (C_p0 is not published and is always the measured time average);
    'measured': Omega_0 and the target recomputed from the measured daily matrices.
    """
    C0 = C.mean(axis=0)
    if config == "paper":
        return np.array(cfg.OMEGA0_PAPER), C0, cfg.CALIBRATION_TARGET_PAPER
    omega, _ = eigh_desc(C)
    return omega.mean(axis=0), C0, float(np.mean(measured["lmax"]["S0"]))


def run_and_save(model: str, C: np.ndarray, measured: dict, n_paths: int, prefix: str,
                 configs: tuple[str, ...] = ("measured", "paper"), seed: int = cfg.SEED) -> dict:
    """Calibrate and evaluate one model in each benchmark configuration; save tables and figures in results/.

    Writes <prefix>_summary.csv (rows = configuration; calibrated parameter, paper value, mean |lambda|max of S0,
    N_eff, the 21 criteria), <prefix>_lmax_curves.csv (rows = lag) and <prefix>_curves.png / <prefix>_distributions.png.
    """
    results = Path(cfg.RESULTS_DIR)
    results.mkdir(exist_ok=True)
    rows, curves, out = [], {}, {}
    for config in configs:
        omega0, C0, target = benchmarks(C, measured, config)
        res = evaluate_model(model, measured, omega0, C0, target, n_paths, seed)
        out[config] = res
        pat = res["patterns"]
        row = {"config": config, "parameter": PARAM_NAMES[model], "calibrated": res["param"], "paper": PAPER_PARAMS[model],
               "target": target, "mean_lmax_S0": res["mean_lmax_S0"]}
        for k in KINDS:
            for tau in cfg.LAGS_KS:
                row[f"neff_{k}_tau{tau}"] = float(pat["neff"][k][cfg.LAGS.index(tau)])
            for tau in cfg.PAPER_LMAX_TAUS:
                row[f"lmax_{k}_tau{tau}"] = float(pat["lmax"][k][cfg.LAGS.index(tau)])
        row.update(res["criteria"])
        rows.append(row)
        for k in KINDS:
            curves[f"{config}_{k}"] = pat["lmax"][k]
    pd.DataFrame(rows).set_index("config").to_csv(results / f"{prefix}_summary.csv")
    pd.DataFrame({**curves, **{f"data_{k}": measured["lmax"][k] for k in KINDS}},
                 index=pd.Index(cfg.LAGS, name="tau")).to_csv(results / f"{prefix}_lmax_curves.csv")
    plot_model(model, out[configs[0]]["patterns"], measured, str(results / f"{prefix}_curves.png"),
               str(results / f"{prefix}_distributions.png"))
    return out


def plot_model(model: str, pat: dict, measured: dict, curves_path: str, dist_path: str) -> None:
    """|lambda|max(tau) curves and eigenvalue distributions at tau = 1, 10, 30 days against the measurements."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, k in zip(axes, KINDS):
        ax.plot(cfg.LAGS, measured["lmax"][k], label="measured")
        ax.plot(cfg.LAGS, pat["lmax"][k], label=model)
        ax.set_xlabel("tau (days)")
        ax.set_ylabel(f"|lambda|max, {k}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(curves_path, dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for i, k in enumerate(KINDS):
        for j, tau in enumerate(cfg.LAGS_KS):
            ax = axes[i, j]
            data, sim = measured["samples"][(k, tau)], pat["samples"][(k, tau)]
            both = np.concatenate([data, sim])
            bins = np.linspace(np.percentile(both, 0.05), np.percentile(both, 99.95), 120)
            ax.hist(data, bins=bins, density=True, histtype="step", label="measured")
            ax.hist(sim, bins=bins, density=True, histtype="step", label=model)
            ax.set_yscale("log")
            ax.set_title(f"{k}, tau = {tau} d")
            ax.set_xlabel("eigenvalue")
            ax.set_ylabel("density")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(dist_path, dpi=110)
    plt.close(fig)


def model_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--n-paths", type=int, default=cfg.N_PATHS, help="paths per model (paper: 2000)")
    return p
