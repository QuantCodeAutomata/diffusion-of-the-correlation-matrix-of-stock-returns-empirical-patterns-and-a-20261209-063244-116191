"""Normalised variogram of the daily factor correlation levels and the choice of the relaxation time (Section 3, Figure 1).

Run: python -m exp.exp2_variogram
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from exp.exp1_patterns import load_measured_state  # noqa: E402
from src import config as cfg  # noqa: E402
from src.variogram import normalised_variogram, ou_variogram  # noqa: E402

PAPER_GUIDE = {0: 2.00, 20: 1.75, 40: 1.50, 60: 1.30, 80: 1.15, 100: 1.00, 120: 0.90, 140: 0.80, 160: 0.70}


def main() -> None:
    results = Path(cfg.RESULTS_DIR)
    results.mkdir(exist_ok=True)
    h = load_measured_state()["h"]
    fcl = np.einsum("tii->ti", h)  # lambda_i^0(t) = h_ii(t) since gamma_ii(t) = 1 (Eq. 6)
    lags = np.arange(1, cfg.VARIOGRAM_MAX_LAG + 1)
    v_raw = normalised_variogram(fcl, lags, cfg.VARIOGRAM_TAU0)
    x = np.log(fcl / fcl.mean(axis=0))  # Eq. 7
    v_log = normalised_variogram(x, lags, cfg.VARIOGRAM_TAU0)
    guide = 2 * ou_variogram(lags, cfg.FCL_RELAXATION_DAYS, cfg.VARIOGRAM_TAU0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, v, name in zip(axes, (v_raw, v_log), ("raw FCL", "log-normalised FCL x_i")):
        ax.plot(lags, v, lw=0.7, alpha=0.6)
        ax.plot(lags, guide, "k", lw=3, label="2 x OU variogram, 1/alpha = 60 d")
        ax.set_xlabel("tau (days)")
        ax.set_ylabel("normalised variogram V(tau)")
        ax.set_title(f"23 factors, {name}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(results / "exp2_variograms.png", dpi=130)
    plt.close(fig)

    peak = lambda v: lags[np.argmax(v[: 60], axis=0)]  # noqa: E731
    table = pd.DataFrame({
        "factor": np.arange(1, fcl.shape[1] + 1),
        "peak_lag_raw": peak(v_raw), "peak_value_raw": v_raw[:60].max(axis=0), "V_raw_tau160": v_raw[-1],
        "peak_lag_log": peak(v_log), "peak_value_log": v_log[:60].max(axis=0), "V_log_tau160": v_log[-1],
        "V_raw_tau20": v_raw[19], "V_raw_tau60": v_raw[59], "V_log_tau20": v_log[19], "V_log_tau60": v_log[59],
    })
    table.to_csv(results / "exp2_variogram_summary.csv", index=False)
    guide_tab = pd.DataFrame({
        "tau": list(PAPER_GUIDE), "paper_guide": list(PAPER_GUIDE.values()),
        "computed_guide": [float(2 * ou_variogram([max(t, 1e-9)], cfg.FCL_RELAXATION_DAYS, cfg.VARIOGRAM_TAU0)[0]) for t in PAPER_GUIDE],
    })
    guide_tab.to_csv(results / "exp2_guide_line.csv", index=False)
    agg = {
        "mean_peak_value_raw": float(table.peak_value_raw.mean()), "mean_peak_lag_raw": float(table.peak_lag_raw.mean()),
        "mean_peak_value_log": float(table.peak_value_log.mean()), "mean_peak_lag_log": float(table.peak_lag_log.mean()),
        "share_factors_peak_above_1_raw": float((table.peak_value_raw > 1.0).mean()),
        "share_factors_below_guide_tau60_raw": float((table.V_raw_tau60 < 2 * ou_variogram([60], 60, 5)[0]).mean()),
        "share_factors_below_guide_tau60_log": float((table.V_log_tau60 < 2 * ou_variogram([60], 60, 5)[0]).mean()),
        "share_factors_below_guide_tau160_raw": float((table.V_raw_tau160 < guide[-1]).mean()),
    }
    pd.Series(agg).to_csv(results / "exp2_aggregate.csv", header=["value"])
    print(guide_tab.to_string())
    print(pd.Series(agg).to_string())


if __name__ == "__main__":
    main()
