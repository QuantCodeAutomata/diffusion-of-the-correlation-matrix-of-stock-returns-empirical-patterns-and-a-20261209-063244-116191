"""Empirical diffusion patterns of the reduced correlation matrix from five-minute returns (paper Section 2).

Builds C_p(t) from the 500 most liquid US stocks (Appendix B), measures |lambda|max(tau), the eigenvalue
distributions and N_eff for S0, S1, S2 (Eqs. 2-5), and the benchmarks Omega_0, C_p0 and the calibration target.
Run: python -m exp.exp1_patterns
"""

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import data_loader as dl  # noqa: E402
from src import config as cfg  # noqa: E402
from src.estimation import estimate_h_gamma, reduced_correlation  # noqa: E402
from src.factors import factor_weights  # noqa: E402
from src.increments import KINDS, eigh_desc, series_patterns  # noqa: E402

STATE_PATH = Path(cfg.SCRATCH_DIR) / "measured_state.npz"
PATTERNS_PATH = Path(cfg.SCRATCH_DIR) / "measured_patterns.pkl"
CACHE = Path(dl.CACHE_DIR)


def _frames(daily: dict[str, pd.DataFrame], tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = pd.concat({t: daily[t]["close"] for t in tickers if t in daily}, axis=1)
    volume = pd.concat({t: daily[t]["volume"] for t in tickers if t in daily}, axis=1)
    return close.reindex(columns=tickers), volume.reindex(columns=tickers)


def _assert_only_post_delisting_gaps(errors: list[dict], start: str, end: str) -> None:
    """Failed chunks are accepted only as a trailing run of years of a ticker (no bars after its delisting)."""
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    failed: dict[str, set[int]] = {}
    for entry in errors:
        failed.setdefault(entry["ticker"], set()).add(entry["year"])
    for ticker, bad in failed.items():
        first_bad = min(bad)
        assert all(y in bad for y in years if y >= first_bad), f"{ticker}: chunks fail before later years load"
    print(f"{len(failed)} tickers have no bars after delisting ({len(errors)} empty ticker-years)")


def build_measured_state() -> dict:
    """Run the estimation pipeline on market data and store h, gamma, C_p and the dates in the scratch directory."""
    Path(cfg.SCRATCH_DIR).mkdir(parents=True, exist_ok=True)
    uni_path = CACHE / f"universe_{cfg.UNIVERSE_AS_OF}_{cfg.UNIVERSE_SIZE}.csv"
    if uni_path.exists():
        universe = pd.read_csv(uni_path)
    else:
        universe = dl.liquid_universe(cfg.UNIVERSE_AS_OF, cfg.UNIVERSE_SIZE)
        universe.to_csv(uni_path, index=False)
    tickers = list(universe["ticker"])
    bars, log = dl.load_intraday(tickers, cfg.SAMPLE_START, cfg.SAMPLE_END, cfg.UNIVERSE_AS_OF)
    errors = [entry for entry in log if "error" in entry]
    _assert_only_post_delisting_gaps(errors, cfg.SAMPLE_START, cfg.SAMPLE_END)
    returns, days, loaded = dl.to_return_panel(bars)
    del bars
    daily = dl.load_daily(["C:EURUSD"] + loaded, cfg.PIT_EXTRA_START, cfg.SAMPLE_END, cfg.UNIVERSE_AS_OF)
    close, volume = _frames(daily, loaded)
    eurusd = daily["C:EURUSD"]["close"]
    fund = dl.load_fundamentals(loaded, "2011-01-01", cfg.SAMPLE_END)
    sic = dl.load_sic_codes(loaded, cfg.UNIVERSE_AS_OF)
    ust10y = dl.load_treasury_10y(cfg.PIT_EXTRA_START, cfg.SAMPLE_END)
    W_all, names = factor_weights(close, volume, fund, sic, eurusd, ust10y)
    pos = close.index.get_indexer(days)
    assert (pos >= 0).all(), "intraday days missing from the daily calendar"
    weights = W_all[pos]
    h, gamma = estimate_h_gamma(returns, weights)
    keep = slice(cfg.BURN_IN_DAYS, None)
    C = reduced_correlation(h[keep], gamma[keep])
    state = {"C": C, "h": h[keep], "gamma": gamma[keep], "days": days[keep].to_numpy(), "n_stocks": len(loaded),
             "factors": np.array(names), "n_with_sic": int(sic.reindex(loaded).notna().sum())}
    np.savez(STATE_PATH, **state)
    return state


def load_measured_state(rebuild: bool = False) -> dict:
    """Measured daily matrices (scratch cache, built on first use)."""
    if rebuild or not STATE_PATH.exists():
        return build_measured_state()
    with np.load(STATE_PATH, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def measured_patterns(C: np.ndarray, rebuild: bool = False) -> dict:
    """Patterns of the measured series for all lags (cached in the scratch directory)."""
    if PATTERNS_PATH.exists() and not rebuild:
        return pickle.loads(PATTERNS_PATH.read_bytes())
    pat = series_patterns(C, cfg.LAGS, keep_lags=cfg.LAGS_KS)
    PATTERNS_PATH.write_bytes(pickle.dumps(pat))
    return pat


def _plot_patterns(pat: dict, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, k in zip(axes, KINDS):
        ax.plot(cfg.LAGS, pat["lmax"][k], label="measured")
        ax.set_xlabel("tau (days)")
        ax.set_ylabel(f"|lambda|max, {k}")
        ax.set_title(f"Largest eigenvalue of {k}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_distributions(pat: dict, path: str) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for i, k in enumerate(KINDS):
        for j, tau in enumerate(cfg.LAGS_KS):
            ax = axes[i, j]
            s = pat["samples"][(k, tau)]
            ax.hist(s, bins=200, density=True, log=True)
            ax.set_title(f"{k}, tau = {tau} d")
            ax.set_xlabel("eigenvalue")
            ax.set_ylabel("density (log)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    results = Path(cfg.RESULTS_DIR)
    results.mkdir(exist_ok=True)
    state = load_measured_state(rebuild=True)
    C = state["C"]
    print(f"days={C.shape[0]} first={state['days'][0]} last={state['days'][-1]} stocks={state['n_stocks']} K={C.shape[1]}")
    pat = measured_patterns(C, rebuild=True)
    omega, _ = eigh_desc(C)
    omega0 = omega.mean(axis=0)
    lmax = pd.DataFrame({k: pat["lmax"][k] for k in KINDS}, index=pd.Index(cfg.LAGS, name="tau"))
    lmax.to_csv(results / "exp1_lmax_by_lag.csv")
    neff = pd.DataFrame({k: pat["neff"][k] for k in KINDS}, index=pd.Index(cfg.LAGS, name="tau"))
    neff.to_csv(results / "exp1_neff_by_lag.csv")
    summary = {
        "n_days": int(C.shape[0]), "n_stocks": int(state["n_stocks"]),
        "target_measured": float(lmax["S0"].mean()), "target_paper": cfg.CALIBRATION_TARGET_PAPER,
    }
    for k in KINDS:
        for tau in cfg.PAPER_LMAX_TAUS:
            summary[f"lmax_{k}_tau{tau}"] = float(lmax.loc[tau, k])
        for tau in cfg.LAGS_KS:
            summary[f"neff_{k}_tau{tau}"] = float(neff.loc[tau, k])
    pd.Series(summary).to_csv(results / "exp1_summary.csv", header=["value"])
    pd.DataFrame({"measured": omega0, "paper": cfg.OMEGA0_PAPER}, index=pd.Index(range(1, C.shape[1] + 1), name="rank")
                 ).to_csv(results / "exp1_omega0.csv")
    pd.DataFrame(C.mean(axis=0)).to_csv(results / "exp1_Cp0.csv", index=False, header=False)
    _plot_patterns(pat, str(results / "exp1_lmax_curves.png"))
    _plot_distributions(pat, str(results / "exp1_eigenvalue_distributions.png"))
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
