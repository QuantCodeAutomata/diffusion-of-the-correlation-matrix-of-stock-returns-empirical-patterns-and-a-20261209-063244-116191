"""Daily weights of the K = 23 market-neutral factor portfolios from stock characteristics (paper Section 2.1).

Each factor a has weights omega_ai(t) = z_ai(t) / sigma_i(t), where z_ai(t) is the winsorised cross-sectional
z-score of a stock characteristic (or a demeaned sector indicator), centred over the stocks that carry it, and
sigma_i(t) the daily volatility of stock i. Centring of z makes the factor neutral to a market mode that loads
equally on normalised returns. All inputs are lagged by one trading day: weights of day t use information up to
the close of day t-1.
"""

import numpy as np
import pandas as pd

from src import config as cfg

FACTOR_NAMES = [
    "dividend_yield", "capitalisation", "volume_to_capitalisation", "short_term_reversal", "momentum", "beta",
    "leverage", "sales_to_price", "book_to_price", "cash_to_price", "price_to_earnings", "growth_of_earnings",
    "eurusd_sensitivity", "rate_sensitivity", "energy", "finance", "information_technology", "utilities",
    "consumer", "industry", "pharmacy", "discretionary_vs_staples", "real_estate",
]
assert len(FACTOR_NAMES) == cfg.K_FACTORS

# SIC ranges (inclusive) per sector factor; not specified in the paper
SECTOR_SIC = {
    "energy": [(1200, 1399), (2900, 2999), (5170, 5172)],
    "finance": [(6000, 6499), (6700, 6797), (6799, 6799)],
    "information_technology": [(3570, 3579), (3600, 3699), (3670, 3679), (7370, 7379), (4810, 4899), (3820, 3829)],
    "utilities": [(4900, 4991)],
    "consumer": [(2000, 2199), (2300, 2399), (2840, 2844), (3711, 3711), (5200, 5999), (7000, 7099), (7800, 7999)],
    "industry": [(1500, 1799), (2600, 2699), (3400, 3569), (3580, 3599), (3720, 3799), (4000, 4799)],
    "pharmacy": [(2830, 2836), (3841, 3845), (8000, 8099)],
    "real_estate": [(6500, 6553), (6798, 6798)],
}
STAPLES_SIC = [(2000, 2199), (2840, 2844), (5400, 5499), (5912, 5912)]
DISCRETIONARY_SIC = [(2300, 2399), (3711, 3711), (5200, 5399), (5500, 5999), (7000, 7099), (7800, 7999)]


def _in_ranges(sic: pd.Series, ranges: list[tuple[int, int]]) -> pd.Series:
    code = pd.to_numeric(sic, errors="coerce")
    mask = pd.Series(False, index=sic.index)
    for lo, hi in ranges:
        mask |= (code >= lo) & (code <= hi)
    return mask & code.notna()


def sector_indicators(sic: pd.Series, tickers: list[str]) -> pd.DataFrame:
    """Sector characteristics (tickers x sector); stocks without an SIC code are NaN (not held)."""
    sic = sic.reindex(tickers)
    known = sic.notna()
    out = {name: _in_ranges(sic, ranges).astype(float).where(known) for name, ranges in SECTOR_SIC.items()}
    out["discretionary_vs_staples"] = (_in_ranges(sic, DISCRETIONARY_SIC).astype(float)
                                       - _in_ranges(sic, STAPLES_SIC).astype(float)).where(known)
    return pd.DataFrame(out, index=tickers)


def point_in_time(fund: pd.DataFrame, column: str, days: pd.DatetimeIndex, tickers: list[str], ttm: bool) -> pd.DataFrame:
    """Value of a fundamentals column per day and ticker known at the start of the day.

    A quarter becomes known ``FUNDAMENTALS_LAG_DAYS`` calendar days after its period end. With ``ttm`` the sum of the
    last four quarters is used (needs four consecutive reported quarters).
    """
    df = fund.reset_index().rename(columns={"index": "period_end"})
    if "period_end" not in df:
        df = df.rename(columns={df.columns[0]: "period_end"})
    df = df.sort_values(["ticker", "period_end"])
    vals = df[column].astype(float)
    if ttm:
        vals = vals.groupby(df["ticker"]).transform(lambda s: s.rolling(4, min_periods=4).sum())
    df = df.assign(value=vals, known=df["period_end"] + pd.Timedelta(days=cfg.FUNDAMENTALS_LAG_DAYS))
    wide = df.pivot_table(index="known", columns="ticker", values="value", aggfunc="last")
    wide = wide.reindex(wide.index.union(days)).sort_index().ffill().reindex(days)
    return wide.reindex(columns=tickers)


def rolling_beta(ret: pd.DataFrame, factor: pd.Series, window: int) -> pd.DataFrame:
    """Rolling regression slope of each stock's daily return on a factor series (ordinary least squares)."""
    f = factor.reindex(ret.index)
    mp = max(window // 2, 20)
    ef = f.rolling(window, min_periods=mp).mean()
    vf = (f ** 2).rolling(window, min_periods=mp).mean() - ef ** 2
    er = ret.rolling(window, min_periods=mp).mean()
    erf = ret.mul(f, axis=0).rolling(window, min_periods=mp).mean()
    return (erf - er.mul(ef, axis=0)).div(vf, axis=0)


def winsorised_zscores(x: np.ndarray, min_stocks: int) -> np.ndarray:
    """Cross-sectional z-score clipped at +-3 and centred over the valid stocks; NaN -> 0 (not held).

    x has shape (n_days, N). A day with fewer than ``min_stocks`` valid stocks gives a zero row (empty factor).
    """
    valid = np.isfinite(x)
    cnt = valid.sum(axis=1)
    xv = np.where(valid, x, 0.0)
    mean = xv.sum(axis=1) / np.maximum(cnt, 1)
    var = (np.where(valid, x - mean[:, None], 0.0) ** 2).sum(axis=1) / np.maximum(cnt - 1, 1)
    z = np.clip((x - mean[:, None]) / np.sqrt(np.maximum(var, 1e-24))[:, None], -3.0, 3.0)
    z = np.where(valid, z, 0.0)
    z = np.where(valid, z - z.sum(axis=1)[:, None] / np.maximum(cnt, 1)[:, None], 0.0)
    z[cnt < min_stocks] = 0.0
    return z


def centred_indicator(ind: np.ndarray, min_stocks: int) -> np.ndarray:
    """Sector indicator (n_days, N) minus its mean over the valid stocks; NaN -> 0; empty if fewer than min_stocks."""
    valid = np.isfinite(ind)
    cnt = valid.sum(axis=1)
    mean = np.where(valid, ind, 0.0).sum(axis=1) / np.maximum(cnt, 1)
    z = np.where(valid, ind - mean[:, None], 0.0)
    z[cnt < min_stocks] = 0.0
    return z


def characteristics(close: pd.DataFrame, volume: pd.DataFrame, fund: pd.DataFrame, eurusd: pd.Series,
                    ust10y: pd.Series) -> dict[str, pd.DataFrame]:
    """Daily characteristics (days x tickers) for the non-sector factors, known at the close of the day."""
    days, tickers = close.index, list(close.columns)
    ret = close.pct_change(fill_method=None)
    shares = point_in_time(fund, "income_basic_shares_outstanding", days, tickers, ttm=False)
    mcap = close * shares
    safe_mcap = mcap.where(mcap > 0)
    pit = lambda col, ttm=False: point_in_time(fund, col, days, tickers, ttm)  # noqa: E731
    market = ret.mean(axis=1)
    ni = pit("income_net_income_loss_attributable_common_shareholders", True)
    ni_prev = ni.shift(cfg.FUNDAMENTALS_LAG_DAYS * 0 + 252)
    return {
        "dividend_yield": (-pit("cashflow_dividends", True)) / safe_mcap,
        "capitalisation": np.log(safe_mcap),
        "volume_to_capitalisation": (close * volume).rolling(cfg.TURNOVER_WINDOW, min_periods=cfg.TURNOVER_WINDOW).mean() / safe_mcap,
        "short_term_reversal": -close.pct_change(cfg.REVERSAL_WINDOW, fill_method=None),
        "momentum": close.shift(cfg.MOMENTUM_WINDOW[1]) / close.shift(cfg.MOMENTUM_WINDOW[0]) - 1.0,
        "beta": rolling_beta(ret, market, cfg.BETA_WINDOW),
        "leverage": pit("balance_total_liabilities") / pit("balance_total_assets").where(lambda d: d > 0),
        "sales_to_price": pit("income_revenue", True) / safe_mcap,
        "book_to_price": pit("balance_total_equity_attributable_to_parent") / safe_mcap,
        "cash_to_price": pit("balance_cash_and_equivalents") / safe_mcap,
        "price_to_earnings": ni / safe_mcap,
        "growth_of_earnings": (ni - ni_prev) / safe_mcap,
        "eurusd_sensitivity": rolling_beta(ret, eurusd.reindex(days).ffill().pct_change(fill_method=None), cfg.BETA_WINDOW),
        "rate_sensitivity": rolling_beta(ret, ust10y.reindex(days).ffill().diff(), cfg.BETA_WINDOW),
    }


def factor_weights(close: pd.DataFrame, volume: pd.DataFrame, fund: pd.DataFrame, sic: pd.Series,
                   eurusd: pd.Series, ust10y: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Weights omega_ai(t) of shape (n_days, K, N): row t is built from information up to day t-1 and used on day t."""
    days, tickers = close.index, list(close.columns)
    chars = characteristics(close, volume, fund, eurusd, ust10y)
    sectors = sector_indicators(sic, tickers)
    vol = close.pct_change(fill_method=None).rolling(cfg.VOL_WINDOW, min_periods=cfg.VOL_WINDOW // 2).std()
    inv_vol = (1.0 / vol.where(vol > 0)).shift(1).to_numpy()
    tradable = np.isfinite(close.shift(1).to_numpy())
    W = np.zeros((len(days), cfg.K_FACTORS, len(tickers)))
    for a, name in enumerate(FACTOR_NAMES):
        if name in chars:
            z = winsorised_zscores(chars[name].shift(1).to_numpy(), cfg.MIN_STOCKS_PER_FACTOR)
        else:
            ind = np.broadcast_to(sectors[name].to_numpy(), (len(days), len(tickers))).astype(float)
            ind = np.where(tradable, ind, np.nan)
            z = centred_indicator(ind, cfg.MIN_STOCKS_PER_FACTOR)
        w = np.where(np.isfinite(inv_vol), z * np.nan_to_num(inv_vol), 0.0)
        W[:, a, :] = w
    return W, FACTOR_NAMES
