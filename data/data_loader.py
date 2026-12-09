"""Market-data loading: point-in-time liquid universe (Massive REST) and five-minute bars (QuantX Dataloader)."""

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
RETRY_STATUSES = {429, 503, 504}
MAX_PARALLEL = 6  # concurrent Dataloader requests
CACHE_DIR = Path(os.environ.get("QCA_CACHE_DIR", "/tmp/qca_cache"))  # outside the repository
SESSION_OPEN = "09:30"  # regular session, America/New_York
SESSION_CLOSE = "15:55"  # start of the last five-minute bar
BARS_PER_DAY = 78  # five-minute slots between 09:30 and 16:00


class DataloaderError(RuntimeError):
    """A failed market-data request or a load in which no ticker succeeded."""


def _keys() -> tuple[str, str]:
    load_dotenv()
    dl, ms = os.environ.get("DATALOADER_API_KEY"), os.environ.get("MASSIVE_API_KEY")
    if not dl or not ms:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return dl, ms


def _request(method: str, route: str, body: dict | None = None) -> dict:
    dl, ms = _keys()
    headers = {"Authorization": f"Bearer {dl}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = ms
    response = None
    for attempt in range(4):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        try:
            response = requests.request(method, API_ROOT + route, json=body, headers=headers, timeout=(30, 900))
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if attempt == 3:
                raise DataloaderError(f"{route}: connection failed after retries")
            time.sleep(5 * 2**attempt)
            continue
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(f"{route}: HTTP {response.status_code} {error.get('code', '')}: {error.get('error', '')}")
    return response.json()


def _massive_get(path: str, params: dict | None = None) -> dict:
    _, ms = _keys()
    for attempt in range(4):
        response = requests.get(MASSIVE_ROOT + path, params=params, headers={"Authorization": f"Bearer {ms}"}, timeout=120)
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        raise DataloaderError(f"massive {path}: HTTP {response.status_code}")
    return response.json()


def _massive_paged(path: str, params: dict) -> list[dict]:
    """All pages of a Massive list endpoint (follows next_url until absent)."""
    _, ms = _keys()
    out: list[dict] = []
    payload = _massive_get(path, params)
    seen: set[str] = set()
    while True:
        out.extend(payload.get("results", []))
        nxt = payload.get("next_url")
        if not nxt or nxt in seen:
            return out
        seen.add(nxt)
        response = requests.get(nxt, headers={"Authorization": f"Bearer {ms}"}, timeout=120)
        if response.status_code != 200:
            raise DataloaderError(f"massive next_url: HTTP {response.status_code}")
        payload = response.json()


def liquid_universe(as_of: str, n: int, n_days: int = 20) -> pd.DataFrame:
    """The ``n`` most liquid US common stocks as of ``as_of``.

    Liquidity is the mean daily dollar volume (volume x vwap, split-unadjusted as traded) over the
    ``n_days`` trading days before ``as_of``; the candidate set is the Massive reference list of common
    stocks (type CS) listed on ``as_of``, delisted names included.
    """
    ref = _massive_paged("/v3/reference/tickers", {"market": "stocks", "type": "CS", "date": as_of, "limit": 1000})
    common = {r["ticker"] for r in ref}
    if not common:
        raise DataloaderError("empty reference universe")
    days = pd.bdate_range(end=pd.Timestamp(as_of) - pd.Timedelta(days=1), periods=n_days + 8)
    frames = []
    for day in days[::-1]:
        if len(frames) == n_days:
            break
        payload = _massive_get(f"/v2/aggs/grouped/locale/us/market/stocks/{day:%Y-%m-%d}", {"adjusted": "false"})
        if payload.get("resultsCount", 0) == 0:  # market holiday
            continue
        df = pd.DataFrame(payload["results"])[["T", "v", "vw"]]
        df["dollar_volume"] = df["v"] * df["vw"]
        frames.append(df.set_index("T")["dollar_volume"])
    if len(frames) < n_days:
        raise DataloaderError(f"only {len(frames)} liquidity days found")
    mean_dv = pd.concat(frames, axis=1).fillna(0.0).mean(axis=1)
    mean_dv = mean_dv[mean_dv.index.isin(common)].sort_values(ascending=False)
    names = {r["ticker"]: r.get("name", "") for r in ref}
    top = mean_dv.head(n)
    return pd.DataFrame({"ticker": top.index, "mean_dollar_volume": top.values, "name": [names[t] for t in top.index]})


def _tidy_session(wide: pd.DataFrame, ticker: str, alias: str, intraday: bool = True) -> pd.DataFrame:
    """Close and volume of regular-session bars (daily bars when ``intraday`` is False), indexed by naive New York time."""
    cols = {}
    for field in ("close", "volume"):
        for name in (f"{ticker}_{field}", f"{alias}_{field}", field):
            if name in wide.columns:
                cols[name] = field
                break
        else:
            raise DataloaderError(f"{ticker}: no {field} column in the answer")
    stamps = pd.to_datetime(wide["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    bars = wide[list(cols)].rename(columns=cols)
    bars.index = stamps
    bars = bars.dropna(subset=["close"])
    if intraday:
        bars = bars.between_time(SESSION_OPEN, SESSION_CLOSE)
    return bars.sort_index()[~bars.index.duplicated()].astype({"close": "float64", "volume": "float64"})


def _fetch_chunk(ticker: str, start: str, end: str, identity_date: str, timeframe: str = "5m") -> tuple[pd.DataFrame, dict]:
    body = {
        "tickers": [ticker], "timeframe": timeframe, "start_date": start, "end_date": end,
        "source": "massive", "adjust_dividends": True, "identity_date": identity_date,
    }
    answer = _request("POST", "/fetch-ohlcvs", body)
    result = answer["result"]
    details = (result.get("ticker_details") or [{}])[0]
    if details.get("error"):
        raise DataloaderError(f"{ticker}: {details['error']}")
    if result.get("data_stored"):
        export = _request("POST", "/save-dataframe", {
            "result_id": result["result_id"], "ticker": ticker, "dataset_name": "ohlcv", "timeframe": timeframe,
            "start_date": start, "end_date": end, "file_format": "csv", "data_kind": "ohlcv",
        })
        link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
        csv = requests.get(link["result"]["url"], timeout=600)  # signed link: no credentials, never logged
        csv.raise_for_status()
        wide = pd.read_csv(io.BytesIO(csv.content))
    else:
        wide = pd.DataFrame(result["ohlcv_df"]["rows"])
    if wide.empty:
        return pd.DataFrame(columns=["close", "volume"]), details
    return _tidy_session(wide, ticker, details.get("alias") or ticker.lower(), timeframe != "1d"), details


def _chunk_path(ticker: str, year: int, identity_date: str) -> Path:
    return CACHE_DIR / f"{ticker.replace(':', '_')}_{year}_{identity_date}.pkl"


def _load_chunk(args: tuple[str, int, str, str, str]) -> tuple[str, int, dict]:
    ticker, year, start, end, identity_date = args
    path = _chunk_path(ticker, year, identity_date)
    if path.exists():
        return ticker, year, {"cached": True}
    try:
        bars, details = _fetch_chunk(ticker, start, end, identity_date)
    except DataloaderError as exc:
        return ticker, year, {"error": str(exc)}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_pickle(path)
    return ticker, year, {"rows": len(bars), "data_source": details.get("data_source"), "warnings": details.get("warnings")}


def load_intraday(tickers: list[str], start: str, end: str, identity_date: str) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Regular-session five-minute close/volume bars per ticker, dividend-adjusted.

    Requests are split by ticker and calendar year and cached outside the repository. Returns the
    bars per ticker (columns close, volume; index = naive New York timestamp) and a per-chunk log
    of row counts, data sources, warnings and errors.
    """
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    jobs = []
    for t in tickers:
        for y in years:
            s, e = max(pd.Timestamp(start), pd.Timestamp(f"{y}-01-01")), min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31"))
            jobs.append((t, y, f"{s:%Y-%m-%d}", f"{e:%Y-%m-%d}", identity_date))
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        log = [{"ticker": t, "year": y, **info} for t, y, info in pool.map(_load_chunk, jobs)]
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        parts = [pd.read_pickle(_chunk_path(t, y, identity_date)) for y in years if _chunk_path(t, y, identity_date).exists()]
        parts = [p for p in parts if len(p)]
        if parts:
            out[t] = pd.concat(parts).sort_index()
    if not out:
        raise DataloaderError("no ticker loaded")
    return out, log


def to_return_panel(bars: dict[str, pd.DataFrame]) -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    """Five-minute log returns within each day on the common slot grid.

    Returns (R, days, tickers) with R of shape (n_days, BARS_PER_DAY - 1, n_stocks). A missing bar
    carries the previous close of the same day (zero return); the first bar of a day has no return
    (overnight changes are not used). Days on which a stock has no bar at all are NaN for that stock.
    """
    tickers = list(bars)
    closes = pd.concat({t: b["close"] for t, b in bars.items()}, axis=1)
    days = pd.DatetimeIndex(sorted(set(closes.index.normalize())))
    slots = pd.timedelta_range("9h30min", periods=BARS_PER_DAY, freq="5min")
    full_index = pd.DatetimeIndex([d + s for d in days for s in slots])
    grid = closes.reindex(full_index)
    arr = grid.to_numpy().reshape(len(days), BARS_PER_DAY, len(tickers))
    arr = pd.DataFrame(arr.reshape(-1, len(tickers))).groupby(np.repeat(np.arange(len(days)), BARS_PER_DAY)).ffill().to_numpy()
    arr = arr.reshape(len(days), BARS_PER_DAY, len(tickers))
    returns = np.diff(np.log(arr), axis=1)
    return returns, days, tickers


def load_daily(tickers: list[str], start: str, end: str, identity_date: str) -> dict[str, pd.DataFrame]:
    """Daily dividend-adjusted close and volume per ticker (index = naive New York date).

    Forex symbols (prefix ``C:``) are loaded as given. Requests are cached per ticker outside the repository.
    """
    def one(ticker: str) -> tuple[str, pd.DataFrame | None]:
        path = CACHE_DIR / f"daily_{ticker.replace(':', '_')}_{start}_{end}_{identity_date}.pkl"
        if path.exists():
            return ticker, pd.read_pickle(path)
        try:
            bars, _ = _fetch_chunk(ticker, start, end, identity_date, "1d")
        except DataloaderError:
            return ticker, None
        bars.index = bars.index.normalize()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        bars.to_pickle(path)
        return ticker, bars

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        out = {t: b for t, b in pool.map(one, tickers) if b is not None and len(b)}
    if not out:
        raise DataloaderError("no daily series loaded")
    return out


def load_treasury_10y(start: str, end: str) -> pd.Series:
    """Daily ten-year US Treasury yield (percent) from Massive."""
    rows = _massive_paged("/fed/v1/treasury-yields", {"date.gte": start, "date.lte": end, "limit": 5000, "sort": "date.asc"})
    df = pd.DataFrame(rows)
    if df.empty or "yield_10_year" not in df:
        raise DataloaderError("empty treasury yield response")
    return df.set_index(pd.to_datetime(df["date"]))["yield_10_year"].astype(float)


def load_sic_codes(tickers: list[str], as_of: str) -> pd.Series:
    """SIC code of each ticker from the Massive reference data as of ``as_of`` (missing -> absent)."""
    def one(ticker: str) -> tuple[str, str | None]:
        try:
            res = _massive_get(f"/v3/reference/tickers/{ticker}", {"date": as_of}).get("results", {})
        except DataloaderError:
            return ticker, None
        return ticker, res.get("sic_code")

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        pairs = list(pool.map(one, tickers))
    return pd.Series({t: c for t, c in pairs if c is not None}, dtype="object")


FUNDAMENTAL_ENDPOINTS = {
    "income": "/stocks/financials/v1/income-statements",
    "balance": "/stocks/financials/v1/balance-sheets",
    "cashflow": "/stocks/financials/v1/cash-flow-statements",
}


def load_fundamentals(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Quarterly income, balance-sheet and cash-flow items from Massive, one row per ticker and period end.

    Columns are prefixed by statement (``income_``, ``balance_``, ``cashflow_``); ``period_end`` is the
    index level with ``ticker``. Results are cached per ticker outside the repository.
    """
    def one(ticker: str) -> pd.DataFrame:
        path = CACHE_DIR / f"fund_{ticker.replace(':', '_')}_{start}_{end}.pkl"
        if path.exists():
            return pd.read_pickle(path)
        parts = []
        for name, route in FUNDAMENTAL_ENDPOINTS.items():
            rows = _massive_paged(route, {"tickers": ticker, "timeframe": "quarterly", "period_end.gte": start,
                                          "period_end.lte": end, "limit": 100, "sort": "period_end.asc"})
            df = pd.DataFrame(rows)
            if df.empty:
                continue
            df = df.drop(columns=[c for c in ("tickers", "cik", "filing_date", "timeframe", "fiscal_year", "fiscal_quarter") if c in df])
            df = df.drop_duplicates("period_end", keep="last").set_index("period_end")
            parts.append(df.add_prefix(f"{name}_"))
        out = pd.concat(parts, axis=1) if parts else pd.DataFrame()
        if len(out):
            out.index = pd.to_datetime(out.index)
            out.insert(0, "ticker", ticker)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        out.to_pickle(path)
        return out

    with ThreadPoolExecutor(4) as pool:
        frames = [f for f in pool.map(one, tickers) if len(f)]
    if not frames:
        raise DataloaderError("no fundamentals loaded")
    return pd.concat(frames)
