"""Fetches the stock universe, daily OHLCV history and fundamentals.

Strategy:
  1. Build a universe: watchlist -> full NSE list -> index constituents ->
     small hardcoded list, stopping at the first that yields symbols.
  2. Pull daily OHLCV per symbol via yfinance (settings.HISTORY_DAYS).
  3. Reduce each symbol's history to one snapshot row (see _snapshot).

Network calls are defensive: any single symbol failure is logged and skipped,
so a partial outage never aborts the whole scan.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from io import StringIO

import pandas as pd
import requests

from config import settings
from src.utils.logger import log
from src.utils import indicators

_FALLBACK_UNIVERSE = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "ITC",
    "BHARTIARTL", "LT", "AXISBANK", "KOTAKBANK", "HINDUNILVR", "BAJFINANCE",
    "MARUTI", "SUNPHARMA", "TITAN", "IRCTC", "SWIGGY", "DEVYANI", "BSOFT",
]

_MIN_BARS = 20  # fewer daily bars than this and the symbol is skipped

_CONFLUENCE_FIELDS = (
    "confluence_score", "conf_trend", "conf_momentum", "conf_overlap", "conf_volume",
    "indicators_computed",
)


def load_watchlist() -> list[str] | None:
    """Read an optional custom watchlist (one symbol per line, # = comment)."""
    path = settings.WATCHLIST_FILE
    if not path.exists():
        return None
    symbols = []
    for line in path.read_text().splitlines():
        line = line.strip().upper()
        if line and not line.startswith("#"):
            symbols.append(line)
    log.info(f"Loaded {len(symbols)} symbols from watchlist")
    return symbols or None


def _index_universe() -> list[str] | None:
    """Try to pull index constituents via nsepython."""
    try:
        # nsepython APIs vary across versions; keep this best-effort.
        from nsepython import nsefetch
        idx = settings.NIFTY_INDEX.replace(" ", "%20")
        url = f"https://www.nseindia.com/api/equity-stockIndices?index={idx}"
        data = nsefetch(url)
        syms = [row["symbol"] for row in data.get("data", []) if row.get("symbol")]
        syms = [s for s in syms if s != settings.NIFTY_INDEX]
        if syms:
            log.info(f"Fetched {len(syms)} constituents from {settings.NIFTY_INDEX}")
            return syms
    except Exception as e:  # noqa: BLE001
        log.warning(f"nsepython universe fetch failed ({e}); using fallback")
    return None


_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.nseindia.com/",
    "Accept": "text/csv,application/csv,*/*",
}

_NSE_EQUITY_LIST_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]


def _full_nse_universe() -> list[str] | None:
    """Pull the complete list of NSE-listed equities (EQ series) from NSE's
    public archive CSV. This is the 'total NSE' universe rather than a
    single index's constituents. Best-effort: returns None on any failure
    so callers can fall back to a narrower, more reliable universe.
    """
    try:
        session = requests.Session()
        session.headers.update(_NSE_HEADERS)
        session.get("https://www.nseindia.com/", timeout=settings.REQUEST_TIMEOUT)
        for url in _NSE_EQUITY_LIST_URLS:
            try:
                resp = session.get(url, timeout=settings.REQUEST_TIMEOUT)
                if resp.status_code == 200 and len(resp.content) > 5000:
                    df = pd.read_csv(StringIO(resp.text))
                    df.columns = [c.strip() for c in df.columns]
                    if "SERIES" in df.columns:
                        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
                    syms = df["SYMBOL"].dropna().astype(str).str.strip().tolist()
                    if syms:
                        log.info(f"Fetched {len(syms)} EQ symbols from full NSE equity list ({url})")
                        return syms
            except Exception as e:  # noqa: BLE001
                log.warning(f"Full NSE list fetch failed for {url}: {e}")
    except Exception as e:  # noqa: BLE001
        log.warning(f"Full NSE universe fetch failed ({e}); falling back")
    return None


def get_universe() -> list[str]:
    watchlist = load_watchlist()
    if watchlist:
        return watchlist
    if settings.UNIVERSE_MODE == "FULL_NSE":
        full = _full_nse_universe()
        if full:
            return full
    idx = _index_universe()
    if idx:
        return idx
    log.warning("Falling back to the small hardcoded universe list")
    return _FALLBACK_UNIVERSE


_FUNDAMENTAL_FIELDS = {
    "sector": "sector",
    "industry": "industry",
    "marketCap": "market_cap",
    "trailingPE": "pe_ratio",
    "returnOnEquity": "roe",
    "debtToEquity": "debt_to_equity",
    "earningsGrowth": "earnings_growth",
    "profitMargins": "profit_margin",
}


def _fetch_fundamentals_one(symbol: str) -> dict:
    """Best-effort fundamental snapshot for one symbol (sector, P/E, ROE, etc.)."""
    import yfinance as yf

    row = {"symbol": symbol}
    try:
        ticker = f"{symbol}{settings.YF_SUFFIX}"
        info = yf.Ticker(ticker).get_info()
        for src, dst in _FUNDAMENTAL_FIELDS.items():
            row[dst] = info.get(src)
    except Exception as e:  # noqa: BLE001
        log.debug(f"{symbol}: fundamentals error {e}")
    return row


def fetch_fundamentals(symbols: list[str]) -> pd.DataFrame:
    """Enrich a short candidate list with fundamental data.

    Deliberately NOT run across the full universe (fundamentals lookups are
    slow, one HTTP round-trip per symbol) — callers should pass only the
    top-ranked technical candidates.
    """
    symbols = list(dict.fromkeys(symbols))  # de-dupe, keep order
    if not symbols:
        return pd.DataFrame(columns=["symbol"])
    log.info(f"Fetching fundamentals for {len(symbols)} candidates")
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, settings.MAX_WORKERS)) as pool:
        futures = {pool.submit(_fetch_fundamentals_one, s): s for s in symbols}
        for fut in as_completed(futures):
            rows.append(fut.result())
    return pd.DataFrame(rows)


def _daily_history(ticker: str) -> pd.DataFrame:
    """Unadjusted daily bars. Raises whatever yfinance raises."""
    import yfinance as yf

    return yf.Ticker(ticker).history(
        period=f"{settings.HISTORY_DAYS}d", interval="1d", auto_adjust=False
    )


def _lookback_return(close: pd.Series) -> float:
    """% return over settings.RS_LOOKBACK trading days."""
    return float((close.iloc[-1] / close.iloc[-(settings.RS_LOOKBACK + 1)] - 1) * 100)


@lru_cache(maxsize=1)
def _nifty_lookback_return() -> float:
    """Nifty 50 return over the lookback; 0.0 if unavailable.

    Cached for the life of the process: computed once per scan run.
    """
    try:
        idx_df = _daily_history("^NSEI")
    except Exception as e:  # noqa: BLE001
        log.debug(f"Nifty index history error {e}")
        return 0.0

    if idx_df is None or len(idx_df) < settings.RS_LOOKBACK + 1:
        return 0.0
    try:
        return _lookback_return(idx_df["Close"])
    except (IndexError, ZeroDivisionError):
        return 0.0


def _load_bars(symbol: str) -> pd.DataFrame | None:
    """Clean daily bars for one symbol, or None if unusable."""
    try:
        df = _daily_history(f"{symbol}{settings.YF_SUFFIX}")
    except Exception as e:  # noqa: BLE001
        log.debug(f"{symbol}: history error {e}")
        return None

    if df is None or df.empty or len(df) < _MIN_BARS:
        log.debug(f"{symbol}: insufficient history")
        return None

    df = df.rename(columns=str.title).dropna(subset=["Close", "Volume"])
    if len(df) < _MIN_BARS:
        log.debug(f"{symbol}: insufficient history after dropping NaN rows")
        return None
    return df


def _last(series: pd.Series, ndigits: int) -> float | None:
    """Latest value rounded, or None when it is NaN."""
    value = series.iloc[-1]
    return round(float(value), ndigits) if pd.notna(value) else None


def _scored_indicators(df: pd.DataFrame) -> dict:
    """Indicators that feed the breakout gates and the score."""
    close = df["Close"]
    ema50 = indicators.ema(close, settings.EMA_MID).iloc[-1]
    ema200 = indicators.ema(close, settings.EMA_SLOW).iloc[-1]
    _, _, macd_hist = indicators.macd(
        close, settings.MACD_FAST, settings.MACD_SLOW, settings.MACD_SIGNAL_PERIOD
    )
    adx = indicators.adx(df["High"], df["Low"], close, settings.ADX_PERIOD)
    return {
        "ema20": round(float(indicators.ema(close, settings.EMA_FAST).iloc[-1]), 2),
        "ema50": round(float(ema50), 2),
        # Too little history for a 200 EMA: reuse the 50 EMA.
        "ema200": round(float(ema200 if pd.notna(ema200) else ema50), 2),
        "macd_hist": round(float(macd_hist.iloc[-1]), 3),
        "adx": round(float(adx.iloc[-1]), 1),
    }


def _informational_indicators(df: pd.DataFrame) -> dict:
    """Report-only context columns: never used for scoring or classification."""
    high, low, close = df["High"], df["Low"], df["Close"]
    last = close.iloc[-1]

    upper, _, lower = indicators.bbands(close, settings.BBANDS_PERIOD, settings.BBANDS_STD)
    bb_width = float(upper.iloc[-1] - lower.iloc[-1])
    atr = indicators.atr(high, low, close, settings.ATR_PERIOD).iloc[-1]
    stoch_k, _ = indicators.stochastic(high, low, close)
    vwap = indicators.vwap(high, low, close, df["Volume"]).iloc[-1]
    _, st_dir = indicators.supertrend(
        high, low, close, settings.SUPERTREND_PERIOD, settings.SUPERTREND_MULTIPLIER
    )
    direction = st_dir.iloc[-1]

    return {
        "bb_percent": round(float((last - lower.iloc[-1]) / bb_width), 3) if bb_width > 0 else None,
        "atr_pct": round(float(atr / last * 100), 2) if last and pd.notna(atr) else None,
        "stoch_k": _last(stoch_k, 1),
        "vwap_dist_pct": round((last - vwap) / vwap * 100, 2) if pd.notna(vwap) and vwap else None,
        "supertrend_dir": ("Up" if direction > 0 else "Down") if pd.notna(direction) else None,
    }


def _confluence(symbol: str, df: pd.DataFrame, turnover_cr: float) -> dict:
    """Full-catalogue consensus, or all-None fields when skipped or failed.

    This is the expensive step of the scan, so it is skipped for symbols that
    breakout_engine.screen() would discard anyway: the condition mirrors its
    price/liquidity filter. A failure never drops the symbol; the scorer treats
    a missing confluence_score as neutral.
    """
    conf: dict = {}
    eligible = (
        df["Close"].iloc[-1] >= settings.MIN_PRICE and turnover_cr >= settings.MIN_TURNOVER_CR
    )
    if settings.USE_ALL_INDICATORS and eligible:
        try:
            conf = indicators.confluence_signals(df)
        except Exception as exc:  # noqa: BLE001
            log.debug(f"{symbol}: confluence unavailable ({exc})")
    return {key: conf.get(key) for key in _CONFLUENCE_FIELDS}


def _relative_strength(close: pd.Series) -> float | None:
    """Stock return minus Nifty return over the lookback, in % points."""
    if len(close) <= settings.RS_LOOKBACK:
        return None
    try:
        return round(_lookback_return(close) - _nifty_lookback_return(), 2)
    except (IndexError, ZeroDivisionError):
        return None


def _snapshot(symbol: str, df: pd.DataFrame) -> dict:
    """Reduce one symbol's bars to the row the rest of the pipeline works on."""
    close, volume = df["Close"], df["Volume"]
    last = close.iloc[-1]
    # Breakout level = highest close over the lookback window, excluding today.
    lookback = df.iloc[-(settings.BREAKOUT_LOOKBACK + 1):-1]
    turnover_cr = float(last * volume.iloc[-1]) / 1e7  # rupees crore

    return {
        "symbol": symbol,
        "close": round(float(last), 2),
        "prev_close": round(float(close.iloc[-2]), 2),
        "breakout_level": round(float(lookback["Close"].max()), 2),
        "rsi": round(float(indicators.rsi(close, settings.RSI_PERIOD).iloc[-1]), 1),
        "volume_x": indicators.volume_multiple(volume, settings.VOLUME_AVG_WINDOW),
        "turnover_cr": round(turnover_cr, 1),
        "high_60d": round(float(lookback["High"].max()), 2),
        **_scored_indicators(df),
        **_informational_indicators(df),
        **_confluence(symbol, df, turnover_cr),
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "rel_strength": _relative_strength(close),
    }


def _fetch_one(symbol: str) -> dict | None:
    """Fetch one symbol and return its snapshot row, or None if unusable."""
    df = _load_bars(symbol)
    return None if df is None else _snapshot(symbol, df)


def fetch_market_data(symbols: list[str] | None = None) -> pd.DataFrame:
    """Return a DataFrame of per-symbol snapshot rows."""
    symbols = symbols or get_universe()
    log.info(f"Fetching data for {len(symbols)} symbols "
             f"(max_workers={settings.MAX_WORKERS})")

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=settings.MAX_WORKERS) as pool:
        futures = {pool.submit(_fetch_one, s): s for s in symbols}
        for fut in as_completed(futures):
            row = fut.result()
            if row:
                rows.append(row)

    df = pd.DataFrame(rows)
    log.info(f"Got usable data for {len(df)}/{len(symbols)} symbols")
    return df
