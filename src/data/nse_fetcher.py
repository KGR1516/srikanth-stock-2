"""Fetches the stock universe and 60-day OHLCV history.

Strategy:
  1. Build a universe (watchlist file → nsepython index constituents → fallback list).
  2. Pull daily OHLCV per symbol via yfinance.
  3. Compute derived fields (RSI, volume multiple, turnover).

Network calls are defensive: any single symbol failure is logged and skipped,
so a partial outage never aborts the whole scan.
"""
from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from io import StringIO

from config import settings
from src.utils.logger import log
from src.data import figures
from src.factors import technical
from src.utils import indicators, session

_FALLBACK_UNIVERSE = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "ITC",
    "BHARTIARTL", "LT", "AXISBANK", "KOTAKBANK", "HINDUNILVR", "BAJFINANCE",
    "MARUTI", "SUNPHARMA", "TITAN", "IRCTC", "SWIGGY", "DEVYANI", "BSOFT",
]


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
        from nsepython import nse_get_index_list, nse_get_index_quote  # noqa
        # nsepython APIs vary across versions; keep this best-effort.
        from nsepython import nsefetch  # noqa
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


def fetch_fundamentals(prices: pd.Series) -> pd.DataFrame:
    """Checked company figures for a short candidate list (symbol -> latest close).

    Deliberately NOT run across the full universe: Yahoo refuses service after too
    many requests, so callers should pass only the top-ranked technical candidates.
    """
    table = figures.table(prices[~prices.index.duplicated()])
    if not table.empty:
        complete = table["figures_check"].eq("Complete").sum()
        absent = table["figures_check"].eq("No figures from Yahoo").sum()
        log.info(f"Company figures: {complete} complete, {len(table) - complete - absent} partly missing "
                 f"or flagged, {absent} not available, of {len(table)}")
    return table


class NoAnswer(Exception):
    """Yahoo gave no prices. This happens when it is busy, so asking again can help."""


def _history(ticker: str) -> pd.DataFrame:
    """Daily bars of one ticker; raises NoAnswer when Yahoo returns nothing."""
    import yfinance as yf

    try:
        df = yf.Ticker(ticker).history(
            period=f"{settings.HISTORY_DAYS}d", interval="1d", auto_adjust=False
        )
    except Exception as e:  # noqa: BLE001
        raise NoAnswer(type(e).__name__) from e
    if df is None or df.empty:
        raise NoAnswer("empty answer")
    return df


@lru_cache(maxsize=1)
def _nifty_lookback_return() -> float | None:
    """% return of the Nifty 50 index over settings.RS_LOOKBACK trading days.

    None when it can't be downloaded, which scores relative strength as neutral.
    Cached for the life of the process — computed once per scan run.
    """
    lb = settings.RS_LOOKBACK
    for attempt in range(4):
        try:
            closes = _history("^NSEI")["Close"].dropna()
            if len(closes) > lb:
                return float((closes.iloc[-1] / closes.iloc[-(lb + 1)] - 1) * 100)
        except NoAnswer as e:
            log.debug(f"Nifty index: {e}")
        time.sleep(5 * (attempt + 1))
    log.warning("Nifty 50 prices unavailable, so relative strength is scored as neutral")
    return None


def wrong_split_moves(step, ratio):
    """Where a day-to-day price ratio near a split or bonus shows a wrong adjustment.

    Prices left unadjusted move by about 1/ratio, and prices adjusted twice by about ratio.
    So a move is wrong only if it is nearer to those than to no move at all. Large real
    moves are kept: Bosch rose 19% on the day it became 20 shares for 1.
    """
    limit = np.maximum(0.5 * np.log(ratio.where(ratio > 0)).abs(), 0.18)
    return np.log(step).abs() > limit


def _after_wrong_split(df: pd.DataFrame) -> pd.DataFrame:
    """Bars after the last split or bonus that Yahoo adjusted wrongly; all bars if there is none.

    A halving or doubling in one day is also wrong, as NSE price bands would not allow it.
    Signals across such a day would be false.
    """
    step = df["Close"] / df["Close"].shift()
    wrong = (step < 0.5) | (step > 2)
    if "Stock Splits" in df.columns:
        splits = df["Stock Splits"]
        wrong |= wrong_split_moves(step, splits.where(splits > 0).rolling(3, center=True, min_periods=1).max())
    return df.loc[wrong[wrong].index[-1]:] if wrong.any() else df


def _fetch_one(symbol: str) -> dict | None:
    """The per-stock row, or None if the stock can't be scored. Raises NoAnswer."""
    df = _history(f"{symbol}{settings.YF_SUFFIX}")
    if len(df) < 20:
        log.debug(f"{symbol}: insufficient history")
        return None

    df = df.rename(columns=str.title)
    df = df.dropna(subset=["Close", "Volume"])
    if len(df) < 20:
        log.debug(f"{symbol}: insufficient history after dropping NaN rows")
        return None
    df = _after_wrong_split(df)
    if len(df) < 20:
        log.warning(f"{symbol}: left out, its split or bonus is not adjusted correctly yet")
        return None
    close = df["Close"]
    last = close.iloc[-1]

    rsi_series = indicators.rsi(close, settings.RSI_PERIOD)
    vol_x = indicators.volume_multiple(df["Volume"], settings.VOLUME_AVG_WINDOW)

    ema20 = indicators.ema(close, settings.EMA_FAST)
    ema50 = indicators.ema(close, settings.EMA_MID)
    ema200 = indicators.ema(close, settings.EMA_SLOW)
    _, _, macd_hist = indicators.macd(
        close, settings.MACD_FAST, settings.MACD_SLOW, settings.MACD_SIGNAL_PERIOD
    )
    adx14 = indicators.adx(df["High"], df["Low"], close, settings.ADX_PERIOD)

    # Additional indicators (volatility / momentum / trend context) — informational
    # columns only, not wired into scoring or breakout classification.
    upper_bb, _mid_bb, lower_bb = indicators.bbands(close, settings.BBANDS_PERIOD, settings.BBANDS_STD)
    bb_width = float(upper_bb.iloc[-1] - lower_bb.iloc[-1])
    bb_percent = round(float((last - lower_bb.iloc[-1]) / bb_width), 3) if bb_width > 0 else None

    atr14 = indicators.atr(df["High"], df["Low"], close, settings.ATR_PERIOD)
    atr_pct = (
        round(float(atr14.iloc[-1] / last * 100), 2)
        if last and pd.notna(atr14.iloc[-1]) else None
    )

    stoch_k, _stoch_d = indicators.stochastic(df["High"], df["Low"], close)
    stoch_k_val = round(float(stoch_k.iloc[-1]), 1) if pd.notna(stoch_k.iloc[-1]) else None

    vwap_series = indicators.vwap(
        df["High"], df["Low"], close, df["Volume"], settings.VWAP_WINDOW
    )
    vwap_val = float(vwap_series.iloc[-1]) if pd.notna(vwap_series.iloc[-1]) else None
    vwap_dist_pct = round((last - vwap_val) / vwap_val * 100, 2) if vwap_val else None

    _, st_dir_series = indicators.supertrend(
        df["High"], df["Low"], close, settings.SUPERTREND_PERIOD, settings.SUPERTREND_MULTIPLIER
    )
    st_dir_val = st_dir_series.iloc[-1]
    supertrend_dir = ("Up" if st_dir_val > 0 else "Down") if pd.notna(st_dir_val) else None

    # breakout level = highest close over the lookback window, excluding today
    lookback = df.iloc[-(settings.BREAKOUT_LOOKBACK + 1):-1]
    if lookback.empty:
        return None
    breakout_level = float(lookback["Close"].max())

    turnover_cr = float(last * df["Volume"].iloc[-1]) / 1e7  # ₹ crore
    # Inputs of the tested day-to-day score. As in the test, they need a year of history and
    # use prices adjusted for dividends; everything else in the scan uses traded prices.
    tested = len(df) > 252
    paid = df["Adj Close"] / close if "Adj Close" in df.columns else 1.0
    bars = df[["Open", "High", "Low", "Close"]].mul(paid, axis=0).assign(Volume=df["Volume"])
    avg_turnover = float((bars["Close"] * bars["Volume"]).tail(126).mean()) if tested else None

    # Full pandas-ta-classic catalogue (~370 columns) reduced to a directional
    # consensus. This is the expensive step in the scan, so it is skipped for
    # symbols that screen() would discard anyway -- the condition below is
    # exactly its penny/liquidity filter, so nothing that survives the screen
    # loses its confluence score.
    # It is also never allowed to break a symbol: on failure the row still
    # returns, with confluence fields None, and scoring falls back to neutral.
    conf = {}
    eligible = last >= settings.MIN_PRICE and turnover_cr >= settings.MIN_TURNOVER_CR
    if settings.USE_ALL_INDICATORS and eligible:
        try:
            conf = indicators.confluence_signals(df)
        except Exception as exc:
            log.debug(f"{symbol}: confluence unavailable ({exc})")

    rel_strength = None
    lb = settings.RS_LOOKBACK
    nifty = _nifty_lookback_return()
    if len(close) > lb and nifty is not None:
        stock_ret = float((close.iloc[-1] / close.iloc[-(lb + 1)] - 1) * 100)
        rel_strength = round(stock_ret - nifty, 2)

    return {
        "symbol": symbol,
        "bar_date": df.index[-1].date().isoformat(),
        "close": round(float(last), 2),
        "prev_close": round(float(close.iloc[-2]), 2),
        "breakout_level": round(breakout_level, 2),
        "rsi": round(float(rsi_series.iloc[-1]), 1),
        "volume_x": vol_x,
        "turnover_cr": round(turnover_cr, 1),
        "high_60d": round(float(lookback["High"].max()), 2),
        "ema20": round(float(ema20.iloc[-1]), 2),
        "ema50": round(float(ema50.iloc[-1]), 2),
        "ema200": round(float(ema200.iloc[-1]), 2) if pd.notna(ema200.iloc[-1]) else round(float(ema50.iloc[-1]), 2),
        "macd_hist": round(float(macd_hist.iloc[-1]), 3),
        "adx": round(float(adx14.iloc[-1]), 1),
        "bb_percent": bb_percent,
        "atr_pct": atr_pct,
        "stoch_k": stoch_k_val,
        "vwap_dist_pct": vwap_dist_pct,
        "supertrend_dir": supertrend_dir,
        "confluence_score": conf.get("confluence_score"),
        "conf_trend": conf.get("conf_trend"),
        "conf_momentum": conf.get("conf_momentum"),
        "conf_overlap": conf.get("conf_overlap"),
        "conf_volume": conf.get("conf_volume"),
        "indicators_computed": conf.get("indicators_computed"),
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "rel_strength": rel_strength,
        "avg_turnover": avg_turnover,
        "signals": technical.latest(bars) if tested else {},
    }


# Waiting time and parallel downloads for each round; later rounds are for missing stocks.
ROUNDS = ((0, None), (30, 5), (60, 3), (120, 3))
FEW_MISSING, TOO_MANY_MISSING = 0.01, 0.02  # share of stocks


def _fetch_round(symbols: list[str], workers: int) -> tuple[list[dict], list[str], Counter]:
    """(rows, symbols Yahoo did not answer for, reasons) for one pass over the symbols."""
    rows, unanswered, reasons = [], [], Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_one, s): s for s in symbols}
        for fut in as_completed(futures):
            try:
                row = fut.result()
            except NoAnswer as e:
                unanswered.append(futures[fut])
                reasons[str(e)] += 1
                continue
            if row:
                rows.append(row)
    return rows, unanswered, reasons


def fetch_market_data(symbols: list[str] | None = None) -> pd.DataFrame:
    """Per-symbol snapshot rows. attrs["coverage"] warns when too many stocks are missing."""
    symbols = symbols or get_universe()
    log.info(f"Fetching data for {len(symbols)} symbols "
             f"(max_workers={settings.MAX_WORKERS})")

    _nifty_lookback_return()  # once, before the parallel downloads need it
    rows: list[dict] = []
    todo = list(symbols)
    for number, (wait, workers) in enumerate(ROUNDS):
        if number > 1 and len(todo) <= FEW_MISSING * len(symbols):
            break  # already asked twice; the rest are most likely unknown to Yahoo
        time.sleep(wait)
        got, todo, reasons = _fetch_round(todo, workers or settings.MAX_WORKERS)
        rows += got
        if not todo:
            break
        log.warning(f"No prices yet for {len(todo)} stocks: {dict(reasons.most_common(3))}")

    df = pd.DataFrame(rows)
    log.info(f"Got usable data for {len(df)}/{len(symbols)} symbols")
    df.attrs["coverage"] = "" if len(todo) <= TOO_MANY_MISSING * len(symbols) else (
        f"Yahoo gave no prices for {len(todo)} of {len(symbols)} stocks, so this scan is incomplete.")
    for note in (session.stale_note(df), df.attrs["coverage"]):
        if note:
            log.warning(note)
    return df
