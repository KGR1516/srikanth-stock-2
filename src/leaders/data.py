"""Downloads for the Top 30: index members, NSE symbols and daily price history."""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from io import StringIO

import pandas as pd
import requests

from config import settings
from src.data.nse_fetcher import _NSE_EQUITY_LIST_URLS, _NSE_HEADERS
from src.utils import session
from src.utils.logger import log

INDEX_FILES = {
    "Large": "ind_nifty100list.csv",
    "Mid": "ind_niftymidcap150list.csv",
    "Small": "ind_niftysmallcap250list.csv",
}
INDEX_URLS = [
    "https://nsearchives.nseindia.com/content/indices/",
    "https://www.niftyindices.com/IndexConstituent/",
]
HISTORY_YEARS = 13  # 10 years of tests, after 3 years of history for the slowest rule
BATCH = 100


def _csv(urls: list[str]) -> pd.DataFrame:
    errors = []
    for url in urls:
        try:
            resp = requests.get(url, headers=_NSE_HEADERS, timeout=settings.REQUEST_TIMEOUT)
            resp.raise_for_status()
            df = pd.read_csv(StringIO(resp.text))
            df.columns = [c.strip().upper() for c in df.columns]
            if "SYMBOL" in df.columns and len(df) > 50:
                return df
            errors.append(f"{url}: not a stock list")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {e}")
    raise RuntimeError("Could not download an NSE list. " + " | ".join(errors))


def index_members() -> pd.DataFrame:
    """Current Nifty 100 / Midcap 150 / Smallcap 250: size, company, industry by symbol."""
    parts = []
    for size, name in INDEX_FILES.items():
        df = _csv([base + name for base in INDEX_URLS])
        parts.append(pd.DataFrame({
            "symbol": df["SYMBOL"].str.strip(), "company": df["COMPANY NAME"].str.strip(),
            "industry": df["INDUSTRY"].str.strip(), "size": size,
        }))
    return pd.concat(parts).drop_duplicates("symbol").set_index("symbol")


def listed_symbols() -> list[str]:
    """Every NSE-listed share, including the troubled BE/BZ series."""
    return _csv(_NSE_EQUITY_LIST_URLS)["SYMBOL"].dropna().astype(str).str.strip().tolist()


def _download(symbols: list[str], start: str) -> pd.DataFrame:
    import yfinance as yf

    return yf.download([s + settings.YF_SUFFIX for s in symbols], start=start, auto_adjust=True,
                       progress=False, threads=True, timeout=30)


def price_history(symbols: list[str], fields: tuple[str, ...] = ("Close", "Volume")) -> dict[str, pd.DataFrame]:
    """Daily table per field, one column per symbol, adjusted for splits and dividends."""
    start = f"{session.now_ist() - timedelta(days=int(365.25 * HISTORY_YEARS)):%Y-%m-%d}"
    parts = {f: {} for f in fields}
    todo = list(dict.fromkeys(symbols))
    for attempt in range(3):  # Yahoo drops some symbols when it is busy, so ask again
        for i in range(0, len(todo), BATCH):
            try:
                raw = _download(todo[i:i + BATCH], start)
            except Exception as e:  # noqa: BLE001
                log.warning(f"Price batch {i // BATCH + 1} failed: {e}")
                continue
            for sym in todo[i:i + BATCH]:
                ticker = sym + settings.YF_SUFFIX
                if ("Close", ticker) in raw.columns and raw[("Close", ticker)].notna().any():
                    for f in fields:
                        parts[f][sym] = raw[(f, ticker)].astype("float32")
        todo = [s for s in todo if s not in parts["Close"]]
        log.info(f"Price history: {len(parts['Close'])} stocks, {len(todo)} missing")
        if not todo or not parts["Close"]:
            break
        if attempt < 2:
            time.sleep(20)
    if not parts["Close"]:
        raise RuntimeError("Yahoo returned no price history")
    return clean({f: pd.DataFrame(p).sort_index() for f, p in parts.items()})


def clean(prices: dict[str, pd.DataFrame], now: datetime | None = None) -> dict[str, pd.DataFrame]:
    """Remove an unfinished session, near-empty days and unadjusted split history."""
    now = now or session.now_ist()
    days = pd.DatetimeIndex(prices["Close"].index).tz_localize(None).normalize()
    close = prices["Close"].set_axis(days)
    # Special sessions and late data leave days that only a few stocks have.
    traded = close.notna().sum(axis=1)
    keep = traded >= 0.5 * traded.rolling(20, min_periods=1).median()
    if days[-1].date() == now.date() and now.time() < session.SETTLED:
        keep.iloc[-1] = False
    prices = {f: df.set_axis(days)[keep] for f, df in prices.items()}
    # NSE price bands rule out a one-day halving or doubling, so such a jump is a split
    # or bonus Yahoo has not adjusted for. Keep only the history after the last one.
    filled = prices["Close"].ffill()
    step = filled / filled.shift()
    jump = (step < 0.5) | (step > 2.0)
    for sym in jump.columns[jump.any()]:
        old = jump.index < jump.index[jump[sym]][-1]
        for df in prices.values():
            df.loc[old, sym] = float("nan")
    if jump.any().any():
        log.info(f"Shortened history of {int(jump.any().sum())} stocks with unadjusted price jumps")
    return prices
