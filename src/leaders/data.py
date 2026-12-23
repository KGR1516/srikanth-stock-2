"""Downloads for the Top 30: index members, NSE symbols and daily price history."""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from datetime import time as clock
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


def price_history(symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily (close, volume), one column per symbol, adjusted for splits and dividends."""
    start = f"{session.now_ist() - timedelta(days=int(365.25 * HISTORY_YEARS)):%Y-%m-%d}"
    closes, volumes, todo = {}, {}, list(dict.fromkeys(symbols))
    for attempt in range(3):  # Yahoo drops some symbols when it is busy, so ask again
        for i in range(0, len(todo), BATCH):
            try:
                raw = _download(todo[i:i + BATCH], start)
            except Exception as e:  # noqa: BLE001
                log.warning(f"Price batch {i // BATCH + 1} failed: {e}")
                continue
            for sym in todo[i:i + BATCH]:
                col = ("Close", sym + settings.YF_SUFFIX)
                if col in raw.columns and raw[col].notna().any():
                    closes[sym] = raw[col].astype("float32")
                    volumes[sym] = raw[("Volume", col[1])].astype("float32")
        todo = [s for s in todo if s not in closes]
        log.info(f"Price history: {len(closes)} stocks, {len(todo)} missing")
        if not todo or not closes:
            break
        if attempt < 2:
            time.sleep(20)
    if not closes:
        raise RuntimeError("Yahoo returned no price history")
    return clean(pd.DataFrame(closes).sort_index(), pd.DataFrame(volumes).sort_index())


def clean(close: pd.DataFrame, volume: pd.DataFrame, now: datetime | None = None):
    """Remove an unfinished session, near-empty days and unadjusted split history."""
    now = now or session.now_ist()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    volume.index = close.index
    if close.index[-1].date() == now.date() and now.time() < clock(15, 45):
        close, volume = close.iloc[:-1], volume.iloc[:-1]
    # Special sessions and late data leave days that only a few stocks have.
    traded = close.notna().sum(axis=1)
    full = traded >= 0.5 * traded.rolling(20, min_periods=1).median()
    close, volume = close[full], volume[full]
    # NSE price bands rule out a one-day halving or doubling, so such a jump is a split
    # or bonus Yahoo has not adjusted for. Keep only the history after the last one.
    step = close.ffill() / close.ffill().shift()
    jump = (step < 0.5) | (step > 2.0)
    for sym in jump.columns[jump.any()]:
        close.loc[close.index < jump.index[jump[sym]][-1], sym] = float("nan")
    if jump.any().any():
        log.info(f"Shortened history of {int(jump.any().sum())} stocks with unadjusted price jumps")
    return close, volume
