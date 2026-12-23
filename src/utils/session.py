"""NSE session dates in IST, and a check that a scan used current prices."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))
_OPEN, _CLOSE = time(9, 15), time(15, 30)
SETTLED = time(15, 45)  # the day's prices are final from here on


def now_ist() -> datetime:
    return datetime.now(IST)


def session_label(now: datetime | None = None) -> str:
    """Classify a run by IST market-session time."""
    t = (now or now_ist()).time()
    if t < _OPEN:
        return "Pre-Market"
    return "Mid-Session" if t < _CLOSE else "Post-Close"


def expected_session(now: datetime | None = None, ready: time = _OPEN) -> date:
    """Latest weekday that has reached the time `ready`. Holidays are not known here."""
    now = now or now_ist()
    day = now.date() if now.time() >= ready else now.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def price_date(df: pd.DataFrame) -> date | None:
    """Session that most rows' prices come from."""
    if df.empty or "bar_date" not in df.columns:
        return None
    return date.fromisoformat(df["bar_date"].mode().iloc[0])


def stale_note(df: pd.DataFrame, now: datetime | None = None, ready: time = _OPEN) -> str:
    """Warning text when prices are older than the expected session, else ''.

    Yahoo can leave the latest daily bar blank, most often after midnight IST.
    yfinance drops that row, so the bar before it would otherwise pass as today's.
    """
    got, want = price_date(df), expected_session(now, ready)
    if got is None or got >= want:
        return ""
    return (f"Prices are from {got:%a %d %b %Y}, not {want:%a %d %b %Y}: "
            "market holiday, or Yahoo has not published the latest prices.")
