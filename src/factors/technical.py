"""Technical factors computed for every stock at once from daily price tables.

Each function returns {factor name: table of values, one row per day, one column per stock}.
LONG_TERM and DAY_TO_DAY say in plain words what each factor measures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LONG_TERM = {
    "12-month strength": "Rise over 12 months, ignoring the latest month",
    "6-month strength": "Rise over 6 months, ignoring the latest month",
    "3-year strength": "Rise over 3 years",
    "Steady strength": "6 and 12-month rise divided by the size of daily swings",
    "Near 52-week high": "Price as a share of its highest in a year",
    "Above 200-day average": "Price compared with its 200-day average",
    "Winning months": "Share of the last 12 months that ended higher",
    "Latest month's rise": "Rise in the last month",
    "Daily swings": "Size of daily price swings over a year",
    "Biggest one-day jump": "Largest one-day rise in the last month",
    "Traded value": "Rupees traded a day, a stand-in for company size",
    "Rising volume": "Traded value of the last 3 months against the last year",
}

DAY_TO_DAY = {
    "Today's rise": "Rise since yesterday's close",
    "5-day rise": "Rise over 5 days",
    "20-day rise": "Rise over 20 days; ranks stocks the same way as strength against the Nifty",
    "RSI (14)": "Share of recent movement that was upward, 0-100",
    "MACD histogram": "Whether short-term momentum is speeding up, as a share of price",
    "ADX (14)": "Strength of the trend in either direction, 0-100",
    "Volume jump": "Today's volume against its 20-day average",
    "Above 60-day high": "Close compared with the highest close of the previous 60 days",
    "Breakout on 3x volume": "Closed above its 60-day high on at least 3 times usual volume",
    "Trend lined up": "Price above its 50-day average, and that above the 200-day average",
    "Above 20-day average": "Price compared with its 20-day average",
    "Bollinger position": "Place within the usual 20-day range",
    "Stochastic (14)": "Place within the 14-day high-low range",
    "Average daily range": "Usual high-to-low move as a share of price (ATR)",
    "Close near day's high": "Where the close sits in the day's range",
    "Near 52-week high": "Price as a share of its highest in a year",
    "12-month strength": "Rise over 12 months, ignoring the latest month",
    "Traded value": "Rupees traded a day over 20 days",
}


def _smooth(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Wilder's average, as used by RSI, ADX and ATR."""
    return df.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _ema(df: pd.DataFrame, period: int) -> pd.DataFrame:
    return df.ewm(span=period, min_periods=period, adjust=False).mean()


def rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    change = close.diff()
    up, down = _smooth(change.clip(lower=0), period), _smooth(-change.clip(upper=0), period)
    return 100 * up / (up + down)


def true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    before = close.shift()
    return np.maximum(high, before) - np.minimum(low, before)


def adx(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    up, down = high.diff(), -low.diff()
    plus = _smooth(up.where((up > down) & (up > 0), 0.0), period)
    minus = _smooth(down.where((down > up) & (down > 0), 0.0), period)
    return _smooth(100 * (plus - minus).abs() / (plus + minus), period)


def long_term(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close = prices["Close"].ffill(limit=5)
    value = close * prices["Volume"]
    daily = close.pct_change(fill_method=None)
    up12, up6 = close.shift(21) / close.shift(252) - 1, close.shift(21) / close.shift(126) - 1
    swings = daily.rolling(252, min_periods=200).std() * np.sqrt(252)
    monthly = close / close.shift(21) - 1
    wins = sum((monthly.shift(21 * k) > 0).astype("float32") for k in range(12)) / 12
    year_value = value.rolling(252, min_periods=200).mean()
    return {
        "12-month strength": up12,
        "6-month strength": up6,
        "3-year strength": close / close.shift(756) - 1,
        "Steady strength": (up12 + up6) / swings,
        "Near 52-week high": close / close.rolling(252, min_periods=200).max(),
        "Above 200-day average": close / close.rolling(200).mean() - 1,
        "Winning months": wins.where(up12.notna()),
        "Latest month's rise": monthly,
        "Daily swings": swings,
        "Biggest one-day jump": daily.rolling(21).max(),
        "Traded value": year_value,
        "Rising volume": value.rolling(63).mean() / year_value,
    }


def day_to_day(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close, high, low, volume = (prices[f] for f in ("Close", "High", "Low", "Volume"))
    average20, spread20 = close.rolling(20).mean(), close.rolling(20).std()
    lowest, highest = low.rolling(14).min(), high.rolling(14).max()
    macd = _ema(close, 12) - _ema(close, 26)
    ema50, ema200 = _ema(close, 50), _ema(close, 200)
    jump = volume / volume.shift().rolling(20).mean()
    above = close / close.shift().rolling(60).max() - 1
    known = above.notna() & jump.notna()
    return {
        "Today's rise": close / close.shift() - 1,
        "5-day rise": close / close.shift(5) - 1,
        "20-day rise": close / close.shift(20) - 1,
        "RSI (14)": rsi(close),
        "MACD histogram": (macd - _ema(macd, 9)) / close,
        "ADX (14)": adx(high, low, close),
        "Volume jump": jump,
        "Above 60-day high": above,
        "Breakout on 3x volume": ((above > 0) & (jump >= 3)).astype("float32").where(known),
        "Trend lined up": ((close > ema50) & (ema50 >= ema200)).astype("float32").where(ema200.notna()),
        "Above 20-day average": close / average20 - 1,
        "Bollinger position": (close - average20) / (2 * spread20),
        "Stochastic (14)": (close - lowest) / (highest - lowest),
        "Average daily range": _smooth(true_range(high, low, close), 14) / close,
        "Close near day's high": (close - low) / (high - low).where(high > low),
        "Near 52-week high": close / close.rolling(252, min_periods=200).max(),
        "12-month strength": close.shift(21) / close.shift(252) - 1,
        "Traded value": (close * volume).rolling(20).mean(),
    }
