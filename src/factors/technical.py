"""Day-to-day price signals, computed for one stock or thousands at once.

The daily scan and the 10-year test both use this file, so what is scored is exactly what
was tested. SIGNALS says in plain words what each one measures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGNALS = {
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


def values(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """{signal: table of values, one row per day, one column per stock}."""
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


def latest(bars: pd.DataFrame) -> dict[str, float]:
    """Today's value of every signal for one stock's daily bars."""
    one = {f: bars[[f]].set_axis(["x"], axis=1).astype(float) for f in ("Close", "High", "Low", "Volume")}
    return {name: float(table["x"].iloc[-1]) for name, table in values(one).items()}
