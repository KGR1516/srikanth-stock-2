"""Technical indicators, one public function each.

Every function tries the same three engines in order:
  1. TA-Lib            - fast C implementation
  2. pandas-ta-classic - also the first choice for VWAP and Supertrend, which
                         TA-Lib does not provide
  3. manual            - plain pandas/numpy, so a checkout without either
                         library still runs

The engines are close but not identical (e.g. EMA seeding), so which libraries
are installed can move values slightly.

The all-indicator consensus lives in confluence.py and is re-exported here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.confluence import (  # noqa: F401  (re-exported)
    _NON_DIRECTIONAL_CATS,
    _compute_by_category,
    _pair_votes,
    _vote_column,
    compute_all_indicators,
    confluence_signals,
)
from src.utils.engines import ENGINE as _ENGINE  # noqa: F401
from src.utils.engines import pta as _pta
from src.utils.engines import talib as _talib


# ------------------------------------------------------------------ Helpers
def _ta(func_name: str, *inputs: pd.Series, **params):
    """Call a TA-Lib function on Series, returning Series on the same index."""
    index = inputs[0].index
    out = getattr(_talib, func_name)(*(s.to_numpy(dtype=float) for s in inputs), **params)
    if isinstance(out, (tuple, list)):
        return tuple(pd.Series(a, index=index) for a in out)
    return pd.Series(out, index=index)


def _pick(frame: pd.DataFrame | None, index: pd.Index, *prefixes: str):
    """Select columns of a pandas-ta result by prefix; None if any is absent."""
    if frame is None or frame.empty:
        return None
    cols = [next((c for c in frame.columns if c.startswith(p)), None) for p in prefixes]
    if None in cols:
        return None
    return tuple(frame[c].reindex(index) for c in cols)


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing."""
    return series.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift()
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


# ------------------------------------------------------------------- Volume
def volume_multiple(volume: pd.Series, window: int = 20) -> float:
    """Latest volume divided by the trailing average (excluding the latest bar)."""
    if len(volume) < window + 1:
        window = max(1, len(volume) - 1)
    avg = volume.iloc[-(window + 1):-1].mean()
    if not avg or np.isnan(avg):
        return 0.0
    return round(float(volume.iloc[-1] / avg), 2)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    if _talib is not None:
        return _ta("OBV", close, volume)
    if _pta is not None:
        out = _pta.obv(close, volume)
        if out is not None:
            return out.reindex(close.index)
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()


def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    """Volume Weighted Average Price.

    pandas-ta-classic restarts VWAP every day, so on DAILY bars this is just
    each day's typical price (H+L+C)/3. The manual fallback is cumulative over
    the whole history instead, so the two engines do not agree.
    """
    if _pta is not None:
        out = _pta.vwap(high, low, close, volume)
        if out is not None:
            return out.reindex(close.index)
    typical_price = (high + low + close) / 3
    return (typical_price * volume).cumsum() / volume.cumsum().replace(0, np.nan)


# ---------------------------------------------------------- Moving averages
def sma(close: pd.Series, period: int = 20) -> pd.Series:
    """Simple moving average."""
    if _talib is not None:
        return _ta("SMA", close, timeperiod=period)
    if _pta is not None:
        out = _pta.sma(close, length=period)
        if out is not None:
            return out.reindex(close.index)
    return close.rolling(window=period, min_periods=period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    """Exponential moving average."""
    if _talib is not None:
        return _ta("EMA", close, timeperiod=period)
    if _pta is not None:
        out = _pta.ema(close, length=period)
        if out is not None:
            return out.reindex(close.index)
    return close.ewm(span=period, adjust=False, min_periods=period).mean()


# ----------------------------------------------------------------- Momentum
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI, 0-100; 50 where undefined."""
    if _talib is not None:
        return _ta("RSI", close, timeperiod=period).fillna(50)
    if _pta is not None:
        out = _pta.rsi(close, length=period)
        if out is not None:
            return out.reindex(close.index).fillna(50)
    delta = close.diff()
    avg_gain = _wilder(delta.clip(lower=0), period)
    avg_loss = _wilder(-delta.clip(upper=0), period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD: returns (macd_line, signal_line, histogram)."""
    if _talib is not None:
        return _ta("MACD", close, fastperiod=fast, slowperiod=slow, signalperiod=signal)
    if _pta is not None:
        picked = _pick(
            _pta.macd(close, fast=fast, slow=slow, signal=signal),
            close.index, "MACD_", "MACDs_", "MACDh_",
        )
        if picked:
            return picked
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 3,
):
    """Stochastic oscillator: returns (%K, %D)."""
    if _talib is not None:
        return _ta(
            "STOCH", high, low, close,
            fastk_period=k_period,
            slowk_period=smooth_k, slowk_matype=0,
            slowd_period=d_period, slowd_matype=0,
        )
    if _pta is not None:
        picked = _pick(
            _pta.stoch(high, low, close, k=k_period, d=d_period, smooth_k=smooth_k),
            close.index, "STOCHk_", "STOCHd_",
        )
        if picked:
            return picked
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    raw_k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    k_line = raw_k.rolling(window=smooth_k, min_periods=smooth_k).mean()
    d_line = k_line.rolling(window=d_period, min_periods=d_period).mean()
    return k_line.fillna(50), d_line.fillna(50)


# --------------------------------------------------------------- Volatility
def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range."""
    if _talib is not None:
        return _ta("ATR", high, low, close, timeperiod=period)
    if _pta is not None:
        out = _pta.atr(high, low, close, length=period)
        if out is not None:
            return out.reindex(close.index)
    return _wilder(_true_range(high, low, close), period)


def bbands(close: pd.Series, period: int = 20, std: float = 2.0):
    """Bollinger Bands: returns (upper, middle, lower)."""
    if _talib is not None:
        return _ta("BBANDS", close, timeperiod=period, nbdevup=std, nbdevdn=std)
    if _pta is not None:
        picked = _pick(
            _pta.bbands(close, length=period, std=std), close.index, "BBU_", "BBM_", "BBL_"
        )
        if picked:
            return picked
    window = close.rolling(window=period, min_periods=period)
    middle, dev = window.mean(), window.std()
    return middle + std * dev, middle, middle - std * dev


# -------------------------------------------------------------------- Trend
def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average Directional Index: trend strength 0-100, not direction."""
    if _talib is not None:
        return _ta("ADX", high, low, close, timeperiod=period).fillna(0)
    if _pta is not None:
        picked = _pick(_pta.adx(high, low, close, length=period), close.index, "ADX_")
        if picked:
            return picked[0].fillna(0)

    up_move, down_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = _wilder(_true_range(high, low, close), period).replace(0, np.nan)
    plus_di = 100 * (_wilder(plus_dm, period) / tr)
    minus_di = 100 * (_wilder(minus_dm, period) / tr)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return _wilder(dx, period).fillna(0)


def supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, multiplier: float = 3.0
):
    """Supertrend: returns (line, direction); direction is 1 for up, -1 for down."""
    if _pta is not None:
        picked = _pick(
            _pta.supertrend(high, low, close, length=period, multiplier=multiplier),
            close.index, "SUPERT_", "SUPERTd_",
        )
        if picked:
            return picked
    return _supertrend_manual(high, low, close, period, multiplier)


def _supertrend_manual(high, low, close, period, multiplier):
    # FIXME: both band-carry conditions below look inverted versus the standard
    # definition (the upper band should ratchet down while price is BELOW it).
    # Kept as is so this rewrite changes no output; only reached when
    # pandas-ta-classic is not installed.
    atr_val = _wilder(_true_range(high, low, close), period)
    hl2 = (high + low) / 2
    upper_band = hl2 + multiplier * atr_val
    lower_band = hl2 - multiplier * atr_val

    final_upper, final_lower = upper_band.copy(), lower_band.copy()
    direction = pd.Series(1, index=close.index)
    trend = pd.Series(np.nan, index=close.index)

    for i in range(1, len(close)):
        if close.iloc[i - 1] > final_upper.iloc[i - 1]:
            final_upper.iloc[i] = min(upper_band.iloc[i], final_upper.iloc[i - 1])
        if close.iloc[i - 1] < final_lower.iloc[i - 1]:
            final_lower.iloc[i] = max(lower_band.iloc[i], final_lower.iloc[i - 1])

        if close.iloc[i] > final_upper.iloc[i]:
            direction.iloc[i] = 1
        elif close.iloc[i] < final_lower.iloc[i]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = direction.iloc[i - 1]

        trend.iloc[i] = final_lower.iloc[i] if direction.iloc[i] == 1 else final_upper.iloc[i]

    return trend, direction
