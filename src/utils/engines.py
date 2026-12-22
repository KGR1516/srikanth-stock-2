"""Optional indicator libraries, imported once and shared.

Each is None when not installed. They are independent: VWAP and Supertrend have
no TA-Lib version, so pandas-ta-classic matters even when TA-Lib is present.
"""
from __future__ import annotations

from src.utils.logger import log

try:
    import talib
except ImportError:  # pragma: no cover - depends on host having the C lib
    talib = None

try:
    import pandas_ta_classic as pta
except ImportError:
    pta = None

if talib is not None:
    ENGINE = "talib"
elif pta is not None:
    ENGINE = "pandas_ta_classic"
else:
    ENGINE = "manual"

log.debug(f"indicators engine: {ENGINE}")
