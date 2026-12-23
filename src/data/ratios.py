"""Ratios worked out from a company's yearly accounts."""
from __future__ import annotations

import numpy as np
import pandas as pd

STALE_DAYS = 550  # accounts older than this no longer describe the company


def _over(a: pd.Series, b: pd.Series) -> pd.Series:
    """a / b where b is positive, else unknown: ratios on negative bases mislead."""
    return a / b.where(b > 0)


def ratios(t: pd.DataFrame) -> pd.DataFrame:
    """Factor values for each yearly report of one stock, except the price-based ones."""
    before = t.shift()
    margin, turns = _over(t["profit"], t["sales"]), _over(t["sales"], t["assets"])
    on_assets, liquid = _over(t["profit"], t["assets"]), _over(t["current_assets"], t["current_bills"])
    gross_margin, leverage = _over(t["gross"], t["sales"]), _over(t["long_debt"].fillna(t["debt"]), t["assets"])
    out = pd.DataFrame({
        "Return on equity": _over(t["profit"], t["equity"]),
        "Return on capital": _over(t["operating"], t["assets"] - t["current_bills"].fillna(0)),
        "Return on assets": on_assets,
        "Net margin": margin,
        "Operating margin": _over(t["operating"], t["sales"]),
        "Gross profit on assets": _over(t["gross"], t["assets"]),
        "Sales growth": _over(t["sales"], before["sales"]) - 1,
        "Profit growth": _over(t["profit"], before["profit"]) - 1,
        "Asset growth": _over(t["assets"], before["assets"]) - 1,
        "Margin change": margin - margin.shift(),
        "Debt to equity": _over(t["debt"].fillna(0), t["equity"]),
        "Interest cover": _over(t["operating"], t["interest"].abs()),
        "Current ratio": liquid,
        "New shares issued": _over(t["shares"], before["shares"]) - 1,
        "Cash conversion": _over(t["operating_cash"], t["profit"]),
        "Accruals": (t["profit"] - t["operating_cash"]) / t["assets"],
    }, index=t.index)
    swing = out["Profit growth"].rolling(3, min_periods=2).std()
    out["Steady profit growth"] = -swing
    checks = pd.DataFrame({
        "profit": (t["profit"] > 0).where(t["profit"].notna()),
        "cash": (t["operating_cash"] > 0).where(t["operating_cash"].notna()),
        "backed": (t["operating_cash"] > t["profit"]).where(t["operating_cash"].notna()),
        "returns": (on_assets > on_assets.shift()).where(on_assets.shift().notna()),
        "debt": (leverage <= leverage.shift()).where(leverage.shift().notna()),
        "liquid": (liquid > liquid.shift()).where(liquid.shift().notna()),
        "shares": (t["shares"] <= before["shares"] * 1.01).where(before["shares"].notna()),
        "margin": (gross_margin > gross_margin.shift()).where(gross_margin.shift().notna()),
        "turnover": (turns > turns.shift()).where(turns.shift().notna()),
    }).astype(float)
    known = checks.notna().sum(axis=1)
    out["Piotroski score"] = (checks.mean(axis=1) * 9).where(known >= 7)
    return out.replace([np.inf, -np.inf], np.nan)
