"""Fundamental factors from company accounts on Yahoo.

Yahoo gives the last 4 yearly reports, so the test of these factors covers about 3 years.
A report is used only from PUBLISH_DAYS after the year ends, when it was public.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import company

PUBLISH_DAYS = 90
STALE_DAYS = 550

FACTORS = {
    # Quality: how good the business is
    "Return on equity": "Profit for each rupee of shareholders' money",
    "Return on capital": "Operating profit for each rupee of long-term capital",
    "Return on assets": "Profit for each rupee of assets",
    "Net margin": "Profit kept from each rupee of sales",
    "Operating margin": "Operating profit from each rupee of sales",
    "Gross profit on assets": "Sales less direct costs, for each rupee of assets",
    # Growth
    "Sales growth": "Sales against the year before",
    "Profit growth": "Net profit against the year before",
    "Asset growth": "Total assets against the year before",
    "Margin change": "Change in net margin over a year",
    # Safety
    "Debt to equity": "Borrowings for each rupee of shareholders' money",
    "Interest cover": "Operating profit divided by interest cost",
    "Current ratio": "Short-term assets divided by short-term bills",
    "New shares issued": "Growth in the number of shares",
    # Cash
    "Cash conversion": "Cash from operations divided by net profit",
    "Accruals": "Profit not backed by cash, as a share of assets",
    # Value: what you pay
    "Earnings yield": "Profit as a share of market value (P/E upside down)",
    "Book yield": "Net worth as a share of market value (P/B upside down)",
    "Sales yield": "Sales as a share of market value",
    "Cash flow yield": "Free cash flow as a share of market value",
    "Cheap on EBITDA": "Operating cash profit against market value plus net debt (EV/EBITDA upside down)",
    "Dividend yield": "Dividends paid as a share of market value",
    # Overall health
    "Steady profit growth": "How little profit growth varies from year to year",
    "Piotroski score": "0-9 checklist of profit, cash, debt and efficiency",
}
VALUE = {"Earnings yield": "profit", "Book yield": "equity", "Sales yield": "sales", "Cash flow yield": "free_cash",
         "Dividend yield": "dividends"}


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


def history(records: dict[str, dict], close: pd.DataFrame, dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Every factor as known on each date: {factor: table of dates by stocks}."""
    tables = {name: {} for name in FACTORS}
    for sym, record in records.items():
        account, info = company.account_table(record), record.get("info", {})
        if account.empty or sym not in close.columns:
            continue
        account["dividends"] = account["dividends"].abs().fillna(0)
        known = pd.concat([account.add_prefix("_"), ratios(account)], axis=1)
        known.index = known.index + pd.Timedelta(days=PUBLISH_DAYS)
        steps = known.index.union(dates)
        at = known.reindex(steps).ffill().loc[dates]
        latest = pd.Series(known.index, index=known.index).reindex(steps).ffill().loc[dates]
        age = (dates - pd.DatetimeIndex(latest)).days
        at.loc[~(age < STALE_DAYS - PUBLISH_DAYS)] = np.nan
        # Some IT exporters report in dollars, which can't be compared with a rupee price.
        if info.get("marketCap") and info.get("financialCurrency", "INR") == "INR":
            path = close[sym].ffill()
            market = info["marketCap"] * path.reindex(dates) / path.iloc[-1]
            for name, item in VALUE.items():
                at[name] = at["_" + item] / market
            worth = market + at["_debt"].fillna(0) - at["_cash"].fillna(0)
            at["Cheap on EBITDA"] = at["_ebitda"] / worth.where(worth > 0)
        for name in FACTORS:
            if name in at:
                tables[name][sym] = at[name]
    return {name: pd.DataFrame(t, index=dates).reindex(columns=close.columns) for name, t in tables.items() if t}
