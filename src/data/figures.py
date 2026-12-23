"""Turns saved company data into checked figures for the daily scan.

Ratios are worked out from the yearly accounts where possible and compared with Yahoo's
own numbers. Anything missing, disagreeing or old is said in "figures_check"; nothing is
guessed or filled in.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.data import company, ratios
from src.utils import session

CRORE = 1e7
DISAGREE = 0.15  # Yahoo's return on equity may differ from the accounts by this much
OLD_DAYS = 14

# Column in the report: (heading, what it means). "%" headings hold fractions x 100.
FIGURES = {
    "market_cap_cr": ("Market value, crore", "What the whole company costs"),
    "pe_ratio": ("P/E", "Price for each rupee of yearly profit"),
    "forward_pe": ("Forward P/E", "Price for each rupee of next year's expected profit"),
    "pb_ratio": ("P/B", "Price for each rupee of net worth"),
    "ps_ratio": ("P/S", "Price for each rupee of sales"),
    "ev_ebitda": ("EV/EBITDA", "Market value plus net debt against operating cash profit"),
    "peg_ratio": ("PEG", "P/E divided by expected profit growth"),
    "fcf_yield": ("Free cash flow yield %", "Spare cash as a share of market value"),
    "dividend_yield": ("Dividend yield %", "Yearly dividends as a share of market value"),
    "roe": ("Return on equity %", "Profit for each rupee of shareholders' money"),
    "roce": ("Return on capital %", "Operating profit for each rupee of long-term capital"),
    "roa": ("Return on assets %", "Profit for each rupee of assets"),
    "gross_margin": ("Gross margin %", "Sales left after direct costs"),
    "operating_margin": ("Operating margin %", "Operating profit from sales"),
    "profit_margin": ("Net margin %", "Final profit from sales"),
    "revenue_growth": ("Sales growth, latest quarter %", "Against the same quarter a year ago"),
    "earnings_growth": ("Profit growth, latest quarter %", "Against the same quarter a year ago"),
    "sales_growth_year": ("Sales growth, last year %", "Latest yearly report against the one before"),
    "profit_growth_year": ("Profit growth, last year %", "Latest yearly report against the one before"),
    "sales_growth_3y": ("Sales growth, 3 years a year %", "Average yearly growth"),
    "profit_growth_3y": ("Profit growth, 3 years a year %", "Average yearly growth"),
    "debt_ratio": ("Debt to equity", "Borrowings for each rupee of shareholders' money"),
    "interest_cover": ("Interest cover", "Times operating profit covers interest"),
    "current_ratio": ("Current ratio", "Short-term assets against short-term bills"),
    "cash_conversion": ("Cash conversion", "Cash received for each rupee of profit"),
    "free_cash_cr": ("Free cash flow, crore", "Cash left after investment"),
    "new_shares": ("New shares issued %", "Growth in share count, which dilutes owners"),
    "piotroski": ("Piotroski score", "0-9 checklist of profit, cash, debt and efficiency"),
    "promoter_holding": ("Insider holding %", "Share owned by promoters and insiders"),
    "institution_holding": ("Institution holding %", "Share owned by funds and institutions"),
    "analyst_upside": ("Analyst target upside %", "Average target price against today's price"),
    "analysts": ("Analysts", "Number of analysts behind the target"),
}
# These mean little for banks and lenders, whose business is borrowing and lending.
NOT_FOR_LENDERS = {"roce", "gross_margin", "ev_ebitda", "debt_ratio", "interest_cover", "current_ratio",
                   "cash_conversion", "free_cash_cr", "fcf_yield", "operating_margin", "ps_ratio"}
OPTIONAL = {"forward_pe", "peg_ratio", "analyst_upside", "analysts", "dividend_yield"}  # often not published

CHECKS = {
    "return on equity 15%+": lambda f: f["roe"] >= 0.15,
    "return on capital 15%+": lambda f: f["roce"] >= 0.15,
    "makes a profit": lambda f: f["profit_margin"] > 0,
    "sales growing 10%+": lambda f: f["sales_growth_year"] >= 0.10,
    "profit growing 10%+": lambda f: f["profit_growth_year"] >= 0.10,
    "latest quarter's profit up": lambda f: f["earnings_growth"] > 0,
    "debt below equity": lambda f: f["debt_ratio"] <= 1,
    "interest covered 3x": lambda f: f["interest_cover"] >= 3,
    "profit backed by cash": lambda f: f["cash_conversion"] >= 0.8,
    "Piotroski 6+": lambda f: f["piotroski"] >= 6,
    "P/E 60 or less": lambda f: f["pe_ratio"] <= 60,
}
NEEDS = {
    "return on equity 15%+": "roe", "return on capital 15%+": "roce", "makes a profit": "profit_margin",
    "sales growing 10%+": "sales_growth_year", "profit growing 10%+": "profit_growth_year",
    "latest quarter's profit up": "earnings_growth", "debt below equity": "debt_ratio",
    "interest covered 3x": "interest_cover", "profit backed by cash": "cash_conversion",
    "Piotroski 6+": "piotroski", "P/E 60 or less": "pe_ratio",
}


def _first(*values) -> float:
    """First usable number, else unknown."""
    for v in values:
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            return v
    return np.nan


def _over(a: float, b: float) -> float:
    return a / b if pd.notna(a) and pd.notna(b) and b > 0 else np.nan


def _yearly(series: pd.Series) -> float:
    """Average growth a year between the first and last positive figures, 3 years apart."""
    series = series.dropna()
    if len(series) < 4 or series.iloc[-4] <= 0 or series.iloc[-1] <= 0:
        return np.nan
    return (series.iloc[-1] / series.iloc[-4]) ** (1 / 3) - 1


def calculate(record: dict, price: float, today: date) -> dict:
    """All figures for one company, plus how complete and trustworthy they are."""
    info, table = record.get("info", {}), company.account_table(record)
    if len(table) and (pd.Timestamp(today) - table.index[-1]).days > ratios.STALE_DAYS:
        table = table.iloc[:0]
    last = table.iloc[-1] if len(table) else pd.Series(np.nan, index=company.ITEMS)
    ratio = ratios.ratios(table).iloc[-1] if len(table) else ratios.ratios(pd.DataFrame(
        np.nan, index=[pd.Timestamp(today)], columns=company.ITEMS)).iloc[-1]
    rupees = info.get("financialCurrency", "INR") == "INR"
    value = _first(info.get("marketCap"), _first(info.get("sharesOutstanding"), last["shares"]) * price)
    ours = lambda x: x if rupees else np.nan  # noqa: E731 - accounts in dollars can't meet a rupee price
    debt, cash = _first(last["debt"], 0), _first(last["cash"], 0)
    eps = _first(info.get("trailingEps"))
    lender = info.get("sector") == "Financial Services"

    f = {
        "sector": info.get("sector"), "industry": info.get("industry"),
        "market_cap": value, "market_cap_cr": value / CRORE,
        "pe_ratio": _first(ours(_over(price, eps)), info.get("trailingPE"), ours(_over(value, last["profit"]))),
        "forward_pe": _first(info.get("forwardPE")),
        "pb_ratio": _first(ours(_over(value, last["equity"])), info.get("priceToBook") if rupees else None),
        "ps_ratio": _first(ours(_over(value, last["sales"])), info.get("priceToSalesTrailing12Months") if rupees else None),
        "ev_ebitda": _first(ours(_over(value + debt - cash, last["ebitda"])),
                            info.get("enterpriseToEbitda") if rupees else None),
        "peg_ratio": _first(info.get("trailingPegRatio")),
        "fcf_yield": ours(_over(last["free_cash"], value)),
        "dividend_yield": ours(_over(abs(last["dividends"]), value)),
        "roe": _first(ratio["Return on equity"], info.get("returnOnEquity")),
        "roce": ratio["Return on capital"],
        "roa": _first(ratio["Return on assets"], info.get("returnOnAssets")),
        "gross_margin": _first(_over(last["gross"], last["sales"]), info.get("grossMargins")),
        "operating_margin": _first(ratio["Operating margin"], info.get("operatingMargins")),
        "profit_margin": _first(ratio["Net margin"], info.get("profitMargins")),
        "revenue_growth": _first(info.get("revenueGrowth")),
        "earnings_growth": _first(info.get("earningsGrowth")),
        "sales_growth_year": ratio["Sales growth"], "profit_growth_year": ratio["Profit growth"],
        "sales_growth_3y": _yearly(table["sales"]), "profit_growth_3y": _yearly(table["profit"]),
        "debt_ratio": _first(ratio["Debt to equity"], _first(info.get("debtToEquity")) / 100),
        "interest_cover": ratio["Interest cover"],
        "current_ratio": _first(ratio["Current ratio"], info.get("currentRatio")),
        "cash_conversion": ratio["Cash conversion"],
        "free_cash_cr": last["free_cash"] / CRORE if rupees else np.nan,
        "new_shares": ratio["New shares issued"], "piotroski": ratio["Piotroski score"],
        "promoter_holding": _first(info.get("heldPercentInsiders")),
        "institution_holding": _first(info.get("heldPercentInstitutions")),
        "analyst_upside": _over(_first(info.get("targetMeanPrice")), price) - 1,
        "analysts": _first(info.get("numberOfAnalystOpinions")),
    }
    if lender:
        f.update(dict.fromkeys(NOT_FOR_LENDERS, np.nan))
    f["debt_to_equity"] = f["debt_ratio"] * 100  # the scorer expects a percentage, as Yahoo gives it

    results = {name: bool(test(f)) for name, test in CHECKS.items() if pd.notna(f[NEEDS[name]])}
    f["checks_passed"] = f"{sum(results.values())}/{len(results)}" if results else ""
    f["checks_share"] = sum(results.values()) / len(results) if len(results) >= 5 else np.nan
    f["checks_failed"] = ", ".join(name for name, ok in results.items() if not ok)
    f["figures_check"] = _status(f, record, ratio, lender, rupees, today)
    return f


def _status(f: dict, record: dict, ratio: pd.Series, lender: bool, rupees: bool, today: date) -> str:
    """Plain words on what is missing, disagreeing or old."""
    if not record.get("info") and not record.get("accounts"):
        return "No figures from Yahoo"
    notes = []
    expected = [c for c in FIGURES if c not in OPTIONAL and not (lender and c in NOT_FOR_LENDERS)]
    missing = [FIGURES[c][0] for c in expected if pd.isna(f[c])]
    if missing:
        notes.append(f"{len(missing)} missing: " + ", ".join(missing))
    yahoo = _first(record.get("info", {}).get("returnOnEquity"))
    if abs(yahoo - ratio["Return on equity"]) > DISAGREE:
        notes.append(f"Return on equity is {ratio['Return on equity']:.0%} in the yearly accounts "
                     f"but {yahoo:.0%} on Yahoo")
    if not rupees:
        notes.append("accounts are not in rupees, so price ratios from them are left out")
    dates = [record[k] for k in ("info_on", "accounts_on") if k in record]
    limits = {"info_on": OLD_DAYS, "accounts_on": company.MAX_AGE["accounts"] + OLD_DAYS}
    if any((today - date.fromisoformat(record[k])).days > limits[k] for k in limits if k in record):
        notes.append(f"saved on {min(dates)} because Yahoo has not answered since")
    return "; ".join(notes) or "Complete"


def table(prices: pd.Series) -> pd.DataFrame:
    """Checked figures for every symbol in `prices` (symbol -> latest close)."""
    records = company.get(list(prices.index))
    today = session.now_ist().date()
    rows = [{"symbol": s, **calculate(records[s], float(prices[s]), today)} for s in prices.index]
    return pd.DataFrame(rows, columns=None if rows else ["symbol"])
