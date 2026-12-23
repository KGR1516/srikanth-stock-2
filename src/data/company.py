"""Company accounts and key figures from Yahoo, saved between runs.

Yahoo refuses service after too many quick requests, and every refusal makes the library
ask again. So companies are fetched one at a time, with a pause when several fail in a
row, and answers are kept in a file: most runs need only a few new requests, and an older
answer is used when Yahoo has none.
"""
from __future__ import annotations

import json
import time
from datetime import date

import pandas as pd

from config import settings
from src.utils import session
from src.utils.logger import log

MAX_AGE = {"accounts": 30, "info": 3}  # days before a saved answer is refreshed
FAILS_IN_A_ROW, PAUSES, PAUSE_SECONDS = 5, 5, 60

INFO = [
    "longName", "sector", "industry", "financialCurrency", "marketCap", "sharesOutstanding", "trailingEps",
    "bookValue", "trailingPE", "forwardPE", "priceToBook", "trailingPegRatio", "enterpriseToEbitda",
    "priceToSalesTrailing12Months", "returnOnEquity", "returnOnAssets", "grossMargins", "operatingMargins",
    "profitMargins", "revenueGrowth", "earningsGrowth", "debtToEquity", "currentRatio", "freeCashflow",
    "operatingCashflow", "totalRevenue", "ebitda", "totalDebt", "totalCash", "dividendYield", "payoutRatio",
    "heldPercentInsiders", "heldPercentInstitutions", "beta", "targetMeanPrice", "numberOfAnalystOpinions",
    "mostRecentQuarter",
]
ACCOUNTS = {
    "get_income_stmt": {
        "sales": ["TotalRevenue", "OperatingRevenue"], "gross": ["GrossProfit"],
        "operating": ["EBIT", "OperatingIncome", "PretaxIncome"], "ebitda": ["EBITDA", "NormalizedEBITDA"],
        "interest": ["InterestExpense"], "profit": ["NetIncomeCommonStockholders", "NetIncome"]},
    "get_balance_sheet": {
        "assets": ["TotalAssets"], "current_assets": ["CurrentAssets"], "current_bills": ["CurrentLiabilities"],
        "debt": ["TotalDebt"], "long_debt": ["LongTermDebt"], "equity": ["StockholdersEquity", "CommonStockEquity"],
        "cash": ["CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalents"],
        "shares": ["OrdinarySharesNumber", "ShareIssued"]},
    "get_cash_flow": {
        "operating_cash": ["OperatingCashFlow", "CashFlowFromContinuingOperatingActivities"],
        "free_cash": ["FreeCashFlow"], "dividends": ["CashDividendsPaid", "CommonStockDividendPaid"]},
}
ITEMS = [item for part in ACCOUNTS.values() for item in part]


def _fetch_accounts(ticker) -> dict:
    """{year end: {item: value}} from the yearly statements."""
    columns = {}
    for call, items in ACCOUNTS.items():
        raw = getattr(ticker, call)(freq="yearly")
        for item, names in items.items():
            series = pd.Series(dtype=float)
            for name in names:
                if name in raw.index:
                    series = series.combine_first(pd.to_numeric(raw.loc[name], errors="coerce"))
            columns[item] = series
    table = pd.DataFrame(columns).dropna(how="all")
    return {f"{pd.Timestamp(day):%Y-%m-%d}": row.dropna().to_dict() for day, row in table.iterrows()}


def _fetch_info(ticker) -> dict:
    info = ticker.get_info() or {}
    if not info.get("marketCap"):
        return {}
    return {k: info[k] for k in INFO if info.get(k) not in (None, "", "Infinity", "NaN")}


def _load() -> dict:
    try:
        return json.loads(settings.COMPANY_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(saved: dict) -> None:
    settings.COMPANY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    settings.COMPANY_CACHE.write_text(json.dumps(saved), encoding="utf-8")


def _refresh(symbols: list[str], part: str, fetch, saved: dict, today: date) -> None:
    """Fetch one part for each symbol that has no recent answer."""
    import yfinance as yf

    def age(sym):
        on = saved.get(sym, {}).get(part + "_on")
        return (today - date.fromisoformat(on)).days if on else 10_000

    todo = [s for s in symbols if age(s) > MAX_AGE[part]]
    if not todo:
        return
    log.info(f"Fetching {part} for {len(todo)} of {len(symbols)} companies")
    hide = yf.config.debug.hide_exceptions
    yf.config.debug.hide_exceptions = False  # otherwise a refusal looks like an empty answer
    row, pauses, asked_again, position = [], 0, set(), 0
    try:
        while position < len(todo):
            sym = todo[position]
            position += 1
            try:
                got = fetch(yf.Ticker(sym + settings.YF_SUFFIX))
            except Exception as e:  # noqa: BLE001
                log.debug(f"{sym}: {part} failed ({type(e).__name__}: {str(e)[:120]})")
                got = None
            if got:
                saved.setdefault(sym, {}).update({part: got, part + "_on": today.isoformat()})
                row = []
                continue
            if sym in asked_again:
                continue  # failed twice, a pause apart: Yahoo has nothing for it
            row.append(sym)
            if len(row) >= FAILS_IN_A_ROW:
                if pauses == PAUSES:
                    log.warning(f"Yahoo keeps refusing; stopped with {len(todo) - position} companies left")
                    break
                pauses += 1
                log.warning(f"{len(row)} companies failed in a row; waiting before asking again")
                time.sleep(PAUSE_SECONDS * pauses)
                asked_again.update(row)
                position, row = position - len(row), []
    finally:
        yf.config.debug.hide_exceptions = hide
        _save(saved)
    missing = [s for s in symbols if part not in saved.get(s, {})]
    log.info(f"Companies with {part}: {len(symbols) - len(missing)}/{len(symbols)}")


def get(symbols: list[str], parts: tuple[str, ...] = ("info", "accounts")) -> dict[str, dict]:
    """{symbol: {"info": {...}, "accounts": {...}, "info_on": date, ...}} with whatever is known."""
    symbols, saved, today = list(dict.fromkeys(symbols)), _load(), session.now_ist().date()
    for part in parts:
        _refresh(symbols, part, {"info": _fetch_info, "accounts": _fetch_accounts}[part], saved, today)
    return {s: saved.get(s, {}) for s in symbols}


def account_table(record: dict) -> pd.DataFrame:
    """One row per yearly report, one column per item."""
    table = pd.DataFrame.from_dict(record.get("accounts", {}), orient="index").reindex(columns=ITEMS)
    table.index = pd.to_datetime(table.index)
    return table.sort_index().astype(float)
