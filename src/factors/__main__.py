"""Factor study: which technical and fundamental factors went with better returns.

Run:
    python -m src.factors    # tests long-term and day-to-day factors separately
"""
from __future__ import annotations

import pandas as pd

from src.factors import fundamental, study, technical
from src.leaders import backtest, data
from src.utils.logger import log

LONG_HOLDS = {"6 months": 126, "12 months": 252}
SHORT_HOLDS = {"1 day": 1, "5 days": 5, "10 days": 10}


def _show(title: str, table: pd.DataFrame) -> None:
    out = table.copy()
    for c in ["lead", "beat", "gap", "gap_first", "gap_second"]:
        out[c] = (out[c] * 100).round(2)
    out["t"], out["stocks"] = out["t"].round(1), out["stocks"].round()
    print(f"\n=== {title}\n{out.sort_values(['hold', 't'], ascending=[True, False]).to_string(index=False)}")


def main() -> None:
    members = data.index_members()
    prices = data.price_history([*members.index, *data.listed_symbols()],
                                ("Open", "High", "Low", "Close", "Volume"))
    close = prices["Close"]
    turnover = (close * prices["Volume"]).rolling(126, min_periods=60).mean()
    eligible = close.shift(252).notna() & close.ffill(limit=5).notna()
    start = close.index[-1] - pd.DateOffset(years=backtest.TEST_YEARS)
    months = backtest.month_ends(close.index)
    months = months[months >= start]
    weeks = close.index[close.index >= start][::5]

    ahead = {h: study.forward_returns(prices, d, next_open=False) for h, d in LONG_HOLDS.items()}
    long_overlap = {h: d // 21 for h, d in LONG_HOLDS.items()}
    results = study.run(technical.long_term(prices), ahead, turnover, eligible, months)
    _show("LONG-TERM TECHNICAL", study.summarise(results, long_overlap))

    soon = {h: study.forward_returns(prices, d, next_open=True) for h, d in SHORT_HOLDS.items()}
    results = study.run(technical.day_to_day(prices), soon, turnover, eligible, weeks)
    short_overlap = {h: max(1, -(-d // 5)) for h, d in SHORT_HOLDS.items()}
    _show("DAY-TO-DAY TECHNICAL", study.summarise(results, short_overlap))

    recent = months[months >= close.index[-1] - pd.DateOffset(months=42)]
    used = set()
    for day in recent:
        used |= set(backtest.size_groups(turnover.loc[day].where(eligible.loc[day])).index)
    log.info(f"Downloading company accounts for {len(used)} stocks")
    accounts, info = fundamental.download(sorted(used))
    years = pd.Series([t.index.max().year for t in accounts.values()]).value_counts().to_dict()
    log.info(f"Latest report year: {years}; reports per stock: "
             f"{pd.Series([len(t) for t in accounts.values()]).value_counts().to_dict()}; "
             f"currency: {pd.Series([i.get('financialCurrency') for i in info.values()]).value_counts().to_dict()}")
    values = fundamental.history(accounts, info, close, recent)
    log.info("Share of stocks with each figure: " + ", ".join(
        f"{n} {t[sorted(used)].iloc[-1].notna().mean():.0%}" for n, t in values.items()))
    results = study.run(values, ahead, turnover, eligible, recent)
    _show("LONG-TERM FUNDAMENTAL", study.summarise(results, long_overlap, short_history=True))
    fields = pd.Series([k for i in info.values() for k, v in i.items() if v is not None]).value_counts() / len(info)
    log.info("Company info fields: " + ", ".join(f"{k} {v:.0%}" for k, v in fields.items() if v > 0.4))


if __name__ == "__main__":
    main()
