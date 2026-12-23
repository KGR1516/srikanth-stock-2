"""Factor study: which technical and fundamental factors went with better returns.

Run:
    python -m src.factors    # tests long-term and day-to-day factors separately
"""
from __future__ import annotations

import pandas as pd

from src.data import company
from src.factors import fundamental, study, technical
from src.leaders import backtest, data
from src.utils.logger import log


def _show(title: str, table: pd.DataFrame, share: list[str]) -> None:
    out = table.copy()
    out[share] = (out[share] * 100).round(2)
    print(f"\n=== {title}\n{out.round(1 if 't' in out else 2).to_string()}")


def _factors(title, results, style, short=False):
    table = study.summarise(results, style.overlap(), short_history=short)
    share = ["lead", "beat", "gap", "gap_first", "gap_second"]
    table[share] *= 100
    print(f"\n=== {title}\n" + table.sort_values(["hold", "t"], ascending=[True, False]).to_string(
        index=False, float_format=lambda x: f"{x:.2f}"))


def _combined(name, scores, results, ahead, style, turnover, eligible, dates):
    """Choose on the first half, then show how the 10 best of each size did in the second."""
    later = dates[len(dates) // 2:]
    for hold in style.holds:
        chosen = study.choose(results, style, hold, dates)
        print(f"\n--- {name}: chosen on the first half for {hold}: {chosen}")
        if chosen:
            score = study.combine(scores, chosen, turnover, eligible, later)
            table = study.odds(study.test_picks(score, {hold: ahead[hold]}, turnover, eligible, later), style)
            _show(f"{name}, 10 best per size, unseen half", table, [c for c in table if c != "dates"])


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
    weeks = close.index[close.index >= start][::study.DAY_TO_DAY.step]

    for style, build, dates in ((study.LONG_TERM, technical.long_term, months),
                                (study.DAY_TO_DAY, technical.day_to_day, weeks)):
        ahead = {h: study.forward_returns(prices, d, style.next_open) for h, d in style.holds.items()}
        scores = build(prices)
        results = study.run(scores, ahead, turnover, eligible, dates)
        _factors(f"{style.name} TECHNICAL", results, style)
        _combined(style.name, scores, results, ahead, style, turnover, eligible, dates)

    style = study.LONG_TERM
    recent = months[months >= close.index[-1] - pd.DateOffset(months=42)]
    used = set()
    for day in recent:
        used |= set(backtest.size_groups(turnover.loc[day].where(eligible.loc[day])).index)
    records = company.get(sorted(used), ("accounts", "info"))
    infos = [r["info"] for r in records.values() if r.get("info")]
    log.info(f"Currency: {pd.Series([i.get('financialCurrency') for i in infos]).value_counts().to_dict()}")
    log.info("Info fields: " + ", ".join(f"{k} {sum(k in i for i in infos) / max(1, len(infos)):.0%}" for k in company.INFO))
    values = fundamental.history(records, close, recent)
    log.info("Share of stocks with each figure: " + ", ".join(
        f"{n} {t[sorted(used)].iloc[-1].notna().mean():.0%}" for n, t in values.items()))
    ahead = {h: study.forward_returns(prices, d, False) for h, d in style.holds.items()}
    results = study.run(values, ahead, turnover, eligible, recent)
    _factors("Long-term FUNDAMENTAL", results, style, short=True)


if __name__ == "__main__":
    main()
