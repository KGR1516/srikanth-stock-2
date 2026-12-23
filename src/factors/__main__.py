"""Signal study: which day-to-day price signals went with better returns over 10 years.

Run:
    python -m src.factors

Takes about 10 minutes and needs Yahoo. It prints the results and writes them to
config/day_signals.json, which the daily scan reads. Shares are assumed bought at the next
morning's open, because the scan runs after the close.
"""
from __future__ import annotations

import json

import pandas as pd

from config import settings
from src.factors import prices, study, technical

STYLE = study.DAY_TO_DAY
TEST_YEARS = 10


def analyse(history: dict[str, pd.DataFrame]) -> dict:
    """Test every signal, then the combination that passed in the first half, on the second."""
    close = history["Close"]
    turnover = (close * history["Volume"]).rolling(126, min_periods=60).mean()
    eligible = close.shift(252).notna() & close.ffill(limit=5).notna()
    dates = close.index[close.index >= close.index[-1] - pd.DateOffset(years=TEST_YEARS)][::STYLE.step]
    dates = dates[dates >= close.index[260]]
    ahead = {h: study.forward_returns(history, days, STYLE.next_open) for h, days in STYLE.holds.items()}
    values = technical.values(history)
    results = study.run(values, ahead, turnover, eligible, dates)
    later = dates[len(dates) // 2:]
    combined = {}
    for hold in STYLE.holds:
        chosen = study.choose(results, STYLE, hold, dates)
        if not chosen:
            continue
        score = study.combine(values, chosen, turnover, eligible, later)
        odds = study.odds(study.test_picks(score, {hold: ahead[hold]}, turnover, eligible, later), STYLE)
        combined[hold] = {"signals": chosen, "odds": odds.droplevel("hold").round(5).to_dict("index")}
    table = study.summarise(results, STYLE.overlap())
    return {"prices_to": f"{close.index[-1]:%Y-%m-%d}", "from": f"{dates[0]:%Y-%m-%d}", "cost": STYLE.cost,
            "signals": table.round(5).to_dict("records"), "combined": combined}


def main() -> None:
    found = analyse(prices.price_history(prices.listed_symbols(), ("Open", "High", "Low", "Close", "Volume")))
    text = json.dumps(found, indent=1)
    settings.DAY_SIGNALS.write_text(text + "\n", encoding="utf-8")
    print(pd.DataFrame(found["signals"]).to_string(index=False))
    print("RESULT_JSON " + json.dumps(found))


if __name__ == "__main__":
    main()
