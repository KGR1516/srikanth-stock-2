"""Ranks today's stocks on the price signals that held up in the 10-year test.

The test is run by `python -m src.factors`, which saves its results in
config/day_signals.json. This module only applies them; it chooses nothing itself.
"""
from __future__ import annotations

import json

import pandas as pd

from config import settings
from src.factors import study
from src.utils.logger import log

HOLD = study.DAY_TO_DAY.main_hold
# The groups are by rupees traded, not company value, so the report must not call them caps.
GROUP_NAMES = {"Large": "100 most-traded stocks", "Mid": "Next 150 by trading", "Small": "Next 250 by trading"}


def evidence() -> dict | None:
    """Saved test results, or None when the test has not been run."""
    try:
        return json.loads(settings.DAY_SIGNALS.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning(f"No tested day-to-day signals ({e}); run python -m src.factors")
        return None


def verdict(found: dict) -> tuple[str, str]:
    """(short verdict, explanation) for the combined signals in the half they were not chosen on."""
    if HOLD not in found["combined"]:
        return "NOT SUPPORTED", f"No price signal passed the test over {HOLD}, so there are no tested picks."
    row, cost = found["combined"][HOLD]["odds"][study.TOGETHER], found["cost"]
    if row["lead_low"] > cost:
        word, meaning = "SUPPORTED", "That lead is larger than luck and costs."
    elif row["lead"] > cost:
        word, meaning = "WEAK", "Costs are covered on average, but the range is too wide to rule out luck."
    elif row["lead_low"] > 0:
        word, meaning = "REAL BUT TOO SMALL", "The lead is probably real, but trading costs use it up."
    else:
        word, meaning = "NOT SUPPORTED", "That does not cover the cost of trading."
    return word, (
        f"In {row['dates']:.0f} past weeks the signals had not seen, the 10 best of each group returned "
        f"{row['lead'] * 100:+.2f}% against typical stocks over {HOLD}, before about {cost * 100:.2f}% of costs "
        f"(95% range {row['lead_low'] * 100:+.2f}% to {row['lead_high'] * 100:+.2f}%). {meaning} "
        f"{row['beat'] * 100:.0f}% of the picks beat a typical stock; luck is 50%.")


def rank(raw: pd.DataFrame, found: dict | None) -> pd.DataFrame:
    """Best 10 stocks of each size today: symbol, size, day_rank, day_score (0-1)."""
    empty = pd.DataFrame(columns=["symbol", "size", "day_rank", "day_score"])
    if not found or HOLD not in found["combined"] or "signals" not in raw.columns:
        return empty
    chosen = found["combined"][HOLD]["signals"]
    # The test used stocks with a year of history, grouped by traded value; so does this.
    known = raw[raw["avg_turnover"].notna() & (raw["bar_date"] == raw["bar_date"].mode().iloc[0])].set_index("symbol")
    values = pd.DataFrame(known["signals"].to_dict()).T
    groups = study.size_groups(known["avg_turnover"].astype(float))
    score = study.score_now({name: values[name] for name in chosen}, chosen, groups).dropna()
    picks = [score[groups[score.index] == size].nlargest(study.PICKS) for size in study.GROUP_SIZES]
    rows = [(sym, size, place, value) for size, best in zip(study.GROUP_SIZES, picks)
            for place, (sym, value) in enumerate(best.items(), start=1)]
    return pd.DataFrame(rows, columns=empty.columns)


def table(found: dict, meanings: dict[str, str]) -> pd.DataFrame:
    """Every signal with its result for each holding period, strongest first."""
    tests = pd.DataFrame(found["signals"])
    chosen = found["combined"].get(HOLD, {}).get("signals", {})
    main = tests[tests["hold"] == HOLD].sort_values("t", ascending=False).set_index("factor")
    out = pd.DataFrame({
        "Signal": main.index, "What it means": main.index.map(meanings), "Better when": main["better"].str.lower(),
        "In the tested score": ["Yes" if s in chosen else "" for s in main.index]})
    for hold in study.DAY_TO_DAY.holds:
        t = tests[tests["hold"] == hold].set_index("factor").reindex(main.index)
        out[f"Result, {hold}"] = t["verdict"]
        out[f"Best fifth's lead, {hold} %"] = (t["lead"] * 100).round(2)
    return out.reset_index(drop=True)
