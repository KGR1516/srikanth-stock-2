"""Tests simple stock-picking rules on past data and picks the one to use.

Each month-end, every rule picks its 10 best stocks in each size group using only
prices known on that day. The first half of the months chooses the rule. The second
half, which played no part in the choice, gives the odds shown in the report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PICKS = 10
TEST_YEARS = 10
GROUP_SIZES = {"Large": 100, "Mid": 150, "Small": 250}
ALL = "All 30"
HORIZONS = {"1 month": 21, "3 months": 63, "6 months": 126, "12 months": 252}
CHOOSE_ON = "6 months"

RULES = {
    "12-month strength": "highest rise over 12 months, ignoring the latest month",
    "6-month strength": "highest rise over 6 months, ignoring the latest month",
    "Steady strength": "highest 6 and 12-month rise for the size of its daily swings",
    "Near 52-week high": "closest to its highest price in a year",
    "3-year strength": "highest rise over 3 years",
    "Low volatility": "smallest daily swings over a year",
}


def signals(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Score of every stock on every day under each rule; higher is better."""
    close = close.ffill(limit=5)
    up12 = close.shift(21) / close.shift(252) - 1
    up6 = close.shift(21) / close.shift(126) - 1
    swings = close.pct_change(fill_method=None).rolling(252, min_periods=200).std() * np.sqrt(252)
    return {
        "12-month strength": up12,
        "6-month strength": up6,
        "Steady strength": (up12 + up6) / swings,
        "Near 52-week high": close / close.rolling(252, min_periods=200).max(),
        "3-year strength": close / close.shift(756) - 1,
        "Low volatility": -swings,
    }


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of every completed month."""
    days = pd.Series(index, index=index).groupby(index.to_period("M")).max()
    return pd.DatetimeIndex(days.iloc[:-1])


def size_groups(turnover: pd.Series) -> pd.Series:
    """Large / Mid / Small by rank of traded value: past index membership is not public."""
    ranked = turnover.dropna().sort_values(ascending=False).index[:sum(GROUP_SIZES.values())]
    names = np.repeat(list(GROUP_SIZES), list(GROUP_SIZES.values()))
    return pd.Series(names[:len(ranked)], index=ranked)


def run(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """One row per rule, group, holding period and month-end."""
    scores = signals(close)
    turnover = (close * volume).rolling(126, min_periods=60).mean()
    held = close.ffill()  # a share that stops trading keeps its last price
    ahead = {name: held.shift(-days) / held - 1 for name, days in HORIZONS.items()}
    # A stock needs a year of history and a recent price to be considered at all.
    eligible = scores["12-month strength"].notna() & close.ffill(limit=5).notna()

    dates = month_ends(close.index)
    dates = dates[dates >= close.index[-1] - pd.DateOffset(years=TEST_YEARS)]
    rows = []
    for day in dates:
        groups = size_groups(turnover.loc[day].where(eligible.loc[day]))
        for size in GROUP_SIZES:
            members = groups.index[groups == size]
            if len(members) < GROUP_SIZES[size]:
                continue
            future = np.column_stack([ahead[name].loc[day, members] for name in HORIZONS])
            done = ~np.isnan(future).all(axis=0)  # holding periods that have finished
            future, names = future[:, done], [n for n, d in zip(HORIZONS, done) if d]
            typical, middle = future.mean(axis=0), np.median(future, axis=0)
            typical_gain = (future > 0).mean(axis=0)
            for rule in RULES:
                picks = scores[rule].loc[day, members].dropna().nlargest(PICKS).index
                if len(picks) < PICKS:
                    continue
                got = future[members.get_indexer(picks)]
                beat, gain = (got > middle).mean(axis=0), (got > 0).mean(axis=0)
                rows += zip([rule] * len(names), [size] * len(names), names, [day] * len(names),
                            got.mean(axis=0), typical, beat, gain, typical_gain)
    out = pd.DataFrame(rows, columns=["rule", "group", "hold", "date", "picks", "typical",
                                      "beat", "gain", "typical_gain"])
    # Average the three groups, for months where all three exist.
    keys = ["rule", "hold", "date"]
    whole = out[out.groupby(keys)["group"].transform("size") == len(GROUP_SIZES)]
    overall = whole.drop(columns="group").groupby(keys, as_index=False).mean().assign(group=ALL)
    return pd.concat([out, overall], ignore_index=True)


def split(results: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Label months 'choose' or 'check', leaving out holding periods that span both."""
    dates = pd.DatetimeIndex(sorted(results["date"].unique()))
    middle = dates[len(dates) // 2]
    start = index.get_indexer(results["date"])
    ends_by = start + results["hold"].map(HORIZONS).to_numpy()
    results = results.copy()
    results["half"] = np.where(results["date"] >= middle, "check",
                               np.where(ends_by <= index.get_loc(middle), "choose", "overlap"))
    return results[results["half"] != "overlap"]


def _error(values: np.ndarray, months: int) -> float:
    """Standard error of a mean of overlapping monthly results (Newey-West)."""
    n, dev = len(values), values - values.mean()
    var = dev @ dev / n
    for lag in range(1, min(months, n)):
        var += 2 * (1 - lag / months) * (dev[lag:] @ dev[:-lag]) / n
    return float(np.sqrt(max(var, 0) / n))


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Average result per half, rule, group and holding period, with 95% ranges."""
    rows = []
    for key, g in results.sort_values("date").groupby(["half", "rule", "group", "hold"]):
        months = HORIZONS[key[3]] // 21
        extra = (g["picks"] - g["typical"]).to_numpy()
        error, beat_error = _error(extra, months), _error(g["beat"].to_numpy(), months)
        beat = g["beat"].mean()
        rows.append((*key, len(g), g["picks"].mean(), g["typical"].mean(), extra.mean(),
                     extra.mean() - 1.96 * error, extra.mean() + 1.96 * error,
                     beat, max(0.0, beat - 1.96 * beat_error), min(1.0, beat + 1.96 * beat_error),
                     g["gain"].mean(), g["typical_gain"].mean()))
    return pd.DataFrame(rows, columns=[
        "half", "rule", "group", "hold", "months", "picks", "typical", "extra", "extra_low",
        "extra_high", "beat", "beat_low", "beat_high", "gain", "typical_gain",
    ]).set_index(["half", "rule", "group", "hold"]).sort_index()


def choose_rule(summary: pd.DataFrame) -> str:
    """Rule with the best average lead over typical stocks in the first half."""
    return summary["extra"].xs(("choose", ALL, CHOOSE_ON), level=("half", "group", "hold")).idxmax()


def verdict(summary: pd.DataFrame, rule: str) -> str:
    """How far the unseen half supports the chosen rule."""
    row = summary.loc[("check", rule, ALL, CHOOSE_ON)]
    if row["extra_low"] > 0:
        return "SUPPORTED"
    return "WEAK" if row["extra"] > 0 else "NOT SUPPORTED"
