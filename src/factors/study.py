"""Checks which factors went with better returns afterwards.

On every test date, stocks are ranked on a factor against others of their size, and the
best and worst fifths are followed. A factor counts only if it pointed the same way in
both halves of the period and by more than luck should give.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.leaders.backtest import GROUP_SIZES, size_groups

STRONG, SOME = 3.0, 2.0  # t-values; 3 rather than 2 because dozens of factors are tried


def forward_returns(prices: dict[str, pd.DataFrame], days: int, next_open: bool) -> pd.DataFrame:
    """Return over the next `days`, from today's close or from tomorrow's open."""
    held = prices["Close"].ffill()  # a share that stops trading keeps its last price
    if next_open:
        return held.shift(-days) / prices["Open"].shift(-1).where(lambda x: x > 0) - 1
    return held.shift(-days) / held - 1


def run(scores: dict[str, pd.DataFrame], ahead: dict[str, pd.DataFrame], turnover: pd.DataFrame,
        eligible: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per date, factor and holding period: lead of the top and bottom fifth over the average."""
    rows = []
    for day in dates:
        groups = size_groups(turnover.loc[day].where(eligible.loc[day]))
        members = groups.index
        if len(members) < sum(GROUP_SIZES.values()):
            continue
        table = pd.DataFrame({name: s.loc[day, members] for name, s in scores.items()}).astype(float)
        rank = table.groupby(groups).rank(pct=True, method="average")
        for hold, returns in ahead.items():
            future = returns.loc[day, members].astype(float)
            if future.notna().mean() < 0.5:
                continue  # the holding period has not finished yet
            extra = future - future.groupby(groups).transform("mean")
            beat = (future > future.groupby(groups).transform("median")).where(future.notna())
            for name in table.columns:
                has = rank[name].notna() & extra.notna()
                if has.sum() < 100:
                    continue
                place = rank.loc[has, name]
                top, low = place > 0.8, place <= 0.2
                if table[name].nunique() <= 2:  # yes/no factors
                    top, low = table.loc[has, name] == 1, table.loc[has, name] == 0
                if top.sum() < 3 or low.sum() < 3:
                    continue
                base = extra[has].mean()  # average of the stocks that have this factor
                rows.append((name, hold, day, extra[has][top].mean() - base, extra[has][low].mean() - base,
                             beat[has][top].mean(), beat[has][low].mean(), int(has.sum())))
    return pd.DataFrame(rows, columns=["factor", "hold", "date", "top", "low", "beat_top", "beat_low", "stocks"])


def _t(values: np.ndarray, overlap: int) -> float:
    """t-value of a mean, allowing for overlapping holding periods (Newey-West)."""
    n, dev = len(values), values - values.mean()
    var = dev @ dev / n
    for lag in range(1, min(overlap, n)):
        var += 2 * (1 - lag / overlap) * (dev[lag:] @ dev[:-lag]) / n
    return float(values.mean() / np.sqrt(var / n)) if var > 0 else 0.0


def summarise(results: pd.DataFrame, overlap: dict[str, int], short_history: bool = False) -> pd.DataFrame:
    """One line per factor and holding period with a plain verdict."""
    rows = []
    for (name, hold), g in results.sort_values("date").groupby(["factor", "hold"], sort=False):
        gap = (g["top"] - g["low"]).to_numpy()
        half = len(gap) // 2
        t, first, second = _t(gap, overlap[hold]), gap[:half].mean(), gap[half:].mean()
        high = gap.mean() > 0
        side = "top" if high else "low"
        steady = first * second > 0
        verdict = "No proof"
        if steady and abs(t) >= STRONG and not short_history:
            verdict = "Works"
        elif steady and abs(t) >= SOME:
            verdict = "Some evidence"
        rows.append((name, hold, "High" if high else "Low", g[side].mean(), g["beat_" + side].mean(),
                     abs(gap.mean()), first if high else -first, second if high else -second,
                     abs(t), verdict, len(g), g["stocks"].mean()))
    return pd.DataFrame(rows, columns=["factor", "hold", "better", "lead", "beat", "gap", "gap_first",
                                       "gap_second", "t", "verdict", "dates", "stocks"])
