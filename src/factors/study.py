"""Checks which factors went with better returns afterwards.

On every test date, stocks are ranked on a factor against others of their size, and the
best and worst fifths are followed. A factor counts only if it pointed the same way in
both halves of the period and by more than luck should give.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STRONG, SOME = 3.0, 2.0  # t-values; 3 rather than 2 because dozens of factors are tried
PICKS = 10
TOGETHER = "All 30"
GROUP_SIZES = {"Large": 100, "Mid": 150, "Small": 250}
MIN_STOCKS = 350  # on a test date; fewer would leave the small group too thin


@dataclass(frozen=True)
class Style:
    """A way of investing: how long shares are held and what a round trip costs."""

    name: str
    holds: dict[str, int]  # trading days
    main_hold: str
    step: int  # trading days between test dates
    next_open: bool  # buy at the next morning's open rather than at the close
    cost: float = 0.0025  # brokerage, taxes and charges for buying and selling once
    bar: float = STRONG  # t-value a factor needs in the first half to join the combined score

    def overlap(self) -> dict[str, int]:
        return {h: max(1, -(-days // self.step)) for h, days in self.holds.items()}


# No signal reached the strong bar on the first half alone, so the lower one decides which
# signals are combined. Whether the combination works is judged only on the second half.
DAY_TO_DAY = Style("Day-to-day", {"1 day": 1, "5 days": 5, "10 days": 10}, "5 days", 5, True, bar=SOME)


def size_groups(turnover: pd.Series) -> pd.Series:
    """Large / Mid / Small by rank of traded value: past index membership is not public."""
    ranked = turnover.dropna().sort_values(ascending=False).index[:sum(GROUP_SIZES.values())]
    names = np.repeat(list(GROUP_SIZES), list(GROUP_SIZES.values()))
    return pd.Series(names[:len(ranked)], index=ranked)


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
        if len(members) < MIN_STOCKS:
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


def choose(results: pd.DataFrame, style: Style, hold: str, dates: pd.DatetimeIndex) -> dict[str, int]:
    """Factors that reached the bar in the first half: {name: 1 if high is better, else -1}."""
    middle, gap = len(dates) // 2, style.overlap()[hold]
    early = results[(results["hold"] == hold) & (results["date"] < dates[middle - gap])]
    table = summarise(early, style.overlap())
    table = table[table["t"] >= style.bar]
    return {r.factor: 1 if r.better == "High" else -1 for r in table.itertuples()}


def combine(scores: dict[str, pd.DataFrame], chosen: dict[str, int], turnover: pd.DataFrame,
            eligible: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Average rank (0-1) of each stock among its size group over the chosen factors."""
    rows = {}
    for day in dates:
        groups = size_groups(turnover.loc[day].where(eligible.loc[day]))
        rows[day] = score_now({n: scores[n].loc[day] for n in chosen}, chosen, groups)
    return pd.DataFrame(rows).T.reindex(columns=turnover.columns)


def score_now(values: dict[str, pd.Series], chosen: dict[str, int], groups: pd.Series) -> pd.Series:
    """Combined score of each stock in `groups`; needs at least half of the factors."""
    table = pd.DataFrame({n: values[n].reindex(groups.index).astype(float) * side for n, side in chosen.items()})
    ranks = table.groupby(groups).rank(pct=True)
    return ranks.mean(axis=1).where(ranks.notna().mean(axis=1) >= 0.5)


def test_picks(score: pd.DataFrame, ahead: dict[str, pd.DataFrame], turnover: pd.DataFrame,
               eligible: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """What the 10 best stocks of each size did next, against typical stocks of that size."""
    rows = []
    for day in dates:
        groups = size_groups(turnover.loc[day].where(eligible.loc[day]))
        for hold, returns in ahead.items():
            for size in GROUP_SIZES:
                members = groups.index[groups == size]
                future = returns.loc[day, members].astype(float).dropna()
                best = score.loc[day, future.index].dropna().nlargest(PICKS).index
                if len(best) < PICKS or len(future) < len(members) / 2:
                    continue
                got = future[best]
                rows.append((size, hold, day, got.mean(), future.mean(), (got > future.median()).mean(),
                             (got > 0).mean(), (future > 0).mean()))
    out = pd.DataFrame(rows, columns=["group", "hold", "date", "picks", "typical", "beat", "gain", "typical_gain"])
    keys = ["hold", "date"]
    whole = out[out.groupby(keys)["group"].transform("size") == len(GROUP_SIZES)]
    together = whole.drop(columns="group").groupby(keys, as_index=False).mean().assign(group=TOGETHER)
    return pd.concat([out, together], ignore_index=True)


test_picks.__test__ = False  # not a pytest test


def odds(tested: pd.DataFrame, style: Style) -> pd.DataFrame:
    """Average result with 95% ranges, per size group and holding period."""
    rows = []
    for (group, hold), g in tested.sort_values("date").groupby(["group", "hold"], sort=False):
        lap = style.overlap()[hold]
        lead = (g["picks"] - g["typical"]).to_numpy()

        def spread(x):
            t = _t(x, lap)
            return 1.96 * abs(x.mean() / t) if t else 0.0

        wide, beat = spread(lead), g["beat"].to_numpy()
        rows.append((group, hold, len(g), g["picks"].mean(), g["typical"].mean(), lead.mean(),
                     lead.mean() - wide, lead.mean() + wide, lead.mean() - style.cost, beat.mean(),
                     max(0.0, beat.mean() - spread(beat)), min(1.0, beat.mean() + spread(beat)),
                     g["gain"].mean(), g["typical_gain"].mean()))
    return pd.DataFrame(rows, columns=[
        "group", "hold", "dates", "picks", "typical", "lead", "lead_low", "lead_high", "after_cost", "beat",
        "beat_low", "beat_high", "gain", "typical_gain"]).set_index(["group", "hold"])
