"""True Quality scoring — multi-factor 0-100 score with penalties.

Dimensions & max weights live in settings.WEIGHTS (they sum to 100):
  entry_checks 17 | momentum 13 | confluence 15 | trend_alignment 9
  liquidity 9     | relative_strength 9 | rsi_health 8 | proximity 8
  live_status 8   | volume 4
`confluence` is the consensus across the full pandas-ta-classic catalogue
(see indicators.confluence_signals).
Penalties: loss-making -8 (known only once fundamentals are fetched), failed
breakout -15. A stock below its breakout level is never rated above WATCH.
"""
from __future__ import annotations

import pandas as pd

from config import settings


def _scale(value: float, lo: float, hi: float) -> float:
    """Linearly map value in [lo, hi] to [0, 1], clamped."""
    if hi == lo:
        return 0.0
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def _entry_checks(row: pd.Series) -> float:
    """4-check rule: near level, RSI ok, liquid, not penny → 0..25."""
    checks = [row["near_level"], row["rsi_ok"], row["liquid"], row["not_penny"]]
    passed = sum(bool(c) for c in checks)
    return passed / 4 * settings.WEIGHTS["entry_checks"]


def _trend_alignment(row: pd.Series) -> float:
    """Reward stocks trading above a rising 50/200-EMA structure."""
    if row.get("trend_aligned"):
        frac = 1.0
    elif row["close"] > row.get("ema50", row["close"]):
        frac = 0.4
    else:
        frac = 0.0
    return frac * settings.WEIGHTS["trend_alignment"]


def _momentum(row: pd.Series) -> float:
    """Reward MACD bullish momentum confirmed by ADX trend strength."""
    macd_ok = row.get("macd_hist", 0) > 0
    adx_frac = _scale(row.get("adx", 0), settings.MIN_ADX, settings.MIN_ADX + 20)
    frac = (0.5 if macd_ok else 0.0) + 0.5 * adx_frac
    return frac * settings.WEIGHTS["momentum"]


def _relative_strength(row: pd.Series) -> float:
    """Reward stocks outperforming the Nifty 50 over the same lookback window.

    rel_strength (stock return minus Nifty return, in pct points) is computed
    upstream in nse_fetcher. Missing data (None) scores neutral (half marks).
    """
    rs = row.get("rel_strength")
    if rs is None or pd.isna(rs):
        return 0.5 * settings.WEIGHTS["relative_strength"]
    frac = _scale(rs, -5, 15)
    return frac * settings.WEIGHTS["relative_strength"]


def _rsi_health(row: pd.Series) -> float:
    """Lower RSI = more room. Best around 50-60, worse as it climbs to 75."""
    rsi = row["rsi"]
    # full marks at <=55, zero at >=75
    frac = 1 - _scale(rsi, 55, 75)
    return frac * settings.WEIGHTS["rsi_health"]


def _proximity(row: pd.Series) -> float:
    """Closer to the breakout level, on either side, = tighter stop. 0% = best."""
    frac = 1 - _scale(abs(row["pct_above"]), 0, settings.MAX_PCT_ABOVE)
    return max(0.0, frac) * settings.WEIGHTS["proximity"]


def _liquidity(row: pd.Series) -> float:
    """Higher turnover = easier exit. Saturates at ~200 cr."""
    frac = _scale(row["turnover_cr"], settings.MIN_TURNOVER_CR, 200)
    return frac * settings.WEIGHTS["liquidity"]


def _live(row: pd.Series) -> float:
    status = row["live_status"]
    frac = {"Held": 1.0, "Slipped": 0.5, "Failed": 0.0}.get(status, 0.3)
    return frac * settings.WEIGHTS["live_status"]


def _volume(row: pd.Series) -> float:
    frac = _scale(row["volume_x"], settings.MIN_VOLUME_X, 10)
    return frac * settings.WEIGHTS["volume"]


def _confluence(row: pd.Series) -> float:
    """Consensus across the full pandas-ta-classic indicator catalogue.

    `confluence_score` is the share of directional indicators reading bullish
    (0-100), so it maps straight onto the weight. When it is unavailable --
    USE_ALL_INDICATORS off, or too little history for the indicators to settle
    -- the stock is scored neutral on this dimension rather than being pushed
    to the bottom of the ranking for a data gap it isn't responsible for.
    """
    value = row.get("confluence_score")
    if value is None or pd.isna(value):
        return 0.5 * settings.WEIGHTS["confluence"]
    return _scale(float(value), 0, 100) * settings.WEIGHTS["confluence"]


def score_row(row: pd.Series) -> dict:
    components = {
        "entry_checks": round(_entry_checks(row), 1),
        "trend_alignment": round(_trend_alignment(row), 1),
        "momentum": round(_momentum(row), 1),
        "rsi_health": round(_rsi_health(row), 1),
        "proximity": round(_proximity(row), 1),
        "liquidity": round(_liquidity(row), 1),
        "live_score": round(_live(row), 1),
        "volume": round(_volume(row), 1),
        "relative_strength": round(_relative_strength(row), 1),
        "confluence": round(_confluence(row), 1),
    }
    raw = sum(components.values())

    penalty = 0
    if row["live_status"] == "Failed" or row["setup_type"] == "Failed":
        penalty += settings.PENALTY_FAILED

    final = max(0, min(100, round(raw + penalty)))
    components["penalty"] = penalty
    components["final_score"] = final
    return components


def _action_for_row(row: pd.Series) -> tuple[str, str]:
    """Band for the score, capped at WATCH while price is below the breakout level."""
    action, size = settings.action_for(row["final_score"])
    if row["setup_type"] == "Failed" and action in ("BUY NOW", "BUY"):
        return next((a, s) for _, a, s in settings.ACTION_BANDS if a == "WATCH")
    return action, size


def _rank(df: pd.DataFrame) -> pd.DataFrame:
    """Set action and position_size from final_score, then sort and number the rows."""
    verdicts = df.apply(_action_for_row, axis=1)
    df["action"] = verdicts.apply(lambda t: t[0])
    df["position_size"] = verdicts.apply(lambda t: t[1])
    df = df.sort_values("final_score", ascending=False).reset_index(drop=True)
    df["true_rank"] = df.index + 1
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Add component columns, final_score, action, position_size, and rank."""
    empty_cols = [
        "entry_checks", "trend_alignment", "momentum", "rsi_health", "proximity",
        "liquidity", "live_score", "volume", "relative_strength", "confluence", "penalty",
        "final_score", "action", "position_size", "true_rank", "fundamental_bonus",
    ]
    if df.empty:
        df = df.copy()
        for col in empty_cols:
            df[col] = []
        return df

    df = df.copy()
    breakdown = df.apply(score_row, axis=1, result_type="expand")
    return _rank(pd.concat([df, breakdown], axis=1))


def _fundamental_score(row: pd.Series) -> float | None:
    """Best-effort bonus (roughly -3..+10) layered on top of the technical score.

    Only meaningful for rows where fundamentals were actually fetched (the
    top FUNDAMENTALS_TOP_N candidates) — returns None otherwise so callers
    can leave every other row's score untouched.
    """
    roe = row.get("roe")
    debt_eq = row.get("debt_to_equity")
    growth = row.get("earnings_growth")
    pe = row.get("pe_ratio")

    if pd.isna(roe) and pd.isna(debt_eq) and pd.isna(growth) and pd.isna(pe):
        return None

    bonus = 0.0
    if pd.notna(roe):
        bonus += _scale(roe * 100, 5, settings.FUND_ROE_GOOD) * 4
    if pd.notna(debt_eq):
        # yfinance's debtToEquity is roughly a percentage of equity (45 == 45%).
        bonus += (1 - _scale(debt_eq, settings.FUND_DEBT_EQUITY_GOOD, 150)) * 3
    if pd.notna(growth):
        bonus += _scale(growth * 100, 0, settings.FUND_GROWTH_GOOD) * 3
    if pd.notna(pe) and pe > settings.FUND_PE_CAUTION:
        bonus -= 3

    return round(bonus, 1)


def apply_fundamental_adjustment(df: pd.DataFrame) -> pd.DataFrame:
    """Adjust final_score using fundamentals, for rows where they were fetched.

    Adds the fundamentals bonus and applies the loss-making penalty. Fundamentals
    cover only the top candidates and can be missing for any of them, so rows
    without the data keep their technical score.
    """
    if df.empty or "roe" not in df.columns:
        return df

    df = df.copy()
    df["fundamental_bonus"] = df.apply(_fundamental_score, axis=1).astype(float).fillna(0.0)
    margin = pd.to_numeric(df["profit_margin"], errors="coerce")
    loss_penalty = (margin < 0) * settings.PENALTY_LOSS_MAKING
    df["penalty"] = df["penalty"] + loss_penalty
    df["final_score"] = (
        (df["final_score"] + df["fundamental_bonus"] + loss_penalty).clip(0, 100).round().astype(int)
    )
    return _rank(df)
