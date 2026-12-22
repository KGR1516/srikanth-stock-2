"""Builds the 6-sheet Excel report: one builder function per sheet."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config import settings
from src.utils.logger import log

_ACTION_FILL = {
    "BUY NOW": "C6EFCE",
    "BUY": "DDEBF7",
    "WATCH": "FFF2CC",
    "AVOID": "FCE4D6",
    "SKIP": "F2F2F2",
}
_HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
_HEADER_FONT = Font(bold=True, color="FFFFFF")

_FUNDAMENTAL_COLS = [
    "sector", "market_cap", "pe_ratio", "roe", "debt_to_equity", "earnings_growth",
]
_MASTER_COLS = [
    "true_rank", "symbol", "close", "breakout_level", "pct_above", "rsi",
    "volume_x", "turnover_cr", "adx", "macd_hist",
    "bb_percent", "atr_pct", "stoch_k", "vwap_dist_pct", "supertrend_dir",
    "confluence_score", "conf_trend", "conf_momentum", "conf_overlap", "conf_volume",
    "rel_strength", "follow_through",
    "setup_type", "live_status", "final_score", "action", "position_size",
    *_FUNDAMENTAL_COLS, "fundamental_bonus",
]
_TOP_PICKS_COLS = [
    "true_rank", "symbol", "action", "final_score", "close",
    "follow_through", "adx", "macd_hist",
]
_BREAKDOWN_COLS = [
    "true_rank", "symbol", "entry_checks", "trend_alignment", "momentum",
    "rsi_health", "proximity", "liquidity", "live_score", "volume",
    "penalty", "final_score",
]
_CHECKLIST = [
    "Confirm index (NIFTY/SENSEX) not gapping down >0.5%",
    "Re-verify live price is still near breakout level",
    "Check for overnight news / results on the stock",
    "Confirm volume interest in pre-open session",
    "Verify no upper-circuit / illiquidity risk",
    "Set stop-loss order at planned level",
    "Size position per capital allocation band",
    "Note target1 / target2 exits",
    "Check sector is not broadly weak today",
    "Log the trade plan before entering",
]


def _session_label() -> str:
    """Classify the current run by IST market-session time."""
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    if ist.hour < 9 or (ist.hour == 9 and ist.minute < 15):
        return "Pre-Market"
    if ist.hour < 15 or (ist.hour == 15 and ist.minute < 30):
        return "Mid-Session"
    return "Post-Close"


def _trade_levels(row: pd.Series) -> dict:
    entry = row["close"]
    stop = round(entry * (1 - settings.STOP_PCT), 2)
    risk = entry - stop
    return {
        "entry": entry,
        "stop": stop,
        "target1": round(entry + settings.R_R_T1 * risk, 2),
        "target2": round(entry + settings.R_R_T2 * risk, 2),
        "rr": settings.R_R_T2,
    }


def _autosize(ws):
    for col in ws.columns:
        width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(width + 2, 40)


def _style_header(ws):
    for cell in ws[1]:
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")


def _write_df(writer, df: pd.DataFrame, sheet: str):
    df.to_excel(writer, sheet_name=sheet, index=False)
    ws = writer.sheets[sheet]
    _style_header(ws)
    _autosize(ws)
    return ws


def _color_actions(ws, action_col_idx: int):
    for r in range(2, ws.max_row + 1):
        action = ws.cell(row=r, column=action_col_idx).value
        fill = _ACTION_FILL.get(action)
        if fill:
            ws.cell(row=r, column=action_col_idx).fill = PatternFill("solid", fgColor=fill)


def _select(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The requested columns that exist, in the requested order."""
    return df[[c for c in cols if c in df.columns]].copy()


# ------------------------------------------------------------ Sheet builders
def _actionable_trades(df: pd.DataFrame) -> pd.DataFrame:
    """BUY / BUY NOW rows with entry, stop and targets."""
    rows = []
    for _, row in df[df["action"].isin(["BUY NOW", "BUY"])].iterrows():
        levels = _trade_levels(row)
        rows.append({
            "true_rank": row["true_rank"], "symbol": row["symbol"],
            "action": row["action"], "final_score": row["final_score"],
            "entry": levels["entry"], "stop": levels["stop"],
            "target1": levels["target1"], "target2": levels["target2"],
            "R:R": levels["rr"], "position_size": row["position_size"],
        })
    if not rows:
        return pd.DataFrame(columns=["symbol", "action", "entry", "stop", "target1", "target2"])
    return pd.DataFrame(rows)


def _top_picks(df: pd.DataFrame) -> pd.DataFrame:
    """Best-scoring rows among those with any fundamental data."""
    fundamentals = [c for c in _FUNDAMENTAL_COLS if c in df.columns]
    cols = _TOP_PICKS_COLS + fundamentals
    if not fundamentals:
        return pd.DataFrame(columns=cols)
    has_data = df[fundamentals].notna().any(axis=1)
    picks = _select(df[has_data], cols)
    if picks.empty:
        return pd.DataFrame(columns=cols)
    return picks.sort_values("final_score", ascending=False).head(settings.TOP_PICKS_N)


def _checklist() -> pd.DataFrame:
    return pd.DataFrame({
        "#": range(1, len(_CHECKLIST) + 1),
        "Pre-Market Check (before 9:15 AM)": _CHECKLIST,
        "Done": [""] * len(_CHECKLIST),
    })


def _summary(df: pd.DataFrame, stamp: str, session: str, n_top_picks: int) -> pd.DataFrame:
    counts = df["action"].value_counts().to_dict()
    metrics = {
        "Scan date": stamp,
        "Total screened": len(df),
        **{action: counts.get(action, 0) for action in _ACTION_FILL},
        "Top symbol": df.iloc[0]["symbol"] if len(df) else "-",
        "Top score": df.iloc[0]["final_score"] if len(df) else "-",
        "Scan session": session,
        "Top picks": n_top_picks,
    }
    return pd.DataFrame({"Metric": list(metrics), "Value": list(metrics.values())})


def generate_report(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Write the workbook for a scored scan and return its path."""
    out_dir = Path(out_dir or settings.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    session = _session_label()
    path = out_dir / f"breakout_scan_{stamp}_{session}.xlsx"

    master = _select(df, _MASTER_COLS)
    top_picks = _top_picks(df)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        ws_master = _write_df(writer, master, "Master Scan")
        if "action" in master.columns:
            _color_actions(ws_master, list(master.columns).index("action") + 1)
        _write_df(writer, _actionable_trades(df), "Actionable Trades")
        _write_df(writer, top_picks, "Top Picks")
        _write_df(writer, _select(df, _BREAKDOWN_COLS), "Score Breakdown")
        _write_df(writer, _checklist(), "Pre-Market Checklist")
        _write_df(writer, _summary(df, stamp, session, len(top_picks)), "Summary")

    log.info(f"Excel report written → {path}")
    return path
