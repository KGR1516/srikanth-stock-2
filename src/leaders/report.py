"""Builds the Top 30 workbook and email from the tested rule and today's prices."""
from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment

from config import settings
from src.leaders import backtest, reasons
from src.reports.excel_generator import _write_df

ODDS = ["6 months", "12 months"]
CAVEATS = [
    "Odds are how often past picks worked, not a promise. Costs and taxes are not deducted.",
    "Companies that were delisted are missing from the test, so real results would have been worse.",
    "The test sorts stocks into large, mid and small by traded value at the time, because past "
    "index membership is not public. The current list uses today's Nifty 100, Midcap 150 and Smallcap 250.",
    "Reasons are Likely or Guessing. Prices and company figures cannot prove why a stock rose.",
    "Educational tool only. Not investment advice.",
]


def pick(close: pd.DataFrame, volume: pd.DataFrame, members: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Today's 10 best index members in each size group under the chosen rule."""
    score = backtest.signals(close)[rule].iloc[-1].rename("score")
    table = members.join(score, how="inner").dropna(subset=["score"])
    parts = []
    for size in backtest.GROUP_SIZES:
        top = table[table["size"] == size].nlargest(backtest.PICKS, "score")
        parts.append(top.assign(rank=range(1, len(top) + 1)))
    picks = pd.concat(parts).rename_axis("symbol")
    days = {s: reasons.biggest_day(close[s], volume[s]) for s in picks.index}
    return picks.join(pd.DataFrame(days, index=["big_day", "big_rise", "big_volume"]).T)


def describe(picks: pd.DataFrame, perf: pd.DataFrame, industries: pd.DataFrame,
             fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Add performance, company figures and reasons to the picks."""
    fundamentals = fundamentals.set_index("symbol").drop(columns=["industry", "sector"], errors="ignore")
    table = picks.join(perf).join(fundamentals.apply(pd.to_numeric, errors="coerce"))
    why = pd.DataFrame([reasons.explain(r, industries) for _, r in table.iterrows()], index=table.index)
    return table.join(why)


def verdict_text(summary: pd.DataFrame, rule: str) -> str:
    row = summary.loc[("check", rule, backtest.ALL, backtest.CHOOSE_ON)]
    result = backtest.verdict(summary, rule)
    meaning = {
        "SUPPORTED": "That lead is larger than luck alone would usually give.",
        "WEAK": "That range includes zero, so the lead could be luck.",
        "NOT SUPPORTED": "Treat this list as a record of what has risen, not a forecast.",
    }[result]
    return (f"{result}: in {row['months']:.0f} months the rule had not seen, its picks returned "
            f"{row['extra'] * 100:+.1f} points vs typical stocks over the next {backtest.CHOOSE_ON} "
            f"(95% range {row['extra_low'] * 100:+.1f} to {row['extra_high'] * 100:+.1f}). {meaning} "
            f"{row['beat'] * 100:.0f}% of the picks beat a typical stock; luck is 50%.")


def odds_text(summary: pd.DataFrame, rule: str, size: str, hold: str) -> str:
    row = summary.loc[("check", rule, size, hold)]
    return (f"{row['beat'] * 100:.0f}% of past picks beat a typical {size.lower()} cap over {hold} "
            f"(range {row['beat_low'] * 100:.0f}-{row['beat_high'] * 100:.0f}%, luck is 50%); "
            f"{row['gain'] * 100:.0f}% rose, against {row['typical_gain'] * 100:.0f}% of all")


def text(table: pd.DataFrame, summary: pd.DataFrame, rule: str, winners: pd.DataFrame,
         as_of: str, note: str) -> str:
    """The email body, also printed to the log."""
    lines = [f"WARNING: {note}\n"] if note else []
    lines += [f"Top 30 on prices of {as_of}", f"Rule: {rule} ({backtest.RULES[rule]})", "",
              verdict_text(summary, rule)]
    for size in backtest.GROUP_SIZES:
        lines += ["", f"{size.upper()} CAPS"] + [odds_text(summary, rule, size, h) for h in ODDS] + [""]
        for sym, r in table[table["size"] == size].iterrows():
            lines.append(f"{r['rank']}. {sym} ({r['industry']}) {r['ret_12m'] * 100:+.0f}% in 12 months. "
                         f"{r['confidence']}: {r['reason']} ({r['evidence']}). Risks: {r['risks']}.")
    lines += ["", "BEST PERFORMERS OF THE LAST 10 YEARS, return a year",
              "Hindsight: these already happened and are not picks."]
    for size, group in winners.groupby("Size", sort=False):
        lines.append(f"{size}: " + ", ".join(
            f"{s} {r:+.0f}%" for s, r in zip(group["Symbol"], group["10-year return a year %"])))
    return "\n".join(lines + ["", *CAVEATS])


def _percent(df: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Rename columns and turn fractions into rounded percentages."""
    out = df[list(columns)].rename(columns=columns)
    share = [c for c in out.columns if c.endswith("%")]
    out[share] = (out[share].astype(float) * 100).round(1)
    return out


def ten_year_winners(perf: pd.DataFrame, members: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """The 10 best 10-year performers per size group. Hindsight: not used to pick stocks."""
    table = members.join(perf, how="inner").dropna(subset=["yearly_10y"])
    table = table.sort_values("yearly_10y", ascending=False).groupby("size", sort=False).head(backtest.PICKS)
    table = table.sort_values(["size", "yearly_10y"], key=lambda c: (
        c.map({s: i for i, s in enumerate(backtest.GROUP_SIZES)}) if c.name == "size" else -c))
    out = _percent(table.rename_axis("symbol").reset_index(), {
        "size": "Size", "symbol": "Symbol", "company": "Company", "industry": "Industry",
        "yearly_10y": "10-year return a year %", "yearly_3y": "3-year return a year %",
        "ret_12m": "12-month return %"})
    return out.assign(**{"In Top 30 now": out["Symbol"].isin(picks.index).map({True: "Yes", False: ""})})


def write(path: Path, table: pd.DataFrame, summary: pd.DataFrame, rule: str, winners: pd.DataFrame,
          industries: pd.DataFrame, as_of: str, note: str) -> Path:
    top = table.reset_index()
    for hold in ODDS:
        odds = summary.xs(("check", rule, hold), level=("half", "rule", "hold"))
        top[f"beat {hold}"] = top["size"].map(odds["beat"])
        top[f"gain {hold}"] = top["size"].map(odds["gain"])
    top = _percent(top, {
        "size": "Size", "rank": "Rank", "symbol": "Symbol", "company": "Company", "industry": "Industry",
        "price": "Price", "reason": "Main reason", "confidence": "Confidence", "evidence": "Evidence",
        "risks": "What could go wrong", "ret_1m": "1-month return %", "ret_6m": "6-month return %",
        "ret_12m": "12-month return %", "yearly_3y": "3-year return a year %",
        "yearly_10y": "10-year return a year %",
        "beat 6 months": "Chance to beat typical, 6 months %", "gain 6 months": "Chance to rise, 6 months %",
        "beat 12 months": "Chance to beat typical, 12 months %",
        "gain 12 months": "Chance to rise, 12 months %"}).round({"Price": 2})
    tests = summary.reset_index()
    tests["half"] = tests["half"].map({"choose": "First half (chose the rule)", "check": "Second half (unseen)"})
    tests["used"] = (tests["rule"] == rule).map({True: "Yes", False: ""})
    tests = _percent(tests, {
        "half": "Period", "rule": "Rule", "used": "Used", "group": "Size", "hold": "Held for",
        "months": "Months tested", "picks": "Picks return %", "typical": "Typical stock return %",
        "extra": "Lead %", "extra_low": "Lead, low %", "extra_high": "Lead, high %",
        "beat": "Beat typical %", "gain": "Rose %", "typical_gain": "All stocks that rose %"})
    about = pd.DataFrame({"About this report": [
        *([f"WARNING: {note}"] if note else []), f"Prices of {as_of}",
        f"Rule used: {rule} ({backtest.RULES[rule]})", verdict_text(summary, rule), *CAVEATS]})
    sector = _percent(industries.reset_index(), {"rank": "Rank", "industry": "Industry",
                                                 "median": "Median 6-month return %"})

    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, df in {"Top 30": top, "About": about, "Test Results": tests,
                          "10-Year Winners": winners,
                          "Industries": sector}.items():
            ws = _write_df(writer, df, sheet)
            ws.freeze_panes = "A2"
            if sheet == "About":
                ws.column_dimensions["A"].width = 120
            for cells in ws.iter_rows(min_row=2):
                for cell in cells:
                    if isinstance(cell.value, str) and len(cell.value) > 40:
                        cell.alignment = Alignment(wrap_text=True, vertical="top")
    return path


def send(body: str, path: Path, as_of: str) -> None:
    """Email the report with the same Gmail secrets the daily scan uses."""
    sender = os.environ["GMAIL_ADDRESS"]
    msg = EmailMessage()
    msg["Subject"] = f"Top 30 stocks - prices of {as_of}"
    msg["From"] = sender
    msg["To"] = os.environ.get("RECIPIENT_EMAIL") or sender
    msg.set_content(body)
    msg.add_attachment(
        path.read_bytes(), maintype="application",
        subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet", filename=path.name)
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(sender, os.environ["GMAIL_APP_PASSWORD"])
        server.send_message(msg)
