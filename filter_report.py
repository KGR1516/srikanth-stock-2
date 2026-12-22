"""Filter a breakout scan report down to the stocks worth sizing.

Keeps BUY NOW / BUY rows, then drops failed breakouts, extended setups
and weak volume.
Exits with an error if the report is not from the expected date, so an old
report is never mistaken for today's.

Run:
    python filter_report.py REPORT.xlsx --date 2026-12-22 [--out result.csv]
"""
import argparse
import sys

import pandas as pd

MIN_VOLUME_X = 3.0
COLUMNS = ["symbol", "action", "final_score", "close", "breakout_level", "pct_above",
           "volume_x", "rsi", "atr_pct", "setup_type"]


def scan_date(path) -> str:
    summary = pd.read_excel(path, sheet_name="Summary").set_index("Metric")["Value"]
    return str(summary["Scan date"])[:10]


def split(master: pd.DataFrame, min_volume_x: float = MIN_VOLUME_X):
    """Return (kept, dropped); dropped rows carry a 'reason' column."""
    buys = master[master["action"].isin(["BUY NOW", "BUY"])].copy()
    failed = (buys["setup_type"] == "Failed") | (buys["live_status"] == "Failed")
    extended = buys["setup_type"] == "Extended"
    # Written as "not >=" so that a missing volume is dropped, not kept.
    weak = ~(buys["volume_x"] >= min_volume_x)
    buys["reason"] = [
        "; ".join(t for t, hit in (("failed breakout", f), ("extended", e), ("weak volume", w)) if hit)
        for f, e, w in zip(failed, extended, weak)
    ]
    drop = failed | extended | weak
    kept = buys[~drop].sort_values("final_score", ascending=False)
    return kept.drop(columns="reason"), buys[drop]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("report")
    p.add_argument("--date", required=True, help="expected scan date, YYYY-MM-DD")
    p.add_argument("--out", help="write the kept stocks to this CSV file")
    a = p.parse_args()

    found = scan_date(a.report)
    if found != a.date:
        sys.exit(f"Report is from {found}, expected {a.date}")
    kept, dropped = split(pd.read_excel(a.report, sheet_name="Master Scan"))
    print(f"BUY-rated: {len(kept) + len(dropped)}  kept: {len(kept)}  dropped: {len(dropped)}")
    print(dropped["reason"].value_counts().to_string() if len(dropped) else "")
    print(kept[COLUMNS].to_string(index=False) if len(kept) else "No stock passed today.")
    if a.out:
        kept[COLUMNS].to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
