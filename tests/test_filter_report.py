import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from filter_report import split


def test_split_drops_failed_extended_weak_and_missing_volume():
    rows = [
        ("GOOD", "BUY", "Solid", "Held", 3.0),
        ("FAILED", "BUY", "Failed", "Failed", 6.0),
        ("WEAK", "BUY NOW", "Solid", "Held", 2.99),
        ("EXTENDED", "BUY", "Extended", "Held", 9.0),
        ("NOVOL", "BUY", "Solid", "Held", None),
        ("WATCH", "WATCH", "Solid", "Held", 9.0),
    ]
    df = pd.DataFrame(rows, columns=["symbol", "action", "setup_type", "live_status", "volume_x"])
    df["final_score"] = 70
    kept, dropped = split(df)
    assert list(kept["symbol"]) == ["GOOD"]
    assert dict(zip(dropped["symbol"], dropped["reason"])) == {
        "FAILED": "failed breakout", "WEAK": "weak volume", "NOVOL": "weak volume",
        "EXTENDED": "extended"}


def test_split_handles_no_buys():
    df = pd.DataFrame(columns=["symbol", "action", "setup_type", "live_status", "volume_x", "final_score"])
    kept, dropped = split(df)
    assert kept.empty and dropped.empty
