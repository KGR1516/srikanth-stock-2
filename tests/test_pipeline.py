"""Offline tests: no network, synthetic rows only. Run: python -m pytest"""
import openpyxl
import numpy as np
import pandas as pd
import pytest

from config import settings
from src.data import nse_fetcher
from src.reports import excel_generator
from src.scorer import true_quality
from src.screener import breakout_engine


def _row(**overrides):
    row = dict(
        symbol="AAA", close=100.5, prev_close=99.0, breakout_level=100.0, rsi=60.0,
        volume_x=6.0, turnover_cr=150.0, ema50=95.0, ema200=90.0, macd_hist=1.0,
        adx=30.0, rel_strength=5.0, confluence_score=70.0,
    )
    return {**row, **overrides}


def _scored(*rows):
    detected = breakout_engine.detect_breakouts(pd.DataFrame(rows))
    return true_quality.score(breakout_engine.screen(detected))


@pytest.mark.parametrize("overrides, expected", [
    ({}, "Strong Fresh"),
    ({"close": 101.5}, "Fresh"),
    ({"close": 102.5, "rsi": 72, "volume_x": 3}, "Solid"),
    ({"rsi": 78}, "Extended"),
    ({"volume_x": 1}, "Extended"),
    ({"close": 98}, "Failed"),
])
def test_setup_type(overrides, expected):
    df = breakout_engine.detect_breakouts(pd.DataFrame([_row(**overrides)]))
    assert df.loc[0, "setup_type"] == expected


def test_weights_sum_to_100():
    assert sum(settings.WEIGHTS.values()) == 100


def test_screen_drops_penny_and_illiquid():
    df = _scored(_row(), _row(symbol="PENNY", close=10), _row(symbol="THIN", turnover_cr=1))
    assert df["symbol"].tolist() == ["AAA"]


def test_score_penalty_and_rank():
    df = _scored(_row(symbol="BAD", close=98.0), _row(symbol="GOOD"))
    assert df["symbol"].tolist() == ["GOOD", "BAD"]
    assert df["true_rank"].tolist() == [1, 2]
    assert df["penalty"].tolist() == [0, settings.PENALTY_FAILED]


def test_missing_confluence_scores_neutral():
    df = _scored(_row(confluence_score=None))
    assert df.loc[0, "confluence"] == settings.WEIGHTS["confluence"] / 2


def test_fundamentals_only_touch_rows_that_have_them():
    df = _scored(_row(symbol="A", rsi=70.0), _row(symbol="B", rsi=70.0))
    before = df.set_index("symbol")["final_score"]
    extra = pd.DataFrame({"symbol": ["A"], "roe": [0.30], "debt_to_equity": [10.0],
                          "earnings_growth": [0.2], "pe_ratio": [20.0]})
    after = true_quality.apply_fundamental_adjustment(
        df.merge(extra, on="symbol", how="left")).set_index("symbol")
    assert after.loc["A", "final_score"] == min(100, before["A"] + 10)
    assert after.loc["B", "final_score"] == before["B"]


def test_snapshot_breakout_level_excludes_today(monkeypatch):
    monkeypatch.setattr(settings, "USE_ALL_INDICATORS", False)
    monkeypatch.setattr(nse_fetcher, "_nifty_lookback_return", lambda: 0.0)
    close = np.linspace(100, 150, 250)
    close[-1] = 200
    bars = pd.DataFrame(
        {"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1e6},
        index=pd.bdate_range(end="2026-01-30", periods=250),
    )
    row = nse_fetcher._snapshot("AAA", bars)
    assert row["breakout_level"] == round(close[-2], 2)
    assert row["close"] == 200


@pytest.mark.parametrize("rows", [[_row()], [_row(close=1)]], ids=["one-row", "empty-scan"])
def test_report_has_all_sheets(tmp_path, rows):
    path = excel_generator.generate_report(_scored(*rows), tmp_path)
    assert openpyxl.load_workbook(path).sheetnames == [
        "Master Scan", "Actionable Trades", "Top Picks", "Score Breakdown",
        "Pre-Market Checklist", "Summary",
    ]
