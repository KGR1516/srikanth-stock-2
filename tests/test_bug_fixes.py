"""Offline tests for bugs found by replaying past scan reports. Yahoo is faked."""
import ssl
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import send_email
from config import settings
from src import main
from src.data import company, nse_fetcher
from src.reports import excel_generator
from src.scorer import true_quality
from src.screener import breakout_engine
from src.utils import indicators, session

FUNDAMENTALS = {
    "sector": "Healthcare", "returnOnEquity": 0.25, "debtToEquity": 10.0, "marketCap": 1e11,
    "earningsGrowth": 0.3, "trailingPE": 20.0, "profitMargins": 0.1,
}


def ist(text):
    return datetime.fromisoformat(text).replace(tzinfo=session.IST)


def snapshot(**changes):
    row = dict(
        symbol="X", bar_date="2026-12-22", close=100.5, prev_close=99.0, breakout_level=100.0,
        rsi=55.0, volume_x=6.0, turnover_cr=250.0, ema50=90.0, ema200=80.0, macd_hist=1.0,
        adx=40.0, rel_strength=16.0, confluence_score=95.0,
    )
    return {**row, **changes}


def scored(*rows):
    return true_quality.score(breakout_engine.screen(breakout_engine.detect_breakouts(pd.DataFrame(rows))))


# ------------------------------------------------------------------ scoring
def test_stock_below_breakout_level_is_never_rated_buy():
    df = scored(snapshot(close=99.9))
    assert df.setup_type[0] == "Failed"
    assert df.final_score[0] >= 65  # the score alone would still say BUY
    assert (df.action[0], df.position_size[0]) == ("WATCH", "Paper trade only")

    df = df.assign(roe=0.25, debt_to_equity=10.0, earnings_growth=0.3, pe_ratio=20.0, profit_margin=0.1)
    df = true_quality.apply_fundamental_adjustment(df)
    assert df.final_score[0] >= 80 and df.action[0] == "WATCH"


def test_far_below_the_level_is_not_near_it():
    above, just_below, far_below = (
        scored(snapshot(close=c)).iloc[0] for c in (100.5, 99.5, 91.0))
    assert above.proximity == just_below.proximity > 0
    assert far_below.proximity == 0
    assert far_below.entry_checks < just_below.entry_checks


def test_loss_making_penalty_is_applied_once_known():
    df = scored(snapshot(symbol="PROFIT"), snapshot(symbol="LOSS"), snapshot(symbol="NODATA"))
    before = df.set_index("symbol").final_score
    df["profit_margin"] = df.symbol.map({"PROFIT": 0.1, "LOSS": -0.1})
    df["roe"] = df["debt_to_equity"] = df["earnings_growth"] = df["pe_ratio"] = None
    after = true_quality.apply_fundamental_adjustment(df).set_index("symbol")
    assert (after.final_score - before).to_dict() == {
        "PROFIT": 0, "LOSS": settings.PENALTY_LOSS_MAKING, "NODATA": 0}
    assert after.penalty["LOSS"] == settings.PENALTY_LOSS_MAKING


# --------------------------------------------------------------- indicators
def test_vwap_is_weighted_by_volume_across_days():
    days = pd.bdate_range("2026-01-01", periods=5, tz="Asia/Kolkata")
    price = pd.Series([10.0, 20, 30, 40, 50], days)
    volume = pd.Series([1.0, 1, 1, 1, 3], days)
    out = indicators.vwap(price, price, price, volume, window=3)
    assert out.isna().tolist() == [True, True, False, False, False]
    assert out.iloc[-1] == pytest.approx((30 + 40 + 3 * 50) / 5)


# ------------------------------------------------------------ session dates
@pytest.mark.parametrize("now, expected", [
    ("2026-10-13T01:38", "2026-10-12"),  # after midnight: Monday's session
    ("2026-10-13T09:15", "2026-10-13"),
    ("2026-10-12T08:45", "2026-10-09"),  # Monday before the open: Friday
    ("2026-10-11T12:00", "2026-10-09"),  # Sunday
])
def test_expected_session(now, expected):
    assert str(session.expected_session(ist(now))) == expected


def test_stale_note_only_when_prices_are_behind():
    df = pd.DataFrame({"bar_date": ["2026-10-09"] * 3 + ["2026-10-08"]})
    assert "Fri 09 Oct 2026, not Mon 12 Oct 2026" in session.stale_note(df, ist("2026-10-13T01:38"))
    assert session.stale_note(df, ist("2026-10-09T20:00")) == ""
    assert session.stale_note(pd.DataFrame(), ist("2026-10-09T20:00")) == ""


@pytest.mark.parametrize("ratio, move, kept", [
    (20.0, 1.195, 60),    # Bosch, 23 Dec 2026: a real 19% rise on the day of a 20-for-1 split and bonus
    (1.5, 1 / 1.5, 20),   # a 1:2 bonus Yahoo did not adjust for
    (1.5, 1.5, 20),       # the same bonus adjusted twice
    (1.5, 0.93, 60),      # a normal fall on a correctly adjusted bonus day
    (0.0, 0.7, 60),       # a crash without any split is real
    (0.0, 0.2, 20),       # impossible under NSE price bands, so a missed split
])
def test_only_wrong_split_adjustments_are_dropped(ratio, move, kept):
    days = pd.bdate_range(end="2026-12-23", periods=60)
    bars = pd.DataFrame({"Close": [50.0] * 40 + [50.0 * move] * 20, "Stock Splits": 0.0}, days)
    bars.iloc[40, 1] = ratio
    assert len(nse_fetcher._after_wrong_split(bars)) == kept


def test_password_is_sent_only_after_gmail_proves_its_identity(monkeypatch, tmp_path):
    steps = []

    class SMTP:
        def __init__(self, host, port, timeout):
            assert timeout

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def starttls(self, context=None):
            assert context and context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
            steps.append("verified")

        def login(self, *_):
            steps.append("password")

        def send_message(self, _):
            steps.append("email")

    monkeypatch.setattr(send_email.smtplib, "SMTP", SMTP)
    monkeypatch.setenv("GMAIL_ADDRESS", "a@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "secret")
    monkeypatch.setattr(sys, "argv", ["send_email.py", "--pattern", str(tmp_path / "*.xlsx")])
    send_email.main()
    assert steps == ["verified", "password", "email"]


# ----------------------------------------------------- whole scan, fake Yahoo
@pytest.fixture
def scan(monkeypatch, tmp_path):
    """Run the real pipeline on generated bars; return (scored, sheets, email)."""
    def run(now, last_bar, info=FUNDAMENTALS, volume=5e6, blank_last=False, busy=None, paid=1.0):
        days = pd.bdate_range(end=last_bar, periods=260, tz="Asia/Kolkata")

        class Ticker:
            def __init__(self, name):
                self.name, self.seed = name, sum(map(ord, name))

            def history(self, **_):
                if busy and busy(self.name):
                    return pd.DataFrame()
                noise = np.random.default_rng(self.seed).normal(0.002, 0.01, len(days))
                close = pd.Series(200 * np.exp(noise.cumsum()), days)
                bars = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                                     "Close": close, "Adj Close": close * paid, "Volume": volume})
                if blank_last:
                    bars.iloc[-1] = np.nan
                return bars

            def get_info(self):
                if info is None:
                    raise RuntimeError("Too Many Requests")
                return info

            def get_income_stmt(self, freq):
                raise RuntimeError("no accounts in this test")

        import yfinance
        monkeypatch.setattr(yfinance, "Ticker", Ticker)
        monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path)
        monkeypatch.setattr(settings, "USE_ALL_INDICATORS", False)
        monkeypatch.setattr(settings, "COMPANY_CACHE", tmp_path / "company.json")
        monkeypatch.setattr(company.time, "sleep", lambda _: None)
        monkeypatch.setattr(session, "now_ist", lambda: ist(now))
        nse_fetcher._nifty_lookback_return.cache_clear()
        df, path = main.run_scan([f"SYM{i}" for i in range(12)])
        mail = send_email.build_message("a@example.com", "b@example.com", path)
        body = mail.get_body().get_content()
        return df, pd.read_excel(path, sheet_name=None), mail["Subject"], " ".join(body.split())
    yield run
    nse_fetcher._nifty_lookback_return.cache_clear()


def test_current_prices_are_dated_without_a_warning(scan):
    _, sheets, subject, body = scan("2026-12-22T22:32", "2026-12-22")
    assert subject == "Breakout Scanner [Post-Close] - report attached"
    assert "Prices as of 2026-12-22" in body and "WARNING" not in body
    assert "Top Picks (technical + fundamental)" in body


def test_blank_latest_bar_is_reported_as_old_prices(scan):
    df, sheets, subject, body = scan("2026-10-13T01:38", "2026-10-12", blank_last=True)
    assert set(df.bar_date) == {"2026-10-09"}
    assert "OLD PRICES" in subject
    assert "WARNING: Prices are from Fri 09 Oct 2026, not Mon 12 Oct 2026" in body


def test_tested_picks_are_grouped_by_trading_not_called_caps(tmp_path):
    picks = pd.DataFrame({"symbol": ["A", "B"], "size": ["Large", "Small"], "day_rank": [1, 1], "day_score": [0.9, 0.8],
                          "close": [10.5, 20.5], "action": ["BUY", None]})
    sheet = excel_generator._picks_sheet(picks)
    assert sheet["Group"].tolist() == ["100 most-traded stocks", "Next 250 by trading"]
    path = tmp_path / "r.xlsx"
    sheet.to_excel(path, sheet_name="Tested Picks", index=False)
    text = send_email._tested_picks_text(path, {"Tested picks": "WEAK"})
    assert "Next 250 by trading:\n1. B close=20.5" in text and "caps" not in text


def test_stocks_missed_while_yahoo_is_busy_are_fetched_again(scan):
    asked = {}

    def busy(name):  # everything but SYM0-SYM3 fails the first two times
        asked[name] = asked.get(name, 0) + 1
        return asked[name] <= 2 and name[3:4] not in "0123"

    df, _, subject, body = scan("2026-12-22T22:32", "2026-12-22", busy=busy)
    assert len(df) == 12 and "INCOMPLETE" not in subject and "WARNING" not in body
    assert asked["SYM0.NS"] == 1  # stocks that answered are not asked again


def test_missing_stocks_are_reported_when_they_never_arrive(scan):
    df, _, subject, body = scan("2026-12-22T22:32", "2026-12-22", busy=lambda name: name in ("SYM4.NS", "SYM5.NS"))
    assert len(df) == 10 and "INCOMPLETE" in subject
    assert "WARNING: Yahoo gave no prices for 2 of 12 stocks, so this scan is incomplete." in body


def test_tested_signals_use_dividend_adjusted_prices_like_the_test(scan, monkeypatch):
    seen = []
    real = nse_fetcher.technical.latest
    monkeypatch.setattr(nse_fetcher.technical, "latest", lambda bars: seen.append(bars) or real(bars))
    df, *_ = scan("2026-12-22T22:32", "2026-12-22", paid=0.9)
    lasts = sorted(bars["Close"].iloc[-1] for bars in seen)
    assert lasts == pytest.approx(sorted(df.close * 0.9), rel=1e-4)  # the report still shows traded prices


def test_missing_nifty_prices_are_neutral_not_zero(scan):
    df, *_ = scan("2026-12-22T22:32", "2026-12-22", busy=lambda name: name == "^NSEI")
    assert len(df) == 12 and df.rel_strength.isna().all()
    assert (df.relative_strength == settings.WEIGHTS["relative_strength"] / 2).all()


def test_failed_fundamentals_download_still_lists_the_buys(scan):
    df, sheets, _, body = scan("2026-12-22T22:32", "2026-12-22", info=None)
    buys = df[df.action.isin(["BUY NOW", "BUY"])].symbol.tolist()
    assert buys, "the generated bars should produce at least one BUY"
    assert sheets["Top Picks"].symbol.tolist() == buys[:settings.TOP_PICKS_N]
    assert "fundamentals could not be downloaded" in body and buys[0] in body


def test_scan_survives_when_nothing_passes_the_screen(scan):
    df, sheets, _, body = scan("2026-12-22T22:32", "2026-12-22", volume=10.0)
    assert df.empty and sheets["Master Scan"].empty
    assert "No stock was rated BUY in this scan." in body


def test_score_breakdown_adds_up(scan):
    _, sheets, _, _ = scan("2026-12-22T22:32", "2026-12-22")
    parts = sheets["Score Breakdown"].drop(columns=["true_rank", "symbol", "final_score"])
    total = parts.sum(axis=1).clip(0, 100)
    # The technical score and the final score are each rounded to a whole number.
    assert ((total - sheets["Score Breakdown"].final_score).abs() <= 1).all()
