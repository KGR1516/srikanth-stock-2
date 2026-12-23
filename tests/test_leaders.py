"""Offline tests for the Top 30. The market is generated; NSE and Yahoo are faked."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src.data import nse_fetcher
from src.leaders import __main__ as cli
from src.leaders import backtest, data, reasons
from src.utils import session


def market(trend, stocks=520, years=13.2, seed=7):
    """Prices where each stock's drift lasts about a year. trend=0 is pure noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end="2026-12-22", periods=int(252 * years))
    drift = np.repeat(rng.normal(0, trend, (len(days) // 252 + 1, stocks)), 252, axis=0)[:len(days)]
    names = [f"S{i:03d}" for i in range(stocks)]
    close = pd.DataFrame(100 * np.exp((rng.normal(0.0002, 0.02, drift.shape) + drift).cumsum(axis=0)), days, names)
    volume = pd.DataFrame(np.linspace(1e7, 1e5, stocks) * np.ones(close.shape), days, names) / close * 100
    return close, volume


def summary_of(close, volume):
    return backtest.summarise(backtest.split(backtest.run(close, volume), close.index))


@pytest.fixture(scope="module")
def trending():
    return market(trend=0.002)


@pytest.fixture(scope="module")
def trending_summary(trending):
    return summary_of(*trending)


def test_backtest_finds_a_planted_trend(trending_summary):
    rule = backtest.choose_rule(trending_summary)
    assert backtest.verdict(trending_summary, rule) == "SUPPORTED"
    row = trending_summary.loc[("check", rule, "Large", "6 months")]
    assert row["beat_low"] > 0.5 and row["gain"] > row["typical_gain"]


def test_backtest_claims_nothing_in_pure_noise():
    claimed = 0
    for seed in range(4):
        summary = summary_of(*market(trend=0, seed=seed))
        claimed += backtest.verdict(summary, backtest.choose_rule(summary)) == "SUPPORTED"
        beat = summary.xs(("check", "All 30", "6 months"), level=("half", "group", "hold"))["beat"]
        assert beat.between(0.42, 0.58).all()
    assert claimed <= 1


def test_picks_do_not_use_future_prices(trending):
    close, volume = trending
    cut = close.index[-300]
    changed = close.copy()
    changed.loc[changed.index > cut] = 1.0
    for rule, score in backtest.signals(close).items():
        pd.testing.assert_series_equal(score.loc[cut], backtest.signals(changed)[rule].loc[cut])


def test_halves_do_not_share_any_days(trending):
    close, volume = trending
    results = backtest.split(backtest.run(close, volume), close.index)
    choose, check = (results[results["half"] == h] for h in ("choose", "check"))
    last_day_used = close.index.get_indexer(choose["date"]) + choose["hold"].map(backtest.HORIZONS)
    assert last_day_used.max() <= close.index.get_loc(check["date"].min())


def test_size_groups_follow_traded_value():
    groups = backtest.size_groups(pd.Series(range(600, 0, -1), index=[f"S{i}" for i in range(600)]))
    assert groups.value_counts().to_dict() == backtest.GROUP_SIZES
    assert (groups["S0"], groups["S100"], groups["S250"], "S500" in groups) == ("Large", "Mid", "Small", False)


def frames(values, end):
    days = pd.bdate_range(end=end, periods=len(values), tz="Asia/Kolkata")
    close = pd.DataFrame({"A": values, "B": 10.0, "C": 10.0}, days)
    return {"Close": close, "Volume": close * 0 + 1000}


@pytest.mark.parametrize("now, last", [("2026-12-22T11:00", "2026-12-21"), ("2026-12-22T18:00", "2026-12-22")])
def test_unfinished_session_is_left_out(now, last):
    now = datetime.fromisoformat(now).replace(tzinfo=session.IST)
    prices = data.clean(frames([10.0] * 30, "2026-12-22"), now=now)
    assert str(prices["Close"].index[-1].date()) == last and len(prices["Volume"]) == len(prices["Close"])


def test_history_before_an_unadjusted_split_is_dropped():
    now = datetime(2026, 12, 22, 18, tzinfo=session.IST)
    close = data.clean(frames([100.0] * 20 + [20.0] * 10, "2026-12-22"), now=now)["Close"]
    assert close["A"].isna().sum() == 20 and close["A"].dropna().eq(20).all()
    assert close["B"].notna().all()


def explained(**changes):
    row = dict(industry="Healthcare", earnings_growth=0.4, revenue_growth=0.1, big_rise=0.1, big_volume=5.0,
               big_day=pd.Timestamp("2026-08-03"), swings=0.3, below_high=-0.02, pe_ratio=30.0, debt_to_equity=10.0)
    industries = pd.DataFrame({"median": [0.24, 0.01], "rank": [1, 2], "strong": [True, False]},
                              index=["Healthcare", "Power"])
    out = reasons.explain(pd.Series({**row, **changes}), industries)
    return out["reason"], out["confidence"], out["risks"]


def test_reasons_and_confidence():
    assert explained() == ("Profit growth + Strong industry", "Likely", "none flagged")
    assert explained(industry="Power") == ("Profit growth", "Likely", "none flagged")
    assert explained(industry="Power", earnings_growth=-0.2) == (
        "One-off news or results", "Guessing", "profit is falling")
    assert explained(industry="Power", earnings_growth=-0.2, big_rise=0.03)[0] == "Price rising without profit growth"
    assert explained(industry="New", earnings_growth=np.nan, revenue_growth=np.nan, big_rise=0.03) == (
        "No clear reason found", "Guessing", "no company figures available")


@pytest.fixture
def faked(monkeypatch, tmp_path, trending):
    """Fake NSE lists, Yahoo prices and company figures around the generated market."""
    close, volume = trending
    names = list(close.columns)
    lists = {"ind_nifty100list": names[:100], "ind_niftymidcap150list": names[100:250],
             "ind_niftysmallcap250list": names[250:500], "EQUITY_L": names}

    class Reply:
        def __init__(self, url):
            syms = lists[Path(url).stem]
            self.text = pd.DataFrame({"Company Name": syms, "Industry": [f"Ind{i % 8}" for i in range(len(syms))],
                                      "Symbol": syms, " SERIES": "EQ"}).to_csv(index=False)

        def raise_for_status(self):
            pass

    missing = set()

    def download(tickers, **_):
        syms = [t.removesuffix(settings.YF_SUFFIX) for t in tickers]
        syms = [s for s in syms if s not in missing]
        out = pd.concat({"Close": close[syms], "Volume": volume[syms]}, axis=1)
        out.columns = out.columns.set_levels([s + settings.YF_SUFFIX for s in out.columns.levels[1]], level=1)
        return out

    import yfinance
    monkeypatch.setattr(data.requests, "get", lambda url, **_: Reply(url))
    monkeypatch.setattr(yfinance, "download", download)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    # Mid-session on the 23rd: the 22nd is the latest finished day, so no old-price warning.
    monkeypatch.setattr(session, "now_ist", lambda: datetime(2026, 12, 23, 11, tzinfo=session.IST))
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(nse_fetcher, "fetch_fundamentals", lambda prices: pd.DataFrame({
        "symbol": prices.index, "sector": "x", "industry": "y", "earnings_growth": 0.3, "revenue_growth": 0.1}))
    return tmp_path, missing


def test_whole_run_writes_ten_of_each_size(faked):
    out, _ = faked
    result = CliRunner().invoke(cli.main, [], catch_exceptions=False)
    assert result.exit_code == 0
    sheets = pd.read_excel(out / "top30_2026-12-22.xlsx", sheet_name=None)
    top = sheets["Top 30"]
    assert top["Size"].value_counts().to_dict() == {"Large": 10, "Mid": 10, "Small": 10}
    assert top[["Main reason", "Confidence", "Evidence", "Chance to beat typical, 6 months %"]].notna().all().all()
    assert len(sheets["10-Year Winners"]) == 30
    assert "SUPPORTED" in result.output and "WARNING" not in result.output
    assert all(sym in result.output for sym in top["Symbol"])
    assert all(sym in result.output for sym in sheets["10-Year Winners"]["Symbol"])
    assert result.output.count("latest quarterly profit +30% on a year ago") == 30


def test_old_prices_are_flagged(faked, monkeypatch):
    monkeypatch.setattr(session, "now_ist", lambda: datetime(2026, 12, 23, 18, tzinfo=session.IST))
    result = CliRunner().invoke(cli.main, [], catch_exceptions=False)
    assert "WARNING: Prices are from Tue 22 Dec 2026, not Wed 23 Dec 2026" in result.output


def test_no_list_is_written_when_yahoo_mostly_fails(faked):
    out, missing = faked
    missing.update(f"S{i:03d}" for i in range(0, 520, 2))
    result = CliRunner().invoke(cli.main, [])
    assert result.exit_code != 0 and "no report written" in result.output
    assert not list(out.glob("*.xlsx"))
