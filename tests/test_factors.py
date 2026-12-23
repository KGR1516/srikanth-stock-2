"""Offline tests for the signal study and the tested picks, on generated prices."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src.data import company
from src.factors import __main__ as cli
from src.factors import prices as history_module
from src.factors import study, technical
from src.screener import day_signals
from src.utils import indicators, session

HOLD = "5 days"


def market(stocks=520, days=900, seed=3, pull=0.0):
    """Random prices. With pull > 0, a 5-day fall is partly recovered over the next days."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end="2026-12-22", periods=days)
    names = [f"S{i:03d}" for i in range(stocks)]
    step = rng.normal(0.0003, 0.02, (days, stocks))
    for i in range(5, days):
        step[i] -= pull * step[i - 5:i].sum(axis=0)
    close = pd.DataFrame(100 * np.exp(step.cumsum(axis=0)), index, names)
    first = close.shift().fillna(100) * np.exp(rng.normal(0, 0.002, close.shape))
    return {"Open": first, "Close": close,
            "High": np.maximum(first, close) * (1 + rng.uniform(0, 0.01, close.shape)),
            "Low": np.minimum(first, close) * (1 - rng.uniform(0, 0.01, close.shape)),
            "Volume": pd.DataFrame(rng.lognormal(13, 0.7, close.shape) * np.linspace(90, 1, stocks), index, names)}


@pytest.fixture(scope="module")
def dips():
    return market(pull=0.04)


@pytest.fixture(scope="module")
def found(dips):
    return cli.analyse(dips)


def test_signals_match_the_scanner_indicators(dips):
    one = {f: df["S001"] for f, df in dips.items()}
    got = technical.latest(pd.DataFrame(one))
    close, high, low = one["Close"], one["High"], one["Low"]
    assert got["RSI (14)"] == pytest.approx(indicators.rsi(close).iloc[-1], abs=0.01)
    assert got["ADX (14)"] == pytest.approx(indicators.adx(high, low, close).iloc[-1], abs=0.01)
    assert got["MACD histogram"] * close.iloc[-1] == pytest.approx(indicators.macd(close)[2].iloc[-1], abs=0.001)
    assert got["Average daily range"] * close.iloc[-1] == pytest.approx(indicators.atr(high, low, close).iloc[-1], rel=1e-3)
    assert got["Volume jump"] == pytest.approx(indicators.volume_multiple(one["Volume"]), abs=0.01)
    assert set(got) == set(technical.SIGNALS)


def test_scan_and_study_give_a_stock_the_same_signals(dips):
    """The scan sees one stock and about 400 days; the study sees all stocks and 10 years."""
    whole = {name: t["S007"].iloc[-1] for name, t in technical.values(dips).items()}
    scan = technical.latest(pd.DataFrame({f: df["S007"] for f, df in dips.items()}).tail(400))
    assert scan == pytest.approx(whole, rel=0.02, abs=0.002)


def test_signals_do_not_use_future_prices(dips):
    cut = dips["Close"].index[-200]
    changed = {f: df.copy() for f, df in dips.items()}
    for df in changed.values():
        df.loc[df.index > cut] = 1.0
    after = technical.values(changed)
    for name, table in technical.values(dips).items():
        pd.testing.assert_series_equal(table.loc[cut], after[name].loc[cut], obj=name)


def test_returns_start_at_the_next_open(dips):
    got = study.forward_returns(dips, 1, next_open=True)["S000"].iloc[-3]
    assert got == pytest.approx(dips["Close"]["S000"].iloc[-2] / dips["Open"]["S000"].iloc[-2] - 1)


def test_study_finds_a_real_signal_and_its_direction(found):
    assert found["combined"][HOLD]["signals"]["5-day rise"] == -1  # low is better: buy the dip
    row = pd.DataFrame(found["signals"]).set_index(["factor", "hold"]).loc[("5-day rise", HOLD)]
    assert row["better"] == "Low" and row["verdict"] == "Works"
    assert day_signals.verdict(found)[0] == "SUPPORTED"
    assert found["combined"][HOLD]["odds"]["All 30"]["beat"] > 0.5


def test_study_claims_nothing_in_random_prices():
    supported = [day_signals.verdict(cli.analyse(market(seed=s)))[0] for s in (1, 2)]
    assert "SUPPORTED" not in supported


def test_picks_use_the_tested_signals_and_their_direction(dips, found):
    rows = []
    for sym in dips["Close"].columns:
        bars = pd.DataFrame({f: df[sym] for f, df in dips.items()})
        rows.append({"symbol": sym, "bar_date": "2026-12-22", "signals": technical.latest(bars),
                     "avg_turnover": (bars["Close"] * bars["Volume"]).tail(126).mean()})
    rows += [{"symbol": "NEW", "bar_date": "2026-12-22", "signals": {}, "avg_turnover": None},
             {"symbol": "OLD", "bar_date": "2026-11-02", "signals": rows[0]["signals"], "avg_turnover": 1e12}]
    raw = pd.DataFrame(rows)
    only_dip = {"combined": {HOLD: {"signals": {"5-day rise": -1}}}}
    picks = day_signals.rank(raw, only_dip)
    assert picks["size"].value_counts().to_dict() == {"Large": 10, "Mid": 10, "Small": 10}
    assert not picks["symbol"].isin(["NEW", "OLD"]).any()  # too young, or prices not from today
    dip = raw.set_index("symbol")["signals"].map(lambda s: s.get("5-day rise"))
    groups = study.size_groups(raw[raw["symbol"].str.startswith("S")].set_index("symbol")["avg_turnover"].astype(float))
    large = picks[picks["size"] == "Large"]["symbol"]
    assert set(large) == set(dip[groups.index[groups == "Large"]].astype(float).nsmallest(10).index)
    assert day_signals.rank(raw, None).empty
    assert day_signals.verdict({"combined": {}, "cost": 0.0025})[0] == "NOT SUPPORTED"


@pytest.mark.parametrize("low, lead, word", [
    (0.003, 0.005, "SUPPORTED"), (0.001, 0.004, "WEAK"), (0.0006, 0.0023, "REAL BUT TOO SMALL"),
    (-0.001, 0.0023, "NOT SUPPORTED")])
def test_verdict_counts_costs(low, lead, word):
    row = {"dates": 247, "lead": lead, "lead_low": low, "lead_high": 0.01, "beat": 0.52}
    assert day_signals.verdict({"cost": 0.0025, "combined": {HOLD: {"odds": {"All 30": row}}}})[0] == word


def test_saved_results_are_complete_and_readable(found, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DAY_SIGNALS", tmp_path / "day_signals.json")
    assert day_signals.evidence() is None
    settings.DAY_SIGNALS.write_text(json.dumps(found), encoding="utf-8")
    sheet = day_signals.table(day_signals.evidence(), technical.SIGNALS)
    assert set(sheet["Signal"]) == set(technical.SIGNALS) and sheet["What it means"].notna().all()


def test_history_drops_unfinished_days_and_unadjusted_splits():
    from datetime import datetime
    days = pd.bdate_range(end="2026-12-22", periods=30, tz="Asia/Kolkata")
    close = pd.DataFrame({"A": [100.0] * 20 + [20.0] * 10, "B": 10.0, "C": 10.0}, days)
    now = datetime(2026, 12, 22, 11, tzinfo=session.IST)
    got = history_module.clean({"Close": close, "Volume": close * 0 + 1000}, now=now)["Close"]
    assert str(got.index[-1].date()) == "2026-12-21" and got["A"].isna().sum() == 20 and got["B"].notna().all()


# ------------------------------------------------------------ company figures
@pytest.fixture
def yahoo(monkeypatch, tmp_path):
    """A fake Yahoo that can refuse service; returns the list of companies asked for."""
    asked, refuse, naps = [], set(), []

    class Ticker:
        def __init__(self, name):
            self.name = name.removesuffix(settings.YF_SUFFIX)

        def get_info(self):
            asked.append(self.name)
            if self.name in refuse:
                raise RuntimeError("401 Unauthorized")
            return {"marketCap": 5.0, "trailingPE": 20.0, "beta": None, "unused": 1}

    def sleep(seconds):
        naps.append(seconds)
        refuse.clear()  # Yahoo relents after a pause

    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    monkeypatch.setattr(settings, "COMPANY_CACHE", tmp_path / "company.json")
    monkeypatch.setattr(company.time, "sleep", sleep)
    return asked, refuse, naps


def test_company_answers_are_saved_and_reused(yahoo):
    asked, _, _ = yahoo
    first = company.get(["A", "B"], ("info",))
    assert first["A"]["info"] == {"marketCap": 5.0, "trailingPE": 20.0}
    assert company.get(["A", "B", "C"], ("info",))["B"] == first["B"]
    assert asked == ["A", "B", "C"]


def test_refusals_pause_then_recover_every_company(yahoo):
    asked, refuse, naps = yahoo
    names = [f"N{i}" for i in range(20)]
    refuse.update(names[8:])
    got = company.get(names, ("info",))
    assert all("info" in r for r in got.values()) and len(naps) == 1
    assert len(asked) == 25  # five refused companies were asked again, nothing else


def test_companies_yahoo_does_not_know_are_skipped(yahoo, monkeypatch):
    asked, refuse, _ = yahoo
    unknown = [f"X{i}" for i in range(5)]
    refuse.update(unknown)
    monkeypatch.setattr(company.time, "sleep", lambda _: None)
    got = company.get(["A", *unknown, "B"], ("info",))
    assert "info" in got["B"] and not any(got[x] for x in unknown)
    assert len(asked) == 12  # each unknown company was asked for twice, then left
