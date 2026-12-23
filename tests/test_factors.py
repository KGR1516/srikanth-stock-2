"""Offline tests for the factor study, on generated prices and hand-made accounts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src.data import company
from src.factors import fundamental, study, technical
from src.leaders import backtest
from src.utils import indicators

HOLD = {"6 months": 126}


def market(stocks=520, days=1500, seed=3):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end="2026-12-22", periods=days)
    names = [f"S{i:03d}" for i in range(stocks)]
    close = pd.DataFrame(100 * np.exp(rng.normal(0.0003, 0.02, (days, stocks)).cumsum(axis=0)), index, names)
    first = close.shift().fillna(100) * np.exp(rng.normal(0, 0.005, close.shape))
    return {"Open": first, "Close": close,
            "High": np.maximum(first, close) * (1 + rng.uniform(0, 0.01, close.shape)),
            "Low": np.minimum(first, close) * (1 - rng.uniform(0, 0.01, close.shape)),
            "Volume": pd.DataFrame(rng.uniform(5e5, 1.5e6, close.shape) * np.linspace(9, 1, stocks), index, names)}


@pytest.fixture(scope="module")
def prices():
    return market()


def tested(prices, scores, hold=HOLD, **options):
    close = prices["Close"]
    ahead = {h: study.forward_returns(prices, d, next_open=False) for h, d in hold.items()}
    turnover = (close * prices["Volume"]).rolling(126, min_periods=60).mean()
    dates = backtest.month_ends(close.index)
    dates = dates[dates >= close.index[260]]
    results = study.run(scores, ahead, turnover, close.shift(252).notna(), dates)
    return study.summarise(results, {h: d // 21 for h, d in hold.items()}, **options).set_index("factor")


tested.__test__ = False


def test_technical_factors_match_the_daily_scanner(prices):
    one = {f: df["S001"] for f, df in prices.items()}
    table = {k: v["S001"].iloc[-1] for k, v in technical.day_to_day(prices).items()}
    close, high, low = one["Close"], one["High"], one["Low"]
    assert table["RSI (14)"] == pytest.approx(indicators.rsi(close).iloc[-1], abs=0.01)
    assert table["ADX (14)"] == pytest.approx(indicators.adx(high, low, close).iloc[-1], abs=0.01)
    assert table["MACD histogram"] * close.iloc[-1] == pytest.approx(indicators.macd(close)[2].iloc[-1], abs=0.001)
    assert table["Average daily range"] * close.iloc[-1] == pytest.approx(indicators.atr(high, low, close).iloc[-1], rel=1e-3)
    assert table["Volume jump"] == pytest.approx(indicators.volume_multiple(one["Volume"]), abs=0.01)


@pytest.mark.parametrize("build", [technical.long_term, technical.day_to_day])
def test_factors_do_not_use_future_prices(prices, build):
    cut = prices["Close"].index[-200]
    changed = {f: df.copy() for f, df in prices.items()}
    for df in changed.values():
        df.loc[df.index > cut] = 1.0
    after = build(changed)
    for name, table in build(prices).items():
        pd.testing.assert_series_equal(table.loc[cut], after[name].loc[cut], obj=name)


def test_every_factor_is_described(prices):
    assert set(technical.long_term(prices)) == set(technical.LONG_TERM)
    assert set(technical.day_to_day(prices)) == set(technical.DAY_TO_DAY)


def test_study_finds_a_real_factor_and_its_direction(prices):
    future = study.forward_returns(prices, 126, next_open=False)
    noise = pd.DataFrame(np.random.default_rng(0).normal(0, 1, future.shape), future.index, future.columns)
    hint = future + noise * 1.0
    out = tested(prices, {"Good": hint, "Bad": -hint, "Random": noise})
    assert out.loc["Good", ["better", "verdict"]].tolist() == ["High", "Works"]
    assert out.loc["Bad", ["better", "verdict"]].tolist() == ["Low", "Works"]
    assert out.loc["Good", "lead"] == pytest.approx(out.loc["Bad", "lead"]) and out.loc["Good", "lead"] > 0
    assert out.loc["Random", "verdict"] != "Works"
    assert tested(prices, {"Good": hint}, short_history=True).loc["Good", "verdict"] == "Some evidence"


def test_study_claims_little_in_random_prices(prices):
    out = tested(prices, technical.long_term(prices))
    assert (out["verdict"] == "Works").sum() <= 1


def test_day_to_day_returns_start_at_the_next_open(prices):
    got = study.forward_returns(prices, 1, next_open=True)["S000"].iloc[-3]
    assert got == pytest.approx(prices["Close"]["S000"].iloc[-2] / prices["Open"]["S000"].iloc[-2] - 1)


ACCOUNT = pd.DataFrame({
    "sales": [1000.0, 1200], "gross": [400.0, 540], "operating": [200.0, 300], "ebitda": [250.0, 360],
    "interest": [20.0, 25], "profit": [100.0, 150], "assets": [2000.0, 2200], "current_assets": [600.0, 700],
    "current_bills": [300.0, 320], "debt": [500.0, 450], "long_debt": [400.0, 350], "equity": [1000.0, 1200],
    "cash": [50.0, 80], "shares": [10.0, 10], "operating_cash": [120.0, 180], "free_cash": [60.0, 90],
}, index=pd.to_datetime(["2025-03-31", "2026-03-31"]))


def test_ratios_match_hand_calculation():
    r = fundamental.ratios(ACCOUNT).iloc[-1]
    expected = {"Return on equity": 0.125, "Net margin": 0.125, "Sales growth": 0.2, "Profit growth": 0.5,
                "Debt to equity": 0.375, "Interest cover": 12, "Current ratio": 700 / 320,
                "Cash conversion": 1.2, "Accruals": -30 / 2200, "Return on capital": 300 / 1880,
                "Piotroski score": 9}
    assert {k: r[k] for k in expected} == pytest.approx(expected)


def test_ratios_on_a_negative_base_are_unknown_not_wrong():
    bad = ACCOUNT.assign(equity=[1000.0, -50], profit=[-100.0, 150])
    r = fundamental.ratios(bad).iloc[-1]
    assert np.isnan(r["Return on equity"]) and np.isnan(r["Debt to equity"]) and np.isnan(r["Profit growth"])


def record(currency="INR"):
    rows = {f"{day:%Y-%m-%d}": row.to_dict() for day, row in ACCOUNT.iterrows()}
    return {"accounts": rows, "info": {"marketCap": 3000.0, "financialCurrency": currency}}


def test_accounts_are_used_only_after_they_are_public():
    days = pd.bdate_range("2025-01-01", "2026-12-22")
    close = pd.DataFrame({"A": np.linspace(50, 100, len(days)), "USD": 100.0}, days)
    dates = pd.DatetimeIndex(["2025-06-27", "2025-07-01", "2026-06-26", "2026-07-01", "2026-12-22"])
    got = fundamental.history({"A": record(), "USD": record("USD")}, close, dates)
    roe = got["Return on equity"]["A"]
    assert np.isnan(roe.iloc[0]) and roe.iloc[1:].round(3).tolist() == [0.1, 0.1, 0.125, 0.125]
    assert got["Earnings yield"]["A"].iloc[-1] == pytest.approx(150 / 3000)
    assert got["Earnings yield"]["USD"].isna().all() and got["Return on equity"]["USD"].iloc[-1] == 0.125


def test_combined_picks_beat_typical_stocks_when_the_factor_is_real(prices):
    close, style = prices["Close"], study.LONG_TERM
    ahead = {"6 months": study.forward_returns(prices, 126, next_open=False)}
    noise = pd.DataFrame(np.random.default_rng(0).normal(0, 1, close.shape), close.index, close.columns)
    scores = {"Good": noise - ahead["6 months"], "Random": noise}
    turnover, eligible = (close * prices["Volume"]).rolling(126).mean(), close.shift(252).notna()
    dates = backtest.month_ends(close.index)
    dates = dates[dates >= close.index[260]]
    chosen = study.choose(study.run(scores, ahead, turnover, eligible, dates), style, "6 months", dates)
    assert chosen == {"Good": -1}  # low is better, and the random factor is left out
    later = dates[len(dates) // 2:-7]
    score = study.combine(scores, chosen, turnover, eligible, later)
    table = study.odds(study.test_picks(score, ahead, turnover, eligible, later), style)
    row = table.loc[("All 30", "6 months")]
    assert row["lead_low"] > 0 and row["beat_low"] > 0.5
    assert row["after_cost"] == pytest.approx(row["lead"] - style.cost)


# ------------------------------------------------------------ company figures
@pytest.fixture
def yahoo(monkeypatch, tmp_path):
    """A fake Yahoo that can refuse service; returns the list of companies asked for."""
    asked, refuse = [], set()

    class Ticker:
        def __init__(self, name):
            self.name = name.removesuffix(settings.YF_SUFFIX)

        def get_info(self):
            asked.append(self.name)
            if self.name in refuse:
                raise RuntimeError("401 Unauthorized")
            return {"marketCap": 5.0, "trailingPE": 20.0, "beta": None, "unused": 1}

    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    monkeypatch.setattr(settings, "COMPANY_CACHE", tmp_path / "company.json")
    naps = []

    def sleep(seconds):
        naps.append(seconds)
        refuse.clear()  # Yahoo relents after a pause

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


def test_one_company_without_data_does_not_stop_the_rest(yahoo, monkeypatch):
    _, refuse, naps = yahoo
    refuse.add("BAD")
    got = company.get(["A", "BAD", "B"], ("info",))
    assert got["BAD"] == {} and "info" in got["B"] and not naps
