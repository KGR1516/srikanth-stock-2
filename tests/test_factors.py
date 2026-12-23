"""Offline tests for the factor study, on generated prices and hand-made accounts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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


def test_accounts_are_used_only_after_they_are_public():
    days = pd.bdate_range("2025-01-01", "2026-12-22")
    close = pd.DataFrame({"A": np.linspace(50, 100, len(days)), "USD": 100.0}, days)
    info = {"A": {"marketCap": 3000.0}, "USD": {"marketCap": 3000.0, "financialCurrency": "USD"}}
    dates = pd.DatetimeIndex(["2025-06-27", "2025-07-01", "2026-06-26", "2026-07-01", "2026-12-22"])
    got = fundamental.history({"A": ACCOUNT, "USD": ACCOUNT}, info, close, dates)
    roe = got["Return on equity"]["A"]
    assert np.isnan(roe.iloc[0]) and roe.iloc[1:].round(3).tolist() == [0.1, 0.1, 0.125, 0.125]
    assert got["Earnings yield"]["A"].iloc[-1] == pytest.approx(150 / 3000)
    assert got["Earnings yield"]["USD"].isna().all() and got["Return on equity"]["USD"].iloc[-1] == 0.125
