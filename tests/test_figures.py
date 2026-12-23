"""Offline tests for company figures, on hand-made accounts."""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import figures
from src.reports import excel_generator

TODAY = date(2026, 12, 22)


def record(**info):
    years = pd.to_datetime(["2023-03-31", "2024-03-31", "2025-03-31", "2026-03-31"])
    grow = 1.1 ** np.arange(4)
    accounts = pd.DataFrame({
        "sales": 1e10 * grow, "gross": 4e9 * grow, "operating": 2e9 * grow, "ebitda": 2.5e9 * grow,
        "interest": 1e8, "profit": 1.5e9 * grow, "assets": 1.2e10 * grow, "current_assets": 5e9 * grow,
        "current_bills": 2e9 * grow, "debt": 2e9, "long_debt": 1.5e9, "equity": 8e9 * grow, "cash": 1e9,
        "shares": 1e8, "operating_cash": 1.6e9 * grow, "free_cash": 1e9 * grow, "dividends": -3e8,
    }, index=years)
    base = {"sector": "Healthcare", "industry": "Drugs", "marketCap": 4e10, "trailingEps": 20.0, "returnOnEquity": 0.19,
            "revenueGrowth": 0.12, "earningsGrowth": 0.2, "heldPercentInsiders": 0.5, "heldPercentInstitutions": 0.2,
            "financialCurrency": "INR", "targetMeanPrice": 500.0, "numberOfAnalystOpinions": 9}
    return {"info": {**base, **info}, "info_on": "2026-12-21", "accounts_on": "2026-12-10",
            "accounts": {f"{d:%Y-%m-%d}": r.to_dict() for d, r in accounts.iterrows()}}


def test_figures_match_hand_calculation():
    f = figures.calculate(record(), 400.0, TODAY)
    expected = {"market_cap_cr": 4000, "pe_ratio": 20, "pb_ratio": 40 / (8 * 1.331), "roe": 1.5 / 8, "profit_margin": 0.15,
                "sales_growth_year": 0.1, "sales_growth_3y": 0.1, "debt_ratio": 2 / (8 * 1.331), "interest_cover": 26.62,
                "cash_conversion": 1.6 / 1.5, "dividend_yield": 0.0075, "analyst_upside": 0.25,
                "ev_ebitda": 41 / (2.5 * 1.331)}
    assert {k: f[k] for k in expected} == pytest.approx(expected)
    assert f["figures_check"] == "Complete"
    assert f["checks_passed"] == "10/11" and f["checks_failed"] == "Piotroski 6+"


def test_every_figure_and_check_is_defined():
    f = figures.calculate(record(), 400.0, TODAY)
    assert set(figures.FIGURES) <= set(f) and set(figures.CHECKS) == set(figures.NEEDS)


def test_missing_data_is_reported_and_never_invented():
    f = figures.calculate({}, 400.0, TODAY)
    assert f["figures_check"] == "No figures from Yahoo" and f["checks_passed"] == ""
    assert all(pd.isna(f[c]) for c in figures.FIGURES)
    partly = record()
    del partly["accounts"], partly["accounts_on"]
    f = figures.calculate(partly, 400.0, TODAY)
    assert f["roe"] == 0.19 and pd.isna(f["roce"]) and "missing" in f["figures_check"]


def test_disagreement_foreign_accounts_and_old_answers_are_flagged():
    assert "but 60% on Yahoo" in figures.calculate(record(returnOnEquity=0.6), 400.0, TODAY)["figures_check"]
    dollars = figures.calculate(record(financialCurrency="USD", trailingPE=25.0, priceToBook=900.0), 400.0, TODAY)
    assert dollars["pe_ratio"] == 25 and pd.isna(dollars["pb_ratio"]) and dollars["roe"] == pytest.approx(0.1875)
    assert "not in rupees" in dollars["figures_check"]
    old = {**record(), "info_on": "2026-11-20"}
    assert "saved on 2026-11-20" in figures.calculate(old, 400.0, TODAY)["figures_check"]


def test_lenders_are_not_judged_on_debt():
    f = figures.calculate(record(sector="Financial Services"), 400.0, TODAY)
    assert pd.isna(f["debt_ratio"]) and pd.isna(f["interest_cover"]) and f["figures_check"] == "Complete"
    assert "debt" not in f["checks_failed"]


def test_fundamentals_sheet_shows_percentages():
    row = {**figures.calculate(record(), 400.0, TODAY), "true_rank": 1, "symbol": "A", "action": "BUY"}
    sheet = excel_generator._fundamentals_sheet(pd.DataFrame([row]))
    assert sheet["Return on equity %"][0] == 18.75 and sheet["P/E"][0] == 20
    assert len(sheet.columns) == 7 + len(figures.FIGURES)
