"""Tests for income / expense / savings calculations."""

import pandas as pd
import pytest

from spendiq.analytics.summary import compute_totals, monthly_summary
from spendiq.data.synthetic import generate_transactions

COLUMNS = ["date", "description", "amount", "type", "category"]


def _tx(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def test_totals_basic():
    df = _tx(
        [
            ("2025-01-05", "Salary", 1000.0, "income", "Salary"),
            ("2025-01-10", "Rent", 300.0, "expense", "Rent"),
        ]
    )
    totals = compute_totals(df)
    assert totals["income"] == 1000.0
    assert totals["expenses"] == 300.0
    assert totals["savings"] == 700.0
    assert totals["savings_rate"] == pytest.approx(70.0)


def test_totals_zero_income_has_no_rate():
    df = _tx([("2025-01-10", "Rent", 300.0, "expense", "Rent")])
    totals = compute_totals(df)
    assert totals["savings"] == -300.0
    assert totals["savings_rate"] is None


def test_totals_empty_dataframe():
    totals = compute_totals(pd.DataFrame(columns=COLUMNS))
    assert totals == {
        "income": 0.0,
        "expenses": 0.0,
        "savings": 0.0,
        "savings_rate": None,
    }


def test_totals_missing_columns_raises():
    with pytest.raises(ValueError, match="Missing columns"):
        compute_totals(pd.DataFrame({"amount": [1.0]}))


def test_monthly_summary_two_months():
    df = _tx(
        [
            ("2025-01-05", "Salary", 1000.0, "income", "Salary"),
            ("2025-01-10", "Rent", 300.0, "expense", "Rent"),
            ("2025-02-03", "Lunch", 50.0, "expense", "Food & Dining"),
        ]
    )
    result = monthly_summary(df)
    assert list(result["month"]) == ["2025-01", "2025-02"]
    assert list(result["income"]) == [1000.0, 0.0]
    assert list(result["expenses"]) == [300.0, 50.0]
    assert list(result["savings"]) == [700.0, -50.0]


def test_monthly_summary_only_expenses_still_has_income_column():
    df = _tx([("2025-03-01", "Lunch", 50.0, "expense", "Food & Dining")])
    result = monthly_summary(df)
    assert list(result.columns) == ["month", "income", "expenses", "savings"]
    assert result.loc[0, "income"] == 0.0


def test_monthly_summary_empty_dataframe():
    result = monthly_summary(pd.DataFrame(columns=COLUMNS))
    assert result.empty
    assert list(result.columns) == ["month", "income", "expenses", "savings"]


def test_synthetic_monthly_sums_match_totals():
    df = generate_transactions(months=6)
    monthly = monthly_summary(df)
    totals = compute_totals(df)
    assert len(monthly) == 6
    assert monthly["income"].sum() == pytest.approx(totals["income"])
    assert monthly["expenses"].sum() == pytest.approx(totals["expenses"])
    assert monthly["savings"].sum() == pytest.approx(totals["savings"])