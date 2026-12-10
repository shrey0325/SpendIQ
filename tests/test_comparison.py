import pandas as pd
import pytest

from spendiq.analytics.comparison import (
    CATEGORY_COLUMNS,
    available_months,
    category_comparison,
    compare_months,
)
from spendiq.config import TRANSACTION_COLUMNS


def make_df(rows):
    return pd.DataFrame(rows, columns=TRANSACTION_COLUMNS)


@pytest.fixture
def sample_df():
    return make_df(
        [
            ["2025-01-05", "Salary", 1000.0, "income", "Salary"],
            ["2025-01-10", "Pizza", 200.0, "expense", "Food & Dining"],
            ["2025-01-15", "Vegetables", 100.0, "expense", "Groceries"],
            ["2025-02-05", "Salary", 1000.0, "income", "Salary"],
            ["2025-02-10", "Burger", 300.0, "expense", "Food & Dining"],
            ["2025-02-12", "Bus pass", 50.0, "expense", "Transport"],
        ]
    )


def row(result, metric):
    return result[result["metric"] == metric].iloc[0]


def test_available_months_sorted_unique(sample_df):
    assert available_months(sample_df) == ["2025-01", "2025-02"]


def test_available_months_empty():
    assert available_months(make_df([])) == []


def test_available_months_missing_column_raises():
    with pytest.raises(ValueError):
        available_months(pd.DataFrame({"amount": [1.0]}))


def test_compare_months_values(sample_df):
    result = compare_months(sample_df, "2025-01", "2025-02")
    assert list(result["metric"]) == ["Income", "Expenses", "Savings"]

    income = row(result, "Income")
    assert (income["baseline"], income["current"], income["change"]) == (1000.0, 1000.0, 0.0)
    assert income["change_pct"] == 0.0

    expenses = row(result, "Expenses")
    assert (expenses["baseline"], expenses["current"], expenses["change"]) == (300.0, 350.0, 50.0)
    assert expenses["change_pct"] == pytest.approx(16.7)

    savings = row(result, "Savings")
    assert (savings["baseline"], savings["current"], savings["change"]) == (700.0, 650.0, -50.0)
    assert savings["change_pct"] == pytest.approx(-7.1)


def test_compare_months_month_without_data_counts_as_zero(sample_df):
    result = compare_months(sample_df, "2025-02", "2025-03")
    income = row(result, "Income")
    assert income["current"] == 0.0
    assert income["change"] == -1000.0
    assert income["change_pct"] == pytest.approx(-100.0)


def test_compare_months_zero_baseline_gives_nan_pct(sample_df):
    result = compare_months(sample_df, "2025-03", "2025-02")
    income = row(result, "Income")
    assert income["baseline"] == 0.0
    assert income["change"] == 1000.0
    assert pd.isna(income["change_pct"])


@pytest.mark.parametrize("bad_month", ["2025-13", "Jan 2025", "2025-1", None])
def test_compare_months_invalid_month_raises(sample_df, bad_month):
    with pytest.raises(ValueError):
        compare_months(sample_df, bad_month, "2025-02")


def test_compare_months_empty_df():
    result = compare_months(make_df([]), "2025-01", "2025-02")
    assert list(result["metric"]) == ["Income", "Expenses", "Savings"]
    assert (result["baseline"] == 0.0).all()
    assert (result["current"] == 0.0).all()
    assert result["change_pct"].isna().all()


def test_compare_months_missing_column_raises():
    with pytest.raises(ValueError):
        compare_months(pd.DataFrame({"date": ["2025-01-01"]}), "2025-01", "2025-02")


def test_category_comparison_values_and_order(sample_df):
    result = category_comparison(sample_df, "2025-01", "2025-02")
    assert list(result["category"]) == ["Food & Dining", "Transport", "Groceries"]
    assert list(result["change"]) == [100.0, 50.0, -100.0]

    food = result[result["category"] == "Food & Dining"].iloc[0]
    assert (food["baseline"], food["current"]) == (200.0, 300.0)
    assert food["change_pct"] == pytest.approx(50.0)

    transport = result[result["category"] == "Transport"].iloc[0]
    assert transport["baseline"] == 0.0
    assert pd.isna(transport["change_pct"])

    groceries = result[result["category"] == "Groceries"].iloc[0]
    assert groceries["current"] == 0.0
    assert groceries["change_pct"] == pytest.approx(-100.0)


def test_category_comparison_empty():
    result = category_comparison(make_df([]), "2025-01", "2025-02")
    assert result.empty
    assert list(result.columns) == CATEGORY_COLUMNS


def test_category_comparison_invalid_month_raises(sample_df):
    with pytest.raises(ValueError):
        category_comparison(sample_df, "2025-13", "2025-02")