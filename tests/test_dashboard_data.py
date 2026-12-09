import pandas as pd
import pytest

from spendiq.analytics.dashboard_data import (
    UNCATEGORISED,
    category_spending,
    savings_trend,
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
            ["2025-02-12", "Mystery", 50.0, "expense", None],
        ]
    )


def test_category_spending_sums_expenses_only_sorted(sample_df):
    result = category_spending(sample_df)
    assert list(result["category"]) == ["Food & Dining", "Groceries", UNCATEGORISED]
    assert list(result["amount"]) == [500.0, 100.0, 50.0]
    assert "Salary" not in list(result["category"])


def test_category_spending_none_becomes_uncategorised(sample_df):
    result = category_spending(sample_df)
    row = result[result["category"] == UNCATEGORISED]
    assert float(row["amount"].iloc[0]) == 50.0


def test_category_spending_blank_becomes_uncategorised():
    df = make_df([["2025-01-10", "Thing", 75.0, "expense", "  "]])
    result = category_spending(df)
    assert list(result["category"]) == [UNCATEGORISED]
    assert list(result["amount"]) == [75.0]


def test_category_spending_empty_df_returns_empty_with_columns():
    result = category_spending(make_df([]))
    assert result.empty
    assert list(result.columns) == ["category", "amount"]


def test_category_spending_income_only_returns_empty():
    df = make_df([["2025-01-05", "Salary", 1000.0, "income", "Salary"]])
    result = category_spending(df)
    assert result.empty
    assert list(result.columns) == ["category", "amount"]


def test_category_spending_missing_column_raises():
    df = pd.DataFrame({"type": ["expense"], "amount": [10.0]})
    with pytest.raises(ValueError):
        category_spending(df)


def test_savings_trend_monthly_values(sample_df):
    result = savings_trend(sample_df)
    assert list(result["month"]) == ["2025-01", "2025-02"]
    assert list(result["savings"]) == [700.0, 650.0]


def test_savings_trend_cumulative(sample_df):
    result = savings_trend(sample_df)
    assert list(result["cumulative_savings"]) == [700.0, 1350.0]


def test_savings_trend_empty_df():
    result = savings_trend(make_df([]))
    assert result.empty
    assert "cumulative_savings" in result.columns