import pandas as pd
import pytest

from spendiq.analytics.charts import (
    category_spending_figure,
    income_vs_expense_figure,
    savings_trend_figure,
)
from spendiq.analytics.dashboard_data import category_spending, savings_trend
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
        ]
    )


def test_income_vs_expense_has_two_traces_with_values(sample_df):
    fig = income_vs_expense_figure(savings_trend(sample_df))
    assert [t.name for t in fig.data] == ["Income", "Expenses"]
    assert list(fig.data[0].y) == [1000.0, 1000.0]
    assert list(fig.data[1].y) == [300.0, 300.0]
    assert list(fig.data[0].x) == ["2025-01", "2025-02"]


def test_income_vs_expense_empty_shows_message():
    fig = income_vs_expense_figure(savings_trend(make_df([])))
    assert len(fig.data) == 0
    assert len(fig.layout.annotations) == 1


def test_income_vs_expense_missing_columns_raises():
    with pytest.raises(ValueError):
        income_vs_expense_figure(pd.DataFrame({"month": ["2025-01"]}))


def test_savings_trend_figure_has_monthly_and_cumulative_lines(sample_df):
    fig = savings_trend_figure(savings_trend(sample_df))
    assert [t.name for t in fig.data] == ["Monthly savings", "Cumulative savings"]
    assert list(fig.data[0].y) == [700.0, 700.0]
    assert list(fig.data[1].y) == [700.0, 1400.0]


def test_savings_trend_figure_empty_shows_message():
    fig = savings_trend_figure(savings_trend(make_df([])))
    assert len(fig.data) == 0
    assert len(fig.layout.annotations) == 1


def test_savings_trend_figure_missing_columns_raises():
    with pytest.raises(ValueError):
        savings_trend_figure(pd.DataFrame({"month": ["2025-01"]}))


def test_category_figure_horizontal_bar_values(sample_df):
    fig = category_spending_figure(category_spending(sample_df))
    assert len(fig.data) == 1
    assert fig.data[0].orientation == "h"
    assert list(fig.data[0].y) == ["Food & Dining", "Groceries"]
    assert list(fig.data[0].x) == [500.0, 100.0]


def test_category_figure_empty_shows_message():
    fig = category_spending_figure(category_spending(make_df([])))
    assert len(fig.data) == 0
    assert len(fig.layout.annotations) == 1


def test_category_figure_missing_columns_raises():
    with pytest.raises(ValueError):
        category_spending_figure(pd.DataFrame({"category": ["Food"]}))