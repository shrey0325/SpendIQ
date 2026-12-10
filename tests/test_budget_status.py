import pandas as pd
import pytest

from spendiq.analytics.budget_status import (
    NEAR_LIMIT,
    NO_BUDGET,
    OVER_BUDGET,
    STATUS_COLUMNS,
    WITHIN_BUDGET,
    budget_status,
)
from spendiq.config import TRANSACTION_COLUMNS


def make_df(rows):
    return pd.DataFrame(rows, columns=TRANSACTION_COLUMNS)


def make_budgets(rows):
    return pd.DataFrame(rows, columns=["category", "monthly_limit"])


def row(result, category):
    return result[result["category"] == category].iloc[0]


@pytest.fixture
def transactions():
    return make_df(
        [
            ["2025-01-10", "Pizza", 900.0, "expense", "Food & Dining"],
            ["2025-02-05", "Salary", 1000.0, "income", "Salary"],
            ["2025-02-10", "Burger", 900.0, "expense", "Food & Dining"],
            ["2025-02-12", "Vegetables", 100.0, "expense", "Groceries"],
            ["2025-02-15", "Bus pass", 50.0, "expense", "Transport"],
            ["2025-02-20", "Mystery", 30.0, "expense", None],
        ]
    )


@pytest.fixture
def budgets():
    return make_budgets(
        [
            ["Food & Dining", 1000.0],
            ["Transport", 40.0],
            ["Rent", 500.0],
            ["Groceries", 200.0],
        ]
    )


def test_columns_and_row_order(transactions, budgets):
    result = budget_status(transactions, budgets, "2025-02")
    assert list(result.columns) == STATUS_COLUMNS
    assert list(result["category"]) == [
        "Transport",
        "Food & Dining",
        "Groceries",
        "Rent",
        "Uncategorised",
    ]


def test_values_for_budgeted_categories(transactions, budgets):
    result = budget_status(transactions, budgets, "2025-02")

    transport = row(result, "Transport")
    assert transport["monthly_limit"] == 40.0
    assert transport["spent"] == 50.0
    assert transport["remaining"] == -10.0
    assert transport["percent_used"] == 125.0
    assert transport["status"] == OVER_BUDGET

    food = row(result, "Food & Dining")
    assert (food["monthly_limit"], food["spent"], food["remaining"]) == (1000.0, 900.0, 100.0)
    assert food["percent_used"] == 90.0
    assert food["status"] == NEAR_LIMIT

    groceries = row(result, "Groceries")
    assert groceries["percent_used"] == 50.0
    assert groceries["status"] == WITHIN_BUDGET

    rent = row(result, "Rent")
    assert (rent["spent"], rent["remaining"], rent["percent_used"]) == (0.0, 500.0, 0.0)
    assert rent["status"] == WITHIN_BUDGET


def test_spending_exactly_at_limit_is_near_not_over(transactions):
    result = budget_status(transactions, make_budgets([["Groceries", 100.0]]), "2025-02")
    groceries = row(result, "Groceries")
    assert groceries["remaining"] == 0.0
    assert groceries["percent_used"] == 100.0
    assert groceries["status"] == NEAR_LIMIT


def test_spending_without_budget_is_listed_as_no_budget(transactions, budgets):
    result = budget_status(transactions, budgets, "2025-02")
    uncategorised = row(result, "Uncategorised")
    assert uncategorised["spent"] == 30.0
    assert uncategorised["status"] == NO_BUDGET
    assert pd.isna(uncategorised["monthly_limit"])
    assert pd.isna(uncategorised["remaining"])
    assert pd.isna(uncategorised["percent_used"])


def test_income_is_ignored(transactions, budgets):
    result = budget_status(transactions, budgets, "2025-02")
    assert "Salary" not in list(result["category"])


def test_only_selected_month_counts(transactions):
    result = budget_status(transactions, make_budgets([["Food & Dining", 1000.0]]), "2025-01")
    assert list(result["category"]) == ["Food & Dining"]
    assert row(result, "Food & Dining")["spent"] == 900.0


def test_no_budgets_marks_all_spending_as_no_budget(transactions):
    result = budget_status(transactions, make_budgets([]), "2025-02")
    assert list(result["category"]) == [
        "Food & Dining",
        "Groceries",
        "Transport",
        "Uncategorised",
    ]
    assert set(result["status"]) == {NO_BUDGET}
    assert result["percent_used"].isna().all()


def test_no_transactions_gives_zero_spent(budgets):
    result = budget_status(make_df([]), budgets, "2025-02")
    assert len(result) == 4
    assert (result["spent"] == 0.0).all()
    assert (result["percent_used"] == 0.0).all()
    assert set(result["status"]) == {WITHIN_BUDGET}


def test_both_empty_returns_empty_with_columns():
    result = budget_status(make_df([]), make_budgets([]), "2025-02")
    assert result.empty
    assert list(result.columns) == STATUS_COLUMNS


@pytest.mark.parametrize("bad_month", ["2025-13", "Feb 2025", None])
def test_invalid_month_raises(transactions, budgets, bad_month):
    with pytest.raises(ValueError):
        budget_status(transactions, budgets, bad_month)


def test_missing_transaction_columns_raises(budgets):
    with pytest.raises(ValueError):
        budget_status(pd.DataFrame({"date": ["2025-02-01"]}), budgets, "2025-02")


def test_missing_budget_columns_raises(transactions):
    with pytest.raises(ValueError):
        budget_status(transactions, pd.DataFrame({"category": ["Rent"]}), "2025-02")


def test_duplicate_budget_category_raises(transactions):
    duplicated = make_budgets([["Rent", 100.0], ["Rent", 200.0]])
    with pytest.raises(ValueError):
        budget_status(transactions, duplicated, "2025-02")


def test_non_positive_limit_raises(transactions):
    with pytest.raises(ValueError):
        budget_status(transactions, make_budgets([["Rent", 0.0]]), "2025-02")


def test_custom_near_threshold(transactions, budgets):
    result = budget_status(transactions, budgets, "2025-02", near_threshold=95.0)
    assert row(result, "Food & Dining")["status"] == WITHIN_BUDGET


@pytest.mark.parametrize("bad_threshold", [0, -1, 101])
def test_invalid_near_threshold_raises(transactions, budgets, bad_threshold):
    with pytest.raises(ValueError):
        budget_status(transactions, budgets, "2025-02", near_threshold=bad_threshold)