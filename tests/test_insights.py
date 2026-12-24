"""Tests for insights and exports."""

import io

import pandas as pd
import pytest

from spendiq.analytics.insights import (
    NO_TRANSACTIONS,
    build_insights,
    markdown_report,
    transactions_csv,
)
from spendiq.config import TRANSACTION_COLUMNS
from spendiq.data.validation import read_csv_file, validate_transactions_df

COLUMNS = ["id", "date", "description", "amount", "type", "category"]


def _tx(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def _base():
    return _tx(
        [
            (1, "2025-01-05", "Salary", 1000.0, "income", "Salary"),
            (2, "2025-01-10", "Big shop", 300.0, "expense", "Groceries"),
            (3, "2025-01-01", "House rent", 200.0, "expense", "Rent"),
            (4, "2025-02-05", "Salary", 1000.0, "income", "Salary"),
            (5, "2025-02-10", "Big shop", 600.0, "expense", "Groceries"),
            (6, "2025-02-01", "House rent", 200.0, "expense", "Rent"),
        ]
    )


def _budgets():
    return pd.DataFrame(
        {"category": ["Groceries", "Rent"], "monthly_limit": [500.0, 1000.0]}
    )


def _group(category, amounts, start_id=1):
    return [
        (start_id + i, "2025-01-05", f"{category} {i}", float(a), "expense", category)
        for i, a in enumerate(amounts)
    ]


def test_returns_five_lines_for_normal_data():
    assert len(build_insights(_base(), _budgets())) == 5


def test_totals_line():
    line = build_insights(_base(), _budgets())[0]

    assert "₹2,000.00" in line
    assert "₹1,300.00" in line
    assert "₹700.00" in line
    assert "35.0%" in line


def test_top_categories_line():
    line = build_insights(_base(), _budgets())[1]

    assert line.startswith("Top spending categories: Groceries ₹900.00 (69.2%)")
    assert "Rent ₹400.00 (30.8%)" in line


def test_month_change_line():
    line = build_insights(_base(), _budgets())[2]

    assert "2025-02" in line and "₹800.00" in line
    assert "up ₹300.00" in line
    assert "+60.0%" in line
    assert "2025-01" in line


def test_single_month_has_nothing_to_compare():
    january = _base()[_base()["date"].str.startswith("2025-01")]

    assert "Only one month" in build_insights(january, None)[2]


def test_previous_month_without_expenses_has_no_percentage():
    df = _tx(
        [
            (1, "2025-01-05", "Salary", 1000.0, "income", "Salary"),
            (2, "2025-02-05", "Salary", 1000.0, "income", "Salary"),
            (3, "2025-02-10", "Shop", 100.0, "expense", "Groceries"),
        ]
    )

    assert "up ₹100.00 (N/A)" in build_insights(df, None)[2]


def test_budget_counts_for_the_latest_month():
    line = build_insights(_base(), _budgets())[3]

    assert "2025-02" in line
    assert "1 over budget" in line
    assert "0 near the limit" in line
    assert "1 within budget" in line


@pytest.mark.parametrize("budgets", [None, pd.DataFrame(columns=["category", "monthly_limit"])])
def test_no_budgets(budgets):
    assert build_insights(_base(), budgets)[3] == "No budgets are set."


def test_unusual_line_without_enough_data():
    assert "Not enough expenses per category" in build_insights(_base(), None)[4]


def test_unusual_line_flags_an_outlier():
    normal = [100 + (i % 5) for i in range(30)]
    df = _tx(_group("Groceries", normal + [5000]))

    assert "1 expense is unusually large" in build_insights(df, None)[4]


def test_unusual_line_when_nothing_is_flagged():
    df = _tx(_group("Groceries", [100] * 8))

    assert "No expense is unusually large" in build_insights(df, None)[4]


def test_empty_transactions():
    assert build_insights(pd.DataFrame(columns=COLUMNS), None) == [NO_TRANSACTIONS]


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="Missing required columns"):
        build_insights(pd.DataFrame({"amount": [1.0]}), None)


def test_csv_has_upload_columns_and_round_trips():
    base = _base()

    text = transactions_csv(base)
    clean = validate_transactions_df(read_csv_file(io.StringIO(text)))

    assert text.splitlines()[0] == ",".join(TRANSACTION_COLUMNS)
    assert len(clean) == len(base)
    assert clean["amount"].sum() == pytest.approx(base["amount"].sum())


def test_csv_missing_columns_raise():
    with pytest.raises(ValueError, match="Missing required columns"):
        transactions_csv(pd.DataFrame({"amount": [1.0]}))


def test_markdown_report_has_insights_and_month_table():
    report = markdown_report(_base(), _budgets())

    assert report.startswith("# SpendIQ report")
    assert "## Insights" in report
    assert "| Month | Income | Expenses | Savings |" in report
    assert "| 2025-01 | ₹1,000.00 | ₹500.00 | ₹500.00 |" in report
    assert report.endswith("\n")


def test_markdown_report_for_no_transactions():
    report = markdown_report(pd.DataFrame(columns=COLUMNS), None)

    assert NO_TRANSACTIONS in report
    assert "| Month |" not in report