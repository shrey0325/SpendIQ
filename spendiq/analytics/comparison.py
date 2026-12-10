"""Compare two months: totals (income/expenses/savings) and per-category spending.

Pure functions: DataFrame in, DataFrame out. No Streamlit and no SQL here.
"""

import re

import pandas as pd

from spendiq.analytics.dashboard_data import category_spending
from spendiq.analytics.summary import monthly_summary

MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
COMPARISON_COLUMNS = ["metric", "baseline", "current", "change", "change_pct"]
CATEGORY_COLUMNS = ["category", "baseline", "current", "change", "change_pct"]


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _check_month(month) -> None:
    if not isinstance(month, str) or not MONTH_PATTERN.match(month):
        raise ValueError(f"Month must look like YYYY-MM (for example 2025-03), got {month!r}")


def _add_change_columns(result: pd.DataFrame) -> pd.DataFrame:
    """Add change and change_pct. change_pct is NaN when baseline is 0."""
    change = (result["current"] - result["baseline"]).round(2)
    pct = (change / result["baseline"].abs() * 100).where(result["baseline"] != 0).round(1)
    return result.assign(change=change, change_pct=pct)


def available_months(df: pd.DataFrame) -> list:
    """Sorted list of months (YYYY-MM) that have at least one transaction."""
    _check_columns(df, ["date"])
    if df.empty:
        return []
    months = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    return sorted(months.unique())


def compare_months(df: pd.DataFrame, baseline_month: str, current_month: str) -> pd.DataFrame:
    """Compare income, expenses and savings of two months.

    A month with no transactions counts as 0.
    Returns columns: metric, baseline, current, change, change_pct.
    """
    _check_month(baseline_month)
    _check_month(current_month)
    monthly = monthly_summary(df).set_index("month")

    def value(month: str, column: str) -> float:
        if month in monthly.index:
            return round(float(monthly.loc[month, column]), 2)
        return 0.0

    rows = [
        {
            "metric": label,
            "baseline": value(baseline_month, column),
            "current": value(current_month, column),
        }
        for label, column in (
            ("Income", "income"),
            ("Expenses", "expenses"),
            ("Savings", "savings"),
        )
    ]
    result = pd.DataFrame(rows, columns=["metric", "baseline", "current"])
    return _add_change_columns(result)[COMPARISON_COLUMNS]


def _month_category_totals(df: pd.DataFrame, month: str) -> pd.Series:
    """Expense total per category for one month, indexed by category."""
    if df.empty:
        return pd.Series(dtype="float64")
    in_month = df[pd.to_datetime(df["date"]).dt.to_period("M").astype(str) == month]
    return category_spending(in_month).set_index("category")["amount"]


def category_comparison(df: pd.DataFrame, baseline_month: str, current_month: str) -> pd.DataFrame:
    """Compare expense per category between two months (expenses only).

    Categories missing in one month count as 0. Biggest increase comes first.
    Returns columns: category, baseline, current, change, change_pct.
    """
    _check_month(baseline_month)
    _check_month(current_month)
    _check_columns(df, ["date", "type", "category", "amount"])

    baseline = _month_category_totals(df, baseline_month)
    current = _month_category_totals(df, current_month)
    categories = baseline.index.union(current.index)

    result = pd.DataFrame(
        {
            "category": list(categories),
            "baseline": baseline.reindex(categories, fill_value=0.0).to_numpy(dtype=float),
            "current": current.reindex(categories, fill_value=0.0).to_numpy(dtype=float),
        }
    )
    result = _add_change_columns(result)
    result = result.sort_values("change", ascending=False, kind="stable").reset_index(drop=True)
    return result[CATEGORY_COLUMNS]