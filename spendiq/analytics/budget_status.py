"""Budget status for one month: spent vs monthly limit, per category.

Pure function: DataFrames in, DataFrame out. No Streamlit and no SQL here.
"""

import pandas as pd

from spendiq.analytics.comparison import MONTH_PATTERN
from spendiq.analytics.dashboard_data import category_spending

NEAR_LIMIT_PERCENT = 80.0
WITHIN_BUDGET = "Within budget"
NEAR_LIMIT = "Near limit"
OVER_BUDGET = "Over budget"
NO_BUDGET = "No budget"
STATUS_COLUMNS = [
    "category",
    "monthly_limit",
    "spent",
    "remaining",
    "percent_used",
    "status",
]


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _check_month(month) -> None:
    if not isinstance(month, str) or not MONTH_PATTERN.match(month):
        raise ValueError(f"Month must look like YYYY-MM (for example 2025-03), got {month!r}")


def _month_spending(transactions: pd.DataFrame, month: str) -> pd.Series:
    """Expense total per category for one month, indexed by category."""
    if transactions.empty:
        return pd.Series(dtype="float64")
    months = pd.to_datetime(transactions["date"]).dt.to_period("M").astype(str)
    return category_spending(transactions[months == month]).set_index("category")["amount"]


def budget_status(
    transactions: pd.DataFrame,
    budgets: pd.DataFrame,
    month: str,
    near_threshold: float = NEAR_LIMIT_PERCENT,
) -> pd.DataFrame:
    """Compare one month's spending with the budgets.

    Budgeted categories come first (highest percent used first, categories
    with no spending included). Categories with spending but no budget come
    last with status "No budget".
    Returns columns: category, monthly_limit, spent, remaining, percent_used, status.
    """
    _check_month(month)
    _check_columns(transactions, ["date", "type", "category", "amount"])
    _check_columns(budgets, ["category", "monthly_limit"])
    if not 0 < near_threshold <= 100:
        raise ValueError(f"near_threshold must be above 0 and at most 100, got {near_threshold!r}")
    if budgets["category"].duplicated().any():
        raise ValueError("Each category can have only one budget")

    limits = budgets.set_index("category")["monthly_limit"].astype(float)
    if limits.isna().any() or (limits <= 0).any():
        raise ValueError("Every monthly limit must be a number greater than 0")

    spent = _month_spending(transactions, month)

    budgeted = pd.DataFrame(
        {
            "category": list(limits.index),
            "monthly_limit": limits.to_numpy(),
            "spent": spent.reindex(limits.index, fill_value=0.0).to_numpy(dtype=float),
        }
    )
    percent = budgeted["spent"] * 100 / budgeted["monthly_limit"]
    over = budgeted["spent"] > budgeted["monthly_limit"]
    near = ~over & (percent >= near_threshold)
    status = pd.Series(WITHIN_BUDGET, index=budgeted.index, dtype=object)
    status[near] = NEAR_LIMIT
    status[over] = OVER_BUDGET

    budgeted = budgeted.assign(
        remaining=(budgeted["monthly_limit"] - budgeted["spent"]).round(2),
        percent_used=percent,
        status=status,
    )
    budgeted = budgeted.sort_values("percent_used", ascending=False, kind="stable")
    budgeted["percent_used"] = budgeted["percent_used"].round(1)

    unbudgeted_spent = spent[~spent.index.isin(limits.index)]
    unbudgeted = pd.DataFrame(
        {
            "category": list(unbudgeted_spent.index),
            "monthly_limit": float("nan"),
            "spent": unbudgeted_spent.to_numpy(dtype=float),
            "remaining": float("nan"),
            "percent_used": float("nan"),
            "status": NO_BUDGET,
        }
    )

    frames = [frame for frame in (budgeted, unbudgeted) if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=STATUS_COLUMNS)
    return pd.concat(frames, ignore_index=True)[STATUS_COLUMNS]