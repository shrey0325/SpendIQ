"""Plain-language insights and exports. Pure functions: nothing is written to disk."""

import pandas as pd

from spendiq.analytics.anomalies import DEFAULT_MIN_GROUP_SIZE, REQUIRED_COLUMNS
from spendiq.analytics.budget_status import budget_status
from spendiq.analytics.comparison import available_months
from spendiq.analytics.dashboard_data import category_spending
from spendiq.analytics.summary import compute_totals, monthly_summary
from spendiq.analytics.unusual_view import METHOD_IQR, unusual_expense_view
from spendiq.config import TRANSACTION_COLUMNS
from spendiq.utils.formatting import format_money, format_percent

TOP_CATEGORIES = 3
NO_TRANSACTIONS = "No transactions yet."

# Status texts produced by budget_status().
_OVER = "Over budget"
_NEAR = "Near limit"
_WITHIN = "Within budget"
_NO_BUDGET = "No budget"


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _totals_line(transactions: pd.DataFrame) -> str:
    totals = compute_totals(transactions)
    rate = totals["savings_rate"]
    rate_text = "N/A (no income)" if rate is None else format_percent(rate)
    return (
        f"Total income {format_money(totals['income'])}, "
        f"expenses {format_money(totals['expenses'])}, "
        f"savings {format_money(totals['savings'])} (savings rate {rate_text})."
    )


def _top_categories_line(transactions: pd.DataFrame) -> str:
    spending = category_spending(transactions)
    total = float(spending["amount"].sum()) if not spending.empty else 0.0
    if total <= 0:
        return "No expenses yet."
    parts = []
    for row in spending.head(TOP_CATEGORIES).itertuples(index=False):
        share = row.amount / total * 100
        parts.append(f"{row.category} {format_money(row.amount)} ({format_percent(share)})")
    return "Top spending categories: " + ", ".join(parts) + "."


def _month_change_line(transactions: pd.DataFrame) -> str:
    monthly = monthly_summary(transactions).sort_values("month").reset_index(drop=True)
    if len(monthly) < 2:
        return "Only one month of data, so there is nothing to compare yet."

    previous = monthly.iloc[-2]
    latest = monthly.iloc[-1]
    latest_expenses = float(latest["expenses"])
    previous_expenses = float(previous["expenses"])
    change = latest_expenses - previous_expenses
    if change == 0:
        return (
            f"Expenses in {latest['month']} were {format_money(latest_expenses)}, "
            f"the same as {previous['month']}."
        )

    direction = "up" if change > 0 else "down"
    if previous_expenses > 0:
        percent_text = format_percent(change / previous_expenses * 100, signed=True)
    else:
        percent_text = "N/A"
    return (
        f"Expenses in {latest['month']} were {format_money(latest_expenses)}, "
        f"{direction} {format_money(abs(change))} ({percent_text}) from {previous['month']}."
    )


def _budget_line(transactions: pd.DataFrame, budgets, month: str) -> str:
    if budgets is None or budgets.empty:
        return "No budgets are set."
    status = budget_status(transactions, budgets, month)
    counts = status.loc[status["status"] != _NO_BUDGET, "status"].value_counts()
    over = int(counts.get(_OVER, 0))
    near = int(counts.get(_NEAR, 0))
    within = int(counts.get(_WITHIN, 0))
    return (
        f"Budgets for {month}: {over} over budget, {near} near the limit, "
        f"{within} within budget."
    )


def _unusual_line(transactions: pd.DataFrame) -> str:
    _, summary = unusual_expense_view(transactions, METHOD_IQR)
    if summary["checked"] == 0:
        return (
            "Not enough expenses per category to check for unusual spending "
            f"(each category needs {DEFAULT_MIN_GROUP_SIZE})."
        )
    flagged = summary["flagged"]
    if flagged == 0:
        return "No expense is unusually large for its category (IQR check)."
    verb = "expense is" if flagged == 1 else "expenses are"
    return (
        f"{flagged} {verb} unusually large for its category (IQR check); "
        "see the Unusual spending page."
    )


def build_insights(transactions: pd.DataFrame, budgets=None) -> list:
    """Five plain-language lines about the transactions (latest month for budgets).

    budgets is the DataFrame from get_budgets() (category, monthly_limit) or None.
    """
    _check_columns(transactions, REQUIRED_COLUMNS)
    if transactions.empty:
        return [NO_TRANSACTIONS]
    latest_month = available_months(transactions)[-1]
    return [
        _totals_line(transactions),
        _top_categories_line(transactions),
        _month_change_line(transactions),
        _budget_line(transactions, budgets, latest_month),
        _unusual_line(transactions),
    ]


def transactions_csv(transactions: pd.DataFrame) -> str:
    """The transactions as CSV text with exactly the upload columns (no id)."""
    _check_columns(transactions, TRANSACTION_COLUMNS)
    return transactions[TRANSACTION_COLUMNS].to_csv(index=False)


def markdown_report(transactions: pd.DataFrame, budgets=None) -> str:
    """A small Markdown report: the insights and a month-by-month table."""
    insights = build_insights(transactions, budgets)
    lines = ["# SpendIQ report", "", "## Insights", ""]
    lines += [f"- {text}" for text in insights]

    if not transactions.empty:
        monthly = monthly_summary(transactions).sort_values("month")
        lines += [
            "",
            "## By month",
            "",
            "| Month | Income | Expenses | Savings |",
            "|---|---|---|---|",
        ]
        for row in monthly.itertuples(index=False):
            lines.append(
                f"| {row.month} | {format_money(row.income)} | "
                f"{format_money(row.expenses)} | {format_money(row.savings)} |"
            )

    lines += ["", "_Generated by SpendIQ from the stored transactions._"]
    return "\n".join(lines) + "\n"