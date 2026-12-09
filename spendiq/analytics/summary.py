"""Income / expense / savings calculations on a transactions DataFrame."""

import pandas as pd

MONTHLY_COLUMNS = ["month", "income", "expenses", "savings"]


def _check_columns(df, required):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def compute_totals(df):
    """Return total income, expenses, savings and savings rate (%).

    savings_rate is None when income is 0 (avoids division by zero).
    """
    _check_columns(df, ["type", "amount"])
    income = float(df.loc[df["type"] == "income", "amount"].sum())
    expenses = float(df.loc[df["type"] == "expense", "amount"].sum())
    savings = income - expenses
    savings_rate = savings / income * 100 if income > 0 else None
    return {
        "income": income,
        "expenses": expenses,
        "savings": savings,
        "savings_rate": savings_rate,
    }


def monthly_summary(df):
    """Return one row per month: month (YYYY-MM), income, expenses, savings."""
    _check_columns(df, ["date", "type", "amount"])
    if df.empty:
        return pd.DataFrame(columns=MONTHLY_COLUMNS)

    month = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    pivot = df.assign(month=month).pivot_table(
        index="month", columns="type", values="amount", aggfunc="sum", fill_value=0.0
    )
    for col in ("income", "expense"):  # a month may have only one kind
        if col not in pivot.columns:
            pivot[col] = 0.0

    out = pivot[["income", "expense"]].rename(columns={"expense": "expenses"})
    out["savings"] = out["income"] - out["expenses"]
    out.columns.name = None
    return out.reset_index()[MONTHLY_COLUMNS]