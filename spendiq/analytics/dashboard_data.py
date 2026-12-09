"""Pure functions that prepare data for the dashboard charts.

No Streamlit, no SQL, no Plotly here: DataFrame in, DataFrame out.
"""

import pandas as pd

from spendiq.analytics.summary import monthly_summary

UNCATEGORISED = "Uncategorised"


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def category_spending(df: pd.DataFrame) -> pd.DataFrame:
    """Total expense per category, biggest first.

    Income rows are ignored. Missing or blank categories are grouped
    under "Uncategorised". Returns columns: category, amount.
    """
    _check_columns(df, ["type", "category", "amount"])

    expenses = df[df["type"] == "expense"]
    if expenses.empty:
        return pd.DataFrame(
            {
                "category": pd.Series(dtype="object"),
                "amount": pd.Series(dtype="float64"),
            }
        )

    category = expenses["category"].fillna("").astype(str).str.strip()
    category = category.where(category != "", UNCATEGORISED)

    result = (
        expenses.assign(category=category, amount=expenses["amount"].astype(float))
        .groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )
    result["amount"] = result["amount"].round(2)
    return result


def savings_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly income, expenses, savings plus running (cumulative) savings.

    Returns columns: month, income, expenses, savings, cumulative_savings.
    """
    monthly = monthly_summary(df).sort_values("month").reset_index(drop=True)
    monthly["cumulative_savings"] = monthly["savings"].cumsum().round(2)
    return monthly