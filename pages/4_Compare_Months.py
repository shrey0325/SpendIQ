"""Compare two months: income, expenses, savings and spending per category."""

import pandas as pd
import streamlit as st

from spendiq.analytics.charts import category_comparison_figure
from spendiq.analytics.comparison import (
    available_months,
    category_comparison,
    compare_months,
)
from spendiq.database.connection import connection_scope
from spendiq.database.repository import get_all_transactions
from spendiq.database.schema import create_tables
from spendiq.utils.formatting import format_money, format_percent

st.title("Compare months")


def comparison_table(frame, label_column, label_title, baseline_month, current_month):
    """Turn a comparison DataFrame into a display-ready table of strings."""
    return pd.DataFrame(
        {
            label_title: frame[label_column],
            baseline_month: frame["baseline"].map(format_money),
            current_month: frame["current"].map(format_money),
            "Change": frame["change"].map(format_money),
            "Change %": frame["change_pct"].map(lambda v: format_percent(v, signed=True)),
        }
    )


with connection_scope() as conn:
    create_tables(conn)
    df = get_all_transactions(conn)

months = available_months(df)
if len(months) < 2:
    st.info(
        "You need transactions in at least two different months to compare. "
        "Upload a CSV or add transactions first."
    )
    st.stop()

col_a, col_b = st.columns(2)
baseline_month = col_a.selectbox("Baseline month (earlier)", months, index=len(months) - 2)
current_month = col_b.selectbox("Current month", months, index=len(months) - 1)

if baseline_month == current_month:
    st.warning("Pick two different months.")
    st.stop()

st.subheader("Income, expenses and savings")
totals = compare_months(df, baseline_month, current_month)
st.dataframe(
    comparison_table(totals, "metric", "Metric", baseline_month, current_month),
    hide_index=True,
    width="stretch",
)

st.subheader("Spending by category")
categories = category_comparison(df, baseline_month, current_month)
if categories.empty:
    st.info("No expenses in either month.")
else:
    st.plotly_chart(
        category_comparison_figure(categories, baseline_month, current_month),
        width="stretch",
    )
    st.dataframe(
        comparison_table(categories, "category", "Category", baseline_month, current_month),
        hide_index=True,
        width="stretch",
    )
    st.caption("Change % shows N/A when the baseline month had no spending in that category.")