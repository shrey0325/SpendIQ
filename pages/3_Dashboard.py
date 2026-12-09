"""Dashboard: totals, monthly income vs expenses, savings trend, category spending."""

import pandas as pd
import streamlit as st

from spendiq.analytics.charts import (
    category_spending_figure,
    income_vs_expense_figure,
    savings_trend_figure,
)
from spendiq.analytics.dashboard_data import category_spending, savings_trend
from spendiq.analytics.summary import compute_totals
from spendiq.database.connection import connection_scope
from spendiq.database.repository import (
    get_all_transactions,
    get_transactions_between,
)
from spendiq.database.schema import create_tables
from spendiq.utils.formatting import format_money

st.title("Dashboard")

# Read everything once to find the available date range.
with connection_scope() as conn:
    create_tables(conn)
    all_df = get_all_transactions(conn)

if all_df.empty:
    st.info("No transactions yet. Upload a CSV or add one manually first.")
    st.stop()

dates = pd.to_datetime(all_df["date"])
min_date, max_date = dates.min().date(), dates.max().date()

selected = st.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

# While the user has picked only the first date, Streamlit returns 1 value.
if not isinstance(selected, (tuple, list)) or len(selected) != 2:
    st.info("Select both a start date and an end date.")
    st.stop()

start_date, end_date = selected

with connection_scope() as conn:
    df = get_transactions_between(conn, start_date.isoformat(), end_date.isoformat())

if df.empty:
    st.warning("No transactions in the selected date range.")
    st.stop()

totals = compute_totals(df)
rate = totals["savings_rate"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Income", f"₹{totals['income']:,.2f}")
col2.metric("Expenses", f"₹{totals['expenses']:,.2f}")
col3.metric("Savings", format_money(totals["savings"]))
col4.metric("Savings rate", "N/A" if rate is None else f"{rate:.1f}%")

trend = savings_trend(df)
st.plotly_chart(income_vs_expense_figure(trend), use_container_width=True)
st.plotly_chart(savings_trend_figure(trend), use_container_width=True)
st.plotly_chart(
    category_spending_figure(category_spending(df)), use_container_width=True
)

st.caption(f"{len(df)} transactions from {start_date} to {end_date}.")