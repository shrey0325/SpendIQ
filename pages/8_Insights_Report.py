"""Plain-language insights and downloads. Read-only: nothing is saved."""

import streamlit as st

from spendiq.analytics.insights import (
    build_insights,
    markdown_report,
    transactions_csv,
)
from spendiq.database.connection import connection_scope
from spendiq.database.repository import get_all_transactions, get_budgets
from spendiq.database.schema import create_tables

st.title("Insights and report")

with connection_scope() as conn:
    create_tables(conn)
    transactions = get_all_transactions(conn)
    budgets = get_budgets(conn)

if transactions.empty:
    st.info("No transactions yet.")
    st.stop()

for line in build_insights(transactions, budgets):
    st.write(f"- {line}")

st.download_button(
    "Download transactions (CSV)",
    transactions_csv(transactions),
    file_name="spendiq_transactions.csv",
    mime="text/csv",
)
st.download_button(
    "Download report (Markdown)",
    markdown_report(transactions, budgets),
    file_name="spendiq_report.md",
    mime="text/markdown",
)