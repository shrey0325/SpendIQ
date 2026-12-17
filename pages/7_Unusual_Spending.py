"""Find unusually large expenses. Read-only: nothing is saved."""

import streamlit as st

from spendiq.analytics.unusual_view import (
    METHOD_FOREST,
    METHOD_IQR,
    unusual_expense_view,
)
from spendiq.database.connection import connection_scope
from spendiq.database.repository import get_all_transactions
from spendiq.database.schema import create_tables
from spendiq.utils.formatting import format_money

st.title("Unusual spending")

with connection_scope() as conn:
    create_tables(conn)
    transactions = get_all_transactions(conn)

if transactions.empty:
    st.info("No transactions yet.")
    st.stop()

LABELS = {METHOD_IQR: "IQR (recommended)", METHOD_FOREST: "Isolation Forest"}
method = st.radio(
    "Method", list(LABELS), format_func=LABELS.get, horizontal=True
)

contamination = "auto"
if method == METHOD_FOREST:
    contamination = st.selectbox("Contamination", ["auto", 0.05])
    st.caption(
        "Isolation Forest ranks expenses by how easy they are to isolate. It also "
        "marks some of the most extreme normal expenses, so a flag means "
        "'among the most unusual', not 'wrong'. Contamination is not the share "
        "of flagged rows. In a synthetic test with injected expenses it caught "
        "amounts of about 2x the category median, but also flagged roughly 3 to "
        "22 normal expenses."
    )
else:
    st.caption(
        "An expense is flagged when it is above Q3 + 1.5 x IQR of its own "
        "category, so rent is only compared with rent. In a synthetic test with "
        "injected expenses it flagged no normal expense, but it only caught "
        "injected ones of about 3x the category median or more."
    )

table, summary = unusual_expense_view(transactions, method, contamination)

st.write(
    f"{summary['expenses']} expenses, {summary['checked']} checked, "
    f"{summary['categories_not_checked']} categories too small to check, "
    f"{summary['flagged']} flagged."
)

if table.empty:
    st.info("Nothing unusual found.")
    st.stop()

shown = table.copy()
shown["amount"] = shown["amount"].apply(format_money)
if method == METHOD_IQR:
    shown["upper_limit"] = shown["upper_limit"].apply(format_money)
    shown["above_limit"] = shown["above_limit"].apply(format_money)
    shown = shown.rename(
        columns={
            "date": "Date",
            "description": "Description",
            "amount": "Amount",
            "group": "Category",
            "upper_limit": "Upper limit",
            "above_limit": "Above limit",
        }
    )
else:
    shown["ratio_to_median"] = shown["ratio_to_median"].apply(lambda v: f"{v:.2f}x")
    shown["anomaly_score"] = shown["anomaly_score"].round(3)
    shown = shown.rename(
        columns={
            "date": "Date",
            "description": "Description",
            "amount": "Amount",
            "group": "Category",
            "ratio_to_median": "Times category median",
            "anomaly_score": "Score",
        }
    )
st.dataframe(shown, hide_index=True)