"""Set monthly budgets per expense category and see how spending compares."""

import streamlit as st

from spendiq.analytics.budget_status import budget_status
from spendiq.analytics.comparison import available_months
from spendiq.config import EXPENSE_CATEGORIES
from spendiq.database.connection import connection_scope
from spendiq.database.repository import (
    delete_budget,
    get_all_transactions,
    get_budgets,
    set_budget,
)
from spendiq.database.schema import create_tables
from spendiq.utils.formatting import format_money, format_percent

st.title("Budgets")

st.subheader("Set or update a budget")
with st.form("budget_form"):
    category = st.selectbox("Category", list(EXPENSE_CATEGORIES))
    monthly_limit = st.number_input(
        "Monthly limit (₹)", min_value=0.01, value=5000.0, step=500.0, format="%.2f"
    )
    save_clicked = st.form_submit_button("Save budget")

if save_clicked:
    try:
        with connection_scope() as conn:
            create_tables(conn)
            set_budget(conn, category, monthly_limit)
    except ValueError as exc:
        st.error(f"Could not save: {exc}")
    else:
        st.success("Budget saved.")

st.subheader("Delete a budget")
delete_category = st.selectbox(
    "Category to delete", list(EXPENSE_CATEGORIES), key="delete_category"
)
if st.button("Delete budget"):
    with connection_scope() as conn:
        create_tables(conn)
        deleted = delete_budget(conn, delete_category)
    if deleted:
        st.success("Budget deleted.")
    else:
        st.error(f"No budget is set for {delete_category}.")

# Read AFTER the actions above, so a just-saved or deleted budget is reflected.
with connection_scope() as conn:
    create_tables(conn)
    budgets = get_budgets(conn)
    transactions = get_all_transactions(conn)

st.subheader("Current budgets")
if budgets.empty:
    st.info("No budgets set yet.")
else:
    current = budgets.copy()
    current["monthly_limit"] = current["monthly_limit"].apply(format_money)
    current = current.rename(
        columns={"category": "Category", "monthly_limit": "Monthly limit"}
    )
    st.dataframe(current, hide_index=True)

st.subheader("Budget status")
months = sorted(available_months(transactions))
if budgets.empty:
    st.info("Set a budget to see its status.")
elif not months:
    st.info("No transactions yet.")
else:
    month = st.selectbox("Month", months, index=len(months) - 1)
    status = budget_status(transactions, budgets, month)

    shown = status.copy()
    for column in ("monthly_limit", "spent", "remaining"):
        shown[column] = shown[column].apply(format_money)
    shown["percent_used"] = shown["percent_used"].apply(format_percent)
    shown = shown.rename(
        columns={
            "category": "Category",
            "monthly_limit": "Limit",
            "spent": "Spent",
            "remaining": "Remaining",
            "percent_used": "Used",
            "status": "Status",
        }
    )
    st.dataframe(shown, hide_index=True)