"""Add one income or expense by hand, and see the savings summary."""

import streamlit as st

from spendiq.analytics.summary import compute_totals
from spendiq.config import EXPENSE_CATEGORIES, INCOME_CATEGORIES, TRANSACTION_TYPES
from spendiq.database.connection import connection_scope
from spendiq.database.repository import add_transaction, get_all_transactions
from spendiq.database.schema import create_tables
from spendiq.utils.formatting import format_money

NO_CATEGORY = "(none)"

st.title("Add a transaction")

# Type is chosen OUTSIDE the form. Widgets inside st.form do not rerun the
# script until submit, so the category list could not follow the type.
tx_type = st.radio("Type", TRANSACTION_TYPES, horizontal=True)
categories = EXPENSE_CATEGORIES if tx_type == "expense" else INCOME_CATEGORIES

with st.form("entry_form"):
    date = st.date_input("Date")
    description = st.text_input("Description")
    amount = st.number_input(
        "Amount (₹)", min_value=0.01, value=100.0, step=10.0, format="%.2f"
    )
    category = st.selectbox("Category (optional)", [NO_CATEGORY] + list(categories))
    submitted = st.form_submit_button("Add transaction")

if submitted:
    try:
        with connection_scope() as conn:
            create_tables(conn)
            add_transaction(
                conn,
                date,
                description,
                amount,
                tx_type,
                None if category == NO_CATEGORY else category,
            )
    except ValueError as exc:
        st.error(f"Could not add: {exc}")
    else:
        st.success("Transaction added.")

# Read AFTER the form handling, so a just-added row is already included.
with connection_scope() as conn:
    create_tables(conn)
    df = get_all_transactions(conn)

totals = compute_totals(df)
rate = totals["savings_rate"]

st.subheader("Summary (all transactions)")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Income", f"₹{totals['income']:,.2f}")
col2.metric("Expenses", f"₹{totals['expenses']:,.2f}")
col3.metric("Savings", format_money(totals["savings"]))
col4.metric("Savings rate", "N/A" if rate is None else f"{rate:.1f}%")

st.subheader("Recent transactions")
st.dataframe(df.tail(10).iloc[::-1])