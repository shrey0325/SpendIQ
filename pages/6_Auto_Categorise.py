"""Suggest categories for uncategorised expenses and apply them on request."""

import streamlit as st

from spendiq.config import CATEGORISER_MODEL_PATH
from spendiq.database.connection import connection_scope
from spendiq.database.repository import get_all_transactions, update_missing_categories
from spendiq.database.schema import create_tables
from spendiq.ml.categoriser import DEFAULT_CONFIDENCE_THRESHOLD, load_model
from spendiq.ml.suggestions import assignments_from_suggestions, suggest_categories
from spendiq.utils.formatting import format_percent

st.title("Auto-categorise")

message = st.session_state.pop("auto_categorise_message", None)
if message:
    st.success(message)

if not CATEGORISER_MODEL_PATH.is_file():
    st.info(
        "No trained model yet. Run `python -m scripts.train_categoriser` "
        "in the terminal, then reload this page."
    )
    st.stop()

try:
    model = load_model(CATEGORISER_MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

with connection_scope() as conn:
    create_tables(conn)
    transactions = get_all_transactions(conn)

suggestions = suggest_categories(transactions, model)
if suggestions.empty:
    st.info("No uncategorised expenses.")
    st.stop()

assignments = assignments_from_suggestions(suggestions)
st.write(
    f"{len(suggestions)} uncategorised expenses, "
    f"{len(assignments)} with a suggestion "
    f"(minimum confidence {format_percent(DEFAULT_CONFIDENCE_THRESHOLD * 100)})."
)
st.caption(
    "Suggestions are only reliable for merchants the model has seen before. "
    "Rows it is not sure about are left empty."
)

shown = suggestions.copy()
shown["category"] = shown["category"].fillna("(not sure)")
shown["confidence"] = shown["confidence"].apply(lambda v: format_percent(v * 100))
shown = shown.rename(
    columns={
        "id": "ID",
        "text": "Description",
        "category": "Suggested category",
        "confidence": "Confidence",
    }
)
st.dataframe(shown, hide_index=True)

if not assignments:
    st.info("The model is not confident enough about any of them. Nothing to apply.")
    st.stop()

if st.button("Apply suggestions"):
    with connection_scope() as conn:
        create_tables(conn)
        updated = update_missing_categories(conn, assignments)
    st.session_state["auto_categorise_message"] = f"Updated {updated} transactions."
    st.rerun()