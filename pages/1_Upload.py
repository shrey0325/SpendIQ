"""Upload page: validate a CSV, preview it, then import new rows into the DB."""

import io

import streamlit as st

from spendiq.data.validation import (
    CSVValidationError,
    read_csv_file,
    validate_transactions_df,
)
from spendiq.database.loader import import_transactions_file

st.title("Upload transactions")
st.write(
    "CSV columns: `date` (YYYY-MM-DD), `description`, `amount` (> 0), "
    "`type` (income/expense). Optional: `category`."
)

uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded is not None:
    # Fresh in-memory copy each time, because reading consumes the file.
    data = uploaded.getvalue()

    try:
        clean = validate_transactions_df(read_csv_file(io.BytesIO(data)))
    except CSVValidationError as exc:
        st.error("This file has problems. Fix them and upload again:")
        for problem in exc.problems:
            st.write(f"- {problem}")
    else:
        st.success(f"File is valid: {len(clean)} rows.")
        st.dataframe(clean.head(20), use_container_width=True)

        if st.button("Import into database"):
            try:
                inserted, skipped = import_transactions_file(io.BytesIO(data))
            except (ValueError, OSError) as exc:
                st.error(f"Import failed: {exc}")
            else:
                st.success(
                    f"Imported {inserted} new transactions, "
                    f"skipped {skipped} duplicates."
                )