"""Prepare transaction descriptions for the categoriser.

Pure functions: DataFrame in, DataFrame out. No scikit-learn, no SQL and no
Streamlit here, so they can be tested without training any model.
"""

import re

import pandas as pd

from spendiq.config import TRANSACTION_TYPES

TEXT_COLUMN = "text"
LABEL_COLUMN = "category"

_NON_LETTERS = re.compile(r"[^a-z]+")


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _check_type(tx_type) -> None:
    if tx_type not in TRANSACTION_TYPES:
        raise ValueError(f"Type must be one of {TRANSACTION_TYPES}, got {tx_type!r}")


def _has_category(categories: pd.Series) -> pd.Series:
    """True where a real category is present (not missing, not blank)."""
    return categories.notna() & (categories.astype(str).str.strip() != "")


def normalise_description(description) -> str:
    """Lower-case the description and keep only letters.

    "UPI/OLA/90957" becomes "upi ola". Digits are dropped because they are
    mostly random transaction ids that say nothing about the category.
    Missing values (and text with no letters at all) become "".
    """
    if description is None or pd.isna(description):
        return ""
    return _NON_LETTERS.sub(" ", str(description).lower()).strip()


def training_data(df: pd.DataFrame, tx_type: str = "expense") -> pd.DataFrame:
    """Rows of one type that already have a category: what the model learns from.

    Rows whose cleaned description is empty are dropped.
    Returns columns: text, category.
    """
    _check_type(tx_type)
    _check_columns(df, ["description", "type", "category"])

    rows = df[(df["type"] == tx_type) & _has_category(df["category"])]
    result = pd.DataFrame(
        {
            TEXT_COLUMN: rows["description"].map(normalise_description),
            LABEL_COLUMN: rows["category"].astype(str).str.strip(),
        }
    )
    return result[result[TEXT_COLUMN] != ""].reset_index(drop=True)


def uncategorised_rows(df: pd.DataFrame, tx_type: str = "expense") -> pd.DataFrame:
    """Rows of one type that have no category yet: what the model may label.

    Keeps the id so a prediction can be written back to the right row.
    Rows whose cleaned description is empty are dropped (nothing to predict from).
    Returns columns: id, text.
    """
    _check_type(tx_type)
    _check_columns(df, ["id", "description", "type", "category"])

    rows = df[(df["type"] == tx_type) & ~_has_category(df["category"])]
    result = pd.DataFrame(
        {
            "id": rows["id"],
            TEXT_COLUMN: rows["description"].map(normalise_description),
        }
    )
    return result[result[TEXT_COLUMN] != ""].reset_index(drop=True)