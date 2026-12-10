"""Suggest categories for uncategorised expenses (pure logic, no UI)."""

import pandas as pd

from spendiq.ml.categoriser import DEFAULT_CONFIDENCE_THRESHOLD, predict_with_confidence
from spendiq.ml.dataset import TEXT_COLUMN, uncategorised_rows

SUGGESTION_COLUMNS = ["id", TEXT_COLUMN, "category", "confidence"]


def suggest_categories(
    transactions: pd.DataFrame,
    model,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> pd.DataFrame:
    """One row per uncategorised expense: id, text, suggested category, confidence.

    category is None where the model is not confident enough (confidence is
    below the threshold). Nothing is written to the database.
    """
    rows = uncategorised_rows(transactions).reset_index(drop=True)
    if rows.empty:
        return pd.DataFrame(columns=SUGGESTION_COLUMNS)

    predictions = predict_with_confidence(model, rows[TEXT_COLUMN], threshold)
    result = rows[["id", TEXT_COLUMN]].copy()
    result["category"] = pd.Series(
        predictions["category"].to_numpy(), index=result.index, dtype=object
    )
    result["confidence"] = predictions["confidence"].to_numpy()
    return result[SUGGESTION_COLUMNS]


def assignments_from_suggestions(suggestions: pd.DataFrame) -> list:
    """(transaction_id, category) pairs for rows that have a suggested category."""
    pairs = []
    for row in suggestions.itertuples(index=False):
        if row.category is None or pd.isna(row.category):
            continue
        pairs.append((int(row.id), row.category))
    return pairs