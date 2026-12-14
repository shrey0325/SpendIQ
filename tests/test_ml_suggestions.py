"""Tests for category suggestions."""

import numpy as np
import pandas as pd

from spendiq.database.connection import connection_scope
from spendiq.database.repository import (
    add_transaction,
    get_all_transactions,
    update_missing_categories,
)
from spendiq.database.schema import create_tables
from spendiq.ml.suggestions import (
    SUGGESTION_COLUMNS,
    assignments_from_suggestions,
    suggest_categories,
)


class FakeModel:
    """Deterministic stand-in for the trained pipeline (no scikit-learn needed)."""

    classes_ = np.array(["Groceries", "Health", "Transport"], dtype=object)

    def predict_proba(self, texts):
        rows = []
        for text in texts:
            if "metro" in text:
                rows.append([0.05, 0.05, 0.90])
            elif "pharmacy" in text:
                rows.append([0.10, 0.80, 0.10])
            else:
                rows.append([0.40, 0.35, 0.25])  # not sure about anything
        return np.array(rows)


def _transactions(rows):
    return pd.DataFrame(
        rows, columns=["id", "date", "description", "amount", "type", "category"]
    )


def _basic():
    return _transactions(
        [
            (1, "2025-01-05", "Delhi Metro", 40.0, "expense", None),
            (2, "2025-01-06", "Mystery shop", 90.0, "expense", None),
            (3, "2025-01-01", "House rent transfer", 12000.0, "expense", "Rent"),
            (4, "2025-01-01", "Salary", 65000.0, "income", None),
        ]
    )


def test_suggests_only_for_uncategorised_expenses():
    suggestions = suggest_categories(_basic(), FakeModel())

    assert list(suggestions.columns) == SUGGESTION_COLUMNS
    assert list(suggestions["id"]) == [1, 2]
    assert suggestions.loc[0, "category"] == "Transport"
    assert suggestions.loc[0, "confidence"] == 0.9


def test_low_confidence_gives_no_category():
    suggestions = suggest_categories(_basic(), FakeModel())

    assert suggestions.loc[1, "category"] is None
    assert suggestions.loc[1, "confidence"] == 0.4


def test_threshold_changes_what_is_labelled():
    suggestions = suggest_categories(_basic(), FakeModel(), threshold=0.95)

    assert suggestions["category"].isna().all()
    assert assignments_from_suggestions(suggestions) == []


def test_assignments_skip_unsure_rows_and_use_plain_ints():
    pairs = assignments_from_suggestions(suggest_categories(_basic(), FakeModel()))

    assert pairs == [(1, "Transport")]
    assert type(pairs[0][0]) is int


def test_nothing_to_suggest_returns_empty_frame_with_columns():
    done = _transactions(
        [(1, "2025-01-05", "Delhi Metro", 40.0, "expense", "Transport")]
    )

    suggestions = suggest_categories(done, FakeModel())

    assert suggestions.empty
    assert list(suggestions.columns) == SUGGESTION_COLUMNS
    assert assignments_from_suggestions(suggestions) == []


def test_blank_category_counts_as_uncategorised():
    blank = _transactions(
        [(1, "2025-01-05", "Apollo Pharmacy", 300.0, "expense", "")]
    )

    suggestions = suggest_categories(blank, FakeModel())

    assert list(suggestions["id"]) == [1]
    assert suggestions.loc[0, "category"] == "Health"


def test_full_flow_on_a_temporary_database(tmp_path):
    with connection_scope(tmp_path / "test.db") as conn:
        create_tables(conn)
        add_transaction(conn, "2025-01-05", "Delhi Metro", 40, "expense")
        add_transaction(conn, "2025-01-06", "Mystery shop", 90, "expense")
        add_transaction(conn, "2025-01-07", "Apollo Pharmacy", 300, "expense", "Health")

        suggestions = suggest_categories(get_all_transactions(conn), FakeModel())
        updated = update_missing_categories(
            conn, assignments_from_suggestions(suggestions)
        )
        after = get_all_transactions(conn)

    assert updated == 1
    categories = dict(zip(after["description"], after["category"]))
    assert categories["Delhi Metro"] == "Transport"
    assert pd.isna(categories["Mystery shop"])
    assert categories["Apollo Pharmacy"] == "Health"