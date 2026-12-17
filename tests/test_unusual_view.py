"""Tests for the unusual-spending page helper."""

import pandas as pd
import pytest

from spendiq.analytics.unusual_view import (
    FOREST_TABLE_COLUMNS,
    IQR_TABLE_COLUMNS,
    METHOD_FOREST,
    METHOD_IQR,
    unusual_expense_view,
)

COLUMNS = ["id", "date", "description", "amount", "type", "category"]


def _group(category, amounts, start_id=1, tx_type="expense"):
    return [
        (start_id + i, "2025-01-05", f"{category} {i}", float(amount), tx_type, category)
        for i, amount in enumerate(amounts)
    ]


def _data():
    normal = [100 + (i % 5) for i in range(30)]
    rows = _group("Groceries", normal + [5000]) + _group("Health", [100, 100, 100], 101)
    return pd.DataFrame(rows, columns=COLUMNS)


def _income_only():
    return pd.DataFrame(_group("Salary", [65000], tx_type="income"), columns=COLUMNS)


def test_iqr_view_flags_the_outlier_and_summarises():
    table, summary = unusual_expense_view(_data(), METHOD_IQR)

    assert list(table["amount"]) == [5000.0]
    assert summary == {
        "expenses": 34,
        "checked": 31,
        "categories_not_checked": 1,
        "flagged": 1,
    }


def test_iqr_table_has_the_documented_columns():
    table, _ = unusual_expense_view(_data(), METHOD_IQR)

    assert list(table.columns) == IQR_TABLE_COLUMNS
    assert table.loc[0, "above_limit"] > 0


def test_forest_view_flags_a_large_outlier():
    table, summary = unusual_expense_view(_data(), METHOD_FOREST, contamination=0.05)

    assert 5000.0 in table["amount"].tolist()
    assert summary["flagged"] == len(table)
    assert summary["checked"] == 31


def test_forest_table_has_the_documented_columns():
    table, _ = unusual_expense_view(_data(), METHOD_FOREST, contamination=0.05)

    assert list(table.columns) == FOREST_TABLE_COLUMNS


@pytest.mark.parametrize("method", [METHOD_IQR, METHOD_FOREST])
def test_no_expenses_gives_empty_table_and_zero_summary(method):
    table, summary = unusual_expense_view(_income_only(), method)

    assert table.empty
    assert summary == {
        "expenses": 0,
        "checked": 0,
        "categories_not_checked": 0,
        "flagged": 0,
    }


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="method must be one of"):
        unusual_expense_view(_data(), "zscore")


def test_forest_invalid_contamination_raises():
    with pytest.raises(ValueError, match="contamination"):
        unusual_expense_view(_data(), METHOD_FOREST, contamination="bad")


def test_forest_same_random_state_gives_the_same_table():
    first, _ = unusual_expense_view(_data(), METHOD_FOREST, 0.05, random_state=3)
    second, _ = unusual_expense_view(_data(), METHOD_FOREST, 0.05, random_state=3)

    pd.testing.assert_frame_equal(first, second)