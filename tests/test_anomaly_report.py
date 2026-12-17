"""Tests for the unusual-spending report helpers."""

import pandas as pd
import pytest

from spendiq.analytics.anomalies import flag_unusual_expenses
from spendiq.analytics.anomaly_report import (
    COMPARISON_COLUMNS,
    FLAGGED_COLUMNS,
    flagged_rows,
    method_comparison,
)

COLUMNS = ["id", "date", "description", "amount", "type", "category"]


def _tx(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def _group(category, amounts, start_id=1):
    return [
        (start_id + i, "2025-01-05", f"{category} {i}", float(amount), "expense", category)
        for i, amount in enumerate(amounts)
    ]


def test_comparison_shows_both_methods_per_category():
    df = _tx(_group("Groceries", [100] * 9 + [5000]) + _group("Rent", [12000] * 3, 101))

    table = method_comparison(df).set_index("group")

    assert list(method_comparison(df).columns) == COMPARISON_COLUMNS
    groceries = table.loc["Groceries"]
    assert (groceries["rows"], groceries["checked"]) == (10, True)
    assert (groceries["iqr_flagged"], groceries["zscore_flagged"]) == (1, 0)
    rent = table.loc["Rent"]
    assert (rent["rows"], rent["checked"]) == (3, False)
    assert (rent["iqr_flagged"], rent["zscore_flagged"]) == (0, 0)


def test_comparison_of_no_expenses_is_empty_with_columns():
    table = method_comparison(pd.DataFrame(columns=COLUMNS))

    assert table.empty
    assert list(table.columns) == COMPARISON_COLUMNS


def test_flagged_rows_are_sorted_and_limited():
    df = _tx(_group("Groceries", [100] * 18 + [5000, 9000]))
    result = flag_unusual_expenses(df)

    assert list(flagged_rows(result)["amount"]) == [9000.0, 5000.0]
    assert list(flagged_rows(result, top=1)["amount"]) == [9000.0]
    assert list(flagged_rows(result).columns) == FLAGGED_COLUMNS


def test_flagged_rows_when_nothing_is_flagged():
    result = flag_unusual_expenses(_tx(_group("Groceries", [100] * 8)))

    flagged = flagged_rows(result)

    assert flagged.empty
    assert list(flagged.columns) == FLAGGED_COLUMNS


@pytest.mark.parametrize("bad_top", [0, -1, True])
def test_flagged_rows_rejects_a_bad_top(bad_top):
    result = flag_unusual_expenses(_tx(_group("Groceries", [100] * 8)))

    with pytest.raises(ValueError, match="top must be"):
        flagged_rows(result, top=bad_top)