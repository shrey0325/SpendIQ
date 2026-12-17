"""Tests for unusual-spending detection."""

import pandas as pd
import pytest

from spendiq.analytics.anomalies import (
    METHOD_ZSCORE,
    RESULT_COLUMNS,
    UNCATEGORISED,
    flag_unusual_expenses,
    only_unusual,
)

COLUMNS = ["id", "date", "description", "amount", "type", "category"]


def _tx(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def _group(category, amounts, start_id=1, tx_type="expense"):
    return [
        (start_id + i, "2025-01-05", f"{category} {i}", float(amount), tx_type, category)
        for i, amount in enumerate(amounts)
    ]


def _flagged_ids(result):
    return result.loc[result["is_unusual"], "id"].tolist()


def test_iqr_flags_a_large_outlier():
    df = _tx(_group("Groceries", [100] * 9 + [5000]))

    result = flag_unusual_expenses(df)

    assert list(result.columns) == RESULT_COLUMNS
    assert _flagged_ids(result) == [10]
    assert result["checked"].all()
    assert (result["upper_limit"] == 100.0).all()


def test_zscore_cannot_flag_the_same_outlier_in_a_small_group():
    # With 10 rows one value can be at most (10 - 1) / sqrt(10) = 2.85
    # standard deviations above the mean, so a limit of 3 can never trigger.
    df = _tx(_group("Groceries", [100] * 9 + [5000]))

    result = flag_unusual_expenses(df, method=METHOD_ZSCORE)

    assert _flagged_ids(result) == []


def test_zscore_flags_the_outlier_in_a_larger_group():
    df = _tx(_group("Groceries", [100] * 29 + [5000]))

    result = flag_unusual_expenses(df, method=METHOD_ZSCORE)

    assert _flagged_ids(result) == [30]


def test_small_groups_are_not_checked():
    df = _tx(_group("Health", [100, 100, 100, 100, 9000]))

    result = flag_unusual_expenses(df)

    assert not result["checked"].any()
    assert _flagged_ids(result) == []
    assert (result["group_size"] == 5).all()
    assert result["upper_limit"].isna().all()


def test_min_group_size_can_be_lowered():
    df = _tx(_group("Health", [100, 100, 100, 100, 9000]))

    result = flag_unusual_expenses(df, min_group_size=5)

    assert _flagged_ids(result) == [5]


def test_categories_are_judged_separately():
    df = _tx(
        _group("Rent", [12000] * 8) + _group("Groceries", [100] * 8, start_id=101)
    )

    result = flag_unusual_expenses(df)

    assert result["checked"].all()
    assert _flagged_ids(result) == []


def test_income_rows_are_ignored():
    rows = _group("Groceries", [100] * 8) + _group(
        "Salary", [65000] * 3, start_id=101, tx_type="income"
    )

    result = flag_unusual_expenses(_tx(rows))

    assert len(result) == 8
    assert set(result["group"]) == {"Groceries"}


def test_blank_and_missing_categories_form_one_group():
    rows = [
        (i + 1, "2025-01-05", f"item {i}", 100.0, "expense", None if i < 5 else "")
        for i in range(9)
    ]
    rows.append((10, "2025-01-06", "big item", 5000.0, "expense", "  "))

    result = flag_unusual_expenses(_tx(rows))

    assert set(result["group"]) == {UNCATEGORISED}
    assert _flagged_ids(result) == [10]


def test_a_changed_value_in_a_constant_group_is_flagged():
    df = _tx(_group("Rent", [12000] * 11 + [13000]))

    assert _flagged_ids(flag_unusual_expenses(df)) == [12]


def test_no_expenses_gives_empty_frame_with_columns():
    income_only = _tx(_group("Salary", [65000], tx_type="income"))

    result = flag_unusual_expenses(income_only)

    assert result.empty
    assert list(result.columns) == RESULT_COLUMNS
    assert only_unusual(result).empty


def test_only_unusual_sorts_by_distance_above_the_limit():
    df = _tx(_group("Groceries", [100] * 18 + [5000, 9000]))

    flagged = only_unusual(flag_unusual_expenses(df))

    assert list(flagged["id"]) == [20, 19]
    assert (flagged["above_limit"] > 0).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "nope"},
        {"min_group_size": 1},
        {"min_group_size": True},
        {"iqr_factor": 0},
        {"z_threshold": -1},
    ],
)
def test_invalid_parameters_raise(kwargs):
    df = _tx(_group("Groceries", [100] * 8))

    with pytest.raises(ValueError):
        flag_unusual_expenses(df, **kwargs)


def test_missing_columns_raises():
    with pytest.raises(ValueError, match="Missing required columns"):
        flag_unusual_expenses(pd.DataFrame({"amount": [1.0]}))