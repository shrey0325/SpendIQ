"""Tests for Isolation Forest unusual-spending detection."""

import numpy as np
import pandas as pd
import pytest

from spendiq.analytics.anomalies import UNCATEGORISED
from spendiq.analytics.isolation import (
    RESULT_COLUMNS,
    flag_with_isolation_forest,
    only_flagged,
)

COLUMNS = ["id", "date", "description", "amount", "type", "category"]


def _tx(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def _group(category, amounts, start_id=1, tx_type="expense"):
    return [
        (start_id + i, "2025-01-05", f"{category} {i}", float(amount), tx_type, category)
        for i, amount in enumerate(amounts)
    ]


def _normal(count=30):
    return [100 + (i % 5) for i in range(count)]


def test_result_has_the_documented_columns_and_values():
    df = _tx(_group("Groceries", _normal()))

    result = flag_with_isolation_forest(df)

    assert list(result.columns) == RESULT_COLUMNS
    assert result["checked"].all()
    assert (result["group_size"] == 30).all()
    expected = result["amount"] / result["amount"].median()
    assert np.allclose(result["ratio_to_median"], expected)


def test_a_large_outlier_gets_the_highest_score_and_is_flagged():
    df = _tx(_group("Groceries", _normal() + [5000]))

    result = flag_with_isolation_forest(df, contamination=0.05)

    outlier = result[result["amount"] == 5000.0].iloc[0]
    assert outlier["is_unusual"]
    assert outlier["anomaly_score"] == result["anomaly_score"].max()


def test_unusually_small_amounts_are_never_flagged():
    df = _tx(_group("Groceries", _normal() + [1]))

    result = flag_with_isolation_forest(df, contamination=0.05)

    tiny = result[result["amount"] == 1.0].iloc[0]
    assert not tiny["is_unusual"]
    assert tiny["anomaly_score"] == result["anomaly_score"].max()


def test_a_constant_category_is_not_judged_against_other_categories():
    rows = _group("Rent", [12000] * 8) + _group("Groceries", _normal(), start_id=101)

    result = flag_with_isolation_forest(_tx(rows), contamination=0.05)

    rent = result[result["group"] == "Rent"]
    assert rent["checked"].all()
    assert (rent["ratio_to_median"] == 1.0).all()
    assert not rent["is_unusual"].any()


def test_small_groups_are_not_checked():
    df = _tx(_group("Health", [100, 100, 100, 100, 9000]))

    result = flag_with_isolation_forest(df)

    assert not result["checked"].any()
    assert not result["is_unusual"].any()
    assert result["anomaly_score"].isna().all()
    assert (result["group_size"] == 5).all()


def test_income_rows_are_ignored():
    rows = _group("Groceries", _normal(10)) + _group(
        "Salary", [65000] * 3, start_id=101, tx_type="income"
    )

    result = flag_with_isolation_forest(_tx(rows))

    assert len(result) == 10
    assert set(result["group"]) == {"Groceries"}


def test_blank_and_missing_categories_form_one_group():
    rows = [
        (i + 1, "2025-01-05", f"item {i}", 100.0 + i, "expense", None if i < 5 else "")
        for i in range(10)
    ]

    result = flag_with_isolation_forest(_tx(rows))

    assert set(result["group"]) == {UNCATEGORISED}
    assert result["checked"].all()


def test_no_expenses_gives_empty_frame_with_columns():
    income_only = _tx(_group("Salary", [65000], tx_type="income"))

    result = flag_with_isolation_forest(income_only)

    assert result.empty
    assert list(result.columns) == RESULT_COLUMNS


def test_same_random_state_gives_the_same_result():
    df = _tx(_group("Groceries", _normal() + [5000]))

    first = flag_with_isolation_forest(df, contamination=0.05, random_state=7)
    second = flag_with_isolation_forest(df, contamination=0.05, random_state=7)

    pd.testing.assert_frame_equal(first, second)


def test_auto_contamination_runs_on_clean_data():
    df = _tx(_group("Groceries", _normal(40)))

    result = flag_with_isolation_forest(df)

    assert result["checked"].all()
    assert np.isfinite(result["anomaly_score"]).all()


def test_only_flagged_is_sorted_by_score():
    df = _tx(_group("Groceries", _normal() + [5000, 9000]))
    result = flag_with_isolation_forest(df, contamination=0.1)

    flagged = only_flagged(result)

    assert not flagged.empty
    scores = list(flagged["anomaly_score"])
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"contamination": 0},
        {"contamination": 0.6},
        {"contamination": "bad"},
        {"contamination": True},
        {"n_estimators": 0},
        {"n_estimators": True},
        {"min_group_size": 1},
    ],
)
def test_invalid_parameters_raise(kwargs):
    df = _tx(_group("Groceries", _normal(10)))

    with pytest.raises(ValueError):
        flag_with_isolation_forest(df, **kwargs)


def test_missing_columns_raises():
    with pytest.raises(ValueError, match="Missing required columns"):
        flag_with_isolation_forest(pd.DataFrame({"amount": [1.0]}))