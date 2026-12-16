"""Tests for the injected-anomaly evaluation helpers."""

import pandas as pd
import pytest

from spendiq.analytics.anomaly_evaluation import (
    EVALUATION_COLUMNS,
    evaluate_detectors,
    inject_expenses,
)

COLUMNS = ["id", "date", "description", "amount", "type", "category"]


def _base():
    rows = []
    for i in range(12):
        rows.append((1 + i, "2025-01-05", f"Food {i}", 100.0 + i, "expense", "Food & Dining"))
    for i in range(12):
        rows.append((101 + i, "2025-01-05", f"Grocery {i}", 200.0 + i, "expense", "Groceries"))
    for i in range(8):
        rows.append((201 + i, "2025-01-01", "House rent", 12000.0, "expense", "Rent"))
    rows.append((301, "2025-01-01", "Salary", 65000.0, "income", "Salary"))
    for i in range(3):
        rows.append((401 + i, "2025-01-05", f"Health {i}", 500.0 + i, "expense", "Health"))
    return pd.DataFrame(rows, columns=COLUMNS)


def test_injects_one_expense_per_eligible_category():
    base = _base()

    combined, ids = inject_expenses(base, 10)

    assert ids == [404, 405]
    assert len(combined) == len(base) + 2
    injected = combined[combined["id"].isin(ids)].set_index("category")
    assert set(injected.index) == {"Food & Dining", "Groceries"}
    assert (injected["type"] == "expense").all()


def test_injected_amount_is_multiplier_times_category_median():
    combined, ids = inject_expenses(_base(), 10)

    injected = combined[combined["id"].isin(ids)].set_index("category")
    assert injected.loc["Food & Dining", "amount"] == 1055.0
    assert injected.loc["Groceries", "amount"] == 2055.0


def test_input_and_original_rows_are_not_changed():
    base = _base()
    before = base.copy()

    combined, _ = inject_expenses(base, 5)

    pd.testing.assert_frame_equal(base, before)
    assert combined.iloc[: len(base)]["id"].tolist() == base["id"].tolist()


def test_rent_is_skipped_by_default_and_skip_list_can_change():
    default, default_ids = inject_expenses(_base(), 5)
    only_food, food_ids = inject_expenses(
        _base(), 5, skip_categories=("Rent", "Groceries")
    )

    assert "Rent" not in set(default[default["id"].isin(default_ids)]["category"])
    assert set(only_food[only_food["id"].isin(food_ids)]["category"]) == {"Food & Dining"}


def test_small_categories_are_skipped_unless_min_group_size_is_lowered():
    _, default_ids = inject_expenses(_base(), 5)
    combined, lowered_ids = inject_expenses(_base(), 5, min_group_size=3)

    assert len(default_ids) == 2
    assert "Health" in set(combined[combined["id"].isin(lowered_ids)]["category"])


def test_no_eligible_category_raises():
    income_only = pd.DataFrame(
        [(1, "2025-01-01", "Salary", 65000.0, "income", "Salary")], columns=COLUMNS
    )

    with pytest.raises(ValueError, match="No category has enough"):
        inject_expenses(income_only, 5)


@pytest.mark.parametrize("bad", [0, -1, True, "x"])
def test_invalid_multiplier_raises(bad):
    with pytest.raises(ValueError, match="multiplier"):
        inject_expenses(_base(), bad)


def test_missing_columns_raises():
    with pytest.raises(ValueError, match="Missing required columns"):
        inject_expenses(pd.DataFrame({"amount": [1.0]}), 5)


def test_iqr_catches_large_injected_expenses_without_flagging_normal_ones():
    table = evaluate_detectors(
        _base(), multipliers=(10,), forest_contaminations=("auto",)
    )

    iqr = table[table["method"] == "iqr"].iloc[0]
    assert (iqr["injected_caught"], iqr["injected_total"]) == (2, 2)
    assert iqr["normal_flagged"] == 0


def test_table_shape_columns_and_normal_total():
    table = evaluate_detectors(_base(), multipliers=(5, 10))

    assert list(table.columns) == EVALUATION_COLUMNS
    assert len(table) == 8
    assert list(table["method"].iloc[:4]) == [
        "iqr",
        "zscore",
        "forest auto",
        "forest 0.05",
    ]
    assert (table["normal_total"] == 35).all()
    assert (table["injected_total"] == 2).all()


def test_same_random_state_gives_the_same_table():
    first = evaluate_detectors(_base(), multipliers=(5,), random_state=3)
    second = evaluate_detectors(_base(), multipliers=(5,), random_state=3)

    pd.testing.assert_frame_equal(first, second)


def test_empty_multipliers_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_detectors(_base(), multipliers=())