"""Tests for the evaluation report helpers."""

import numpy as np
import pandas as pd
import pytest

from spendiq.ml.evaluation_report import (
    SPLIT_MERCHANTS,
    SPLIT_RANDOM,
    SPLIT_TEXTS,
    group_values,
    merchant_overview,
    threshold_table,
)


def _data():
    return pd.DataFrame(
        {
            "text": ["upi swiggy", "swiggy order", "pos dominos", "pos dominos", "upi uber"],
            "category": ["Food & Dining"] * 4 + ["Transport"],
        }
    )


def test_overview_counts_rows_texts_and_merchants():
    overview = merchant_overview(_data()).set_index("category")
    food = overview.loc["Food & Dining"]
    assert food["rows"] == 4
    assert food["texts"] == 3
    assert food["merchants"] == 2
    assert overview.loc["Transport", "merchants"] == 1


def test_overview_lists_sorted_merchant_keys():
    overview = merchant_overview(_data()).set_index("category")
    assert overview.loc["Food & Dining", "merchant_keys"] == "dominos, swiggy"
    assert overview.loc["Transport", "merchant_keys"] == "uber"


def test_overview_of_empty_data_has_columns_and_no_rows():
    empty = pd.DataFrame(columns=["text", "category"])
    overview = merchant_overview(empty)
    assert overview.empty
    assert list(overview.columns) == [
        "category", "rows", "texts", "merchants", "merchant_keys"
    ]


def test_overview_missing_columns_raises():
    with pytest.raises(ValueError, match="Missing required columns"):
        merchant_overview(pd.DataFrame({"text": ["a"]}))


def test_random_rows_make_every_row_its_own_group():
    groups = group_values(SPLIT_RANDOM, _data())
    assert len(set(groups)) == 5


def test_held_out_texts_use_the_text_as_group():
    groups = group_values(SPLIT_TEXTS, _data())
    assert list(groups) == list(_data()["text"])


def test_held_out_merchants_use_merchant_keys():
    groups = group_values(SPLIT_MERCHANTS, _data())
    assert list(groups) == ["swiggy", "swiggy", "dominos", "dominos", "uber"]


def test_unknown_split_raises():
    with pytest.raises(ValueError, match="Unknown split"):
        group_values("nope", _data())


def test_threshold_table_counts_and_accuracy():
    table = threshold_table(
        confidence=[0.9, 0.6, 0.4, 0.2],
        predicted=["a", "a", "b", "b"],
        actual=["a", "b", "b", "a"],
        thresholds=(0.5, 0.7),
    )
    first, second = table.iloc[0], table.iloc[1]
    assert (first["labelled"], first["total"]) == (2, 4)
    assert first["labelled_share"] == pytest.approx(0.5)
    assert first["accuracy_on_labelled"] == pytest.approx(0.5)
    assert second["labelled"] == 1
    assert second["accuracy_on_labelled"] == pytest.approx(1.0)


def test_threshold_table_with_nothing_labelled_has_no_accuracy():
    table = threshold_table([0.1, 0.2], ["a", "b"], ["a", "b"], thresholds=(0.5,))
    assert table.loc[0, "labelled"] == 0
    assert pd.isna(table.loc[0, "accuracy_on_labelled"])


def test_threshold_table_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        threshold_table([0.9], ["a", "b"], ["a"])


def test_threshold_table_invalid_threshold_raises():
    with pytest.raises(ValueError, match="between 0 and 1"):
        threshold_table([0.9], ["a"], ["a"], thresholds=(1.5,))


def test_threshold_table_with_no_predictions():
    table = threshold_table(np.array([]), [], [], thresholds=(0.5,))
    assert table.loc[0, "total"] == 0
    assert table.loc[0, "labelled"] == 0
    assert pd.isna(table.loc[0, "labelled_share"])