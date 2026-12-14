import pandas as pd
import pytest

from spendiq.ml.evaluation import merchant_key, split_by_group


def make_data():
    rows = (
        [("swiggy", "Food & Dining")] * 2
        + [("dominos", "Food & Dining")] * 2
        + [("zomato", "Food & Dining")] * 2
        + [("cafe", "Food & Dining")] * 2
        + [("uber", "Transport")] * 2
        + [("ola", "Transport")] * 2
        + [("house rent", "Rent")] * 3
    )
    return pd.DataFrame(rows, columns=["text", "category"])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("upi swiggy", "swiggy"),
        ("dominos order", "dominos"),
        ("pos reliance fresh", "reliance fresh"),
        ("delhi metro order", "delhi metro"),
        ("dmart", "dmart"),
        ("upi order", "upi order"),
    ],
)
def test_merchant_key_values(text, expected):
    assert merchant_key(text) == expected


@pytest.mark.parametrize("text", [None, float("nan")])
def test_merchant_key_missing(text):
    assert merchant_key(text) == ""


def test_split_covers_every_row_once():
    data = make_data()
    train, test = split_by_group(data, data["text"])
    assert len(train) + len(test) == len(data)


def test_split_keeps_each_group_on_one_side():
    data = make_data()
    train, test = split_by_group(data, data["text"])
    assert set(train["text"]) & set(test["text"]) == set()


def test_categories_with_two_or_more_groups_appear_on_both_sides():
    data = make_data()
    train, test = split_by_group(data, data["text"])
    for category in ("Food & Dining", "Transport"):
        assert category in set(train["category"])
        assert category in set(test["category"])


def test_single_group_category_stays_entirely_in_train():
    data = make_data()
    train, test = split_by_group(data, data["text"])
    assert "Rent" in set(train["category"])
    assert "Rent" not in set(test["category"])


def test_split_is_deterministic_for_a_seed():
    data = make_data()
    first_train, first_test = split_by_group(data, data["text"], seed=7)
    second_train, second_test = split_by_group(data, data["text"], seed=7)
    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_test, second_test)


def test_row_level_groups_split_rows_of_the_same_text():
    data = make_data()
    train, test = split_by_group(data, range(len(data)))
    assert "Rent" in set(train["category"])
    assert "Rent" in set(test["category"])
    assert len(train) + len(test) == len(data)


@pytest.mark.parametrize("bad_fraction", [0, 1, -0.1, 1.5, None])
def test_invalid_test_fraction_raises(bad_fraction):
    data = make_data()
    with pytest.raises(ValueError):
        split_by_group(data, data["text"], test_fraction=bad_fraction)


def test_groups_length_mismatch_raises():
    with pytest.raises(ValueError):
        split_by_group(make_data(), ["a", "b"])


def test_missing_columns_raises():
    with pytest.raises(ValueError):
        split_by_group(pd.DataFrame({"text": ["a"]}), ["a"])


def test_empty_data_returns_two_empty_frames():
    empty = pd.DataFrame({"text": [], "category": []})
    train, test = split_by_group(empty, [])
    assert train.empty and test.empty
    assert list(train.columns) == ["text", "category"]
    assert list(test.columns) == ["text", "category"]