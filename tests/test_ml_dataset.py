import pandas as pd
import pytest

from spendiq.config import TRANSACTION_COLUMNS
from spendiq.ml.dataset import normalise_description, training_data, uncategorised_rows


def make_df(rows):
    return pd.DataFrame(rows, columns=["id"] + TRANSACTION_COLUMNS)


@pytest.fixture
def sample_df():
    return make_df(
        [
            [1, "2025-01-01", "SALARY CREDIT ACME TECH", 65000.0, "income", "Salary"],
            [2, "2025-01-02", "UPI/OLA/90957", 441.74, "expense", "Transport"],
            [3, "2025-01-03", "DOMINOS ORDER 155135", 652.78, "expense", "Food & Dining"],
            [4, "2025-01-04", "DMART", 220.61, "expense", "Groceries"],
            [5, "2025-01-05", "SWIGGY 7788", 300.0, "expense", None],
            [6, "2025-01-06", "ZOMATO ORDER 12", 250.0, "expense", "  "],
            [7, "2025-01-07", "12345", 100.0, "expense", None],
            [8, "2025-01-08", "FREELANCE PAYMENT", 5000.0, "income", None],
        ]
    )


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("UPI/OLA/90957", "upi ola"),
        ("DOMINOS ORDER 155135", "dominos order"),
        ("DMART", "dmart"),
        ("  Swiggy   Order #44 ", "swiggy order"),
        ("HOUSE RENT TRANSFER", "house rent transfer"),
    ],
)
def test_normalise_description_values(raw, expected):
    assert normalise_description(raw) == expected


@pytest.mark.parametrize("raw", [None, float("nan"), "", "12345 / 678"])
def test_normalise_description_missing_or_no_letters(raw):
    assert normalise_description(raw) == ""


def test_training_data_only_categorised_expenses(sample_df):
    result = training_data(sample_df)
    assert list(result.columns) == ["text", "category"]
    assert list(result["text"]) == ["upi ola", "dominos order", "dmart"]
    assert list(result["category"]) == ["Transport", "Food & Dining", "Groceries"]


def test_training_data_income_type(sample_df):
    result = training_data(sample_df, "income")
    assert list(result["text"]) == ["salary credit acme tech"]
    assert list(result["category"]) == ["Salary"]


def test_training_data_empty_df():
    result = training_data(make_df([]))
    assert result.empty
    assert list(result.columns) == ["text", "category"]


@pytest.mark.parametrize("bad_type", ["transfer", None])
def test_training_data_invalid_type_raises(sample_df, bad_type):
    with pytest.raises(ValueError):
        training_data(sample_df, bad_type)


def test_training_data_missing_columns_raises():
    with pytest.raises(ValueError):
        training_data(pd.DataFrame({"description": ["x"]}))


def test_uncategorised_rows_expenses(sample_df):
    result = uncategorised_rows(sample_df)
    assert list(result.columns) == ["id", "text"]
    assert list(result["id"]) == [5, 6]
    assert list(result["text"]) == ["swiggy", "zomato order"]
    assert 7 not in list(result["id"])  # "12345" has no letters, nothing to predict from


def test_uncategorised_rows_income_type(sample_df):
    result = uncategorised_rows(sample_df, "income")
    assert list(result["id"]) == [8]
    assert list(result["text"]) == ["freelance payment"]


def test_uncategorised_rows_empty_df():
    result = uncategorised_rows(make_df([]))
    assert result.empty
    assert list(result.columns) == ["id", "text"]


@pytest.mark.parametrize("bad_type", ["transfer", None])
def test_uncategorised_rows_invalid_type_raises(sample_df, bad_type):
    with pytest.raises(ValueError):
        uncategorised_rows(sample_df, bad_type)


def test_uncategorised_rows_missing_id_column_raises(sample_df):
    with pytest.raises(ValueError):
        uncategorised_rows(sample_df.drop(columns=["id"]))