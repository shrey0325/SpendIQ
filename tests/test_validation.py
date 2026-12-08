"""Tests for CSV validation."""

import pandas as pd
import pytest

from spendiq.config import TRANSACTION_COLUMNS
from spendiq.data.synthetic import generate_transactions, save_transactions
from spendiq.data.validation import (
    CSVValidationError,
    read_csv_file,
    validate_transactions_df,
)


def _df(**overrides):
    """One valid row (as raw text), with any column overridden."""
    base = {
        "date": ["2025-01-01"],
        "description": ["Swiggy"],
        "amount": ["450.5"],
        "type": ["expense"],
        "category": ["Food & Dining"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_valid_rows_pass():
    clean = validate_transactions_df(_df())
    assert list(clean.columns) == TRANSACTION_COLUMNS
    assert clean.loc[0, "amount"] == 450.5
    assert clean.loc[0, "date"] == "2025-01-01"


def test_normalises_headers_and_values():
    raw = pd.DataFrame(
        {
            " Date ": ["2025-02-03"],
            "DESCRIPTION": ["  Rent  "],
            "Amount": ["1,200.50"],
            "Type": ["EXPENSE"],
        }
    )  # no category column at all
    clean = validate_transactions_df(raw)
    assert clean.loc[0, "amount"] == 1200.5
    assert clean.loc[0, "type"] == "expense"
    assert clean.loc[0, "description"] == "Rent"
    assert pd.isna(clean.loc[0, "category"])


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"date": ["01/02/2025"]}, "invalid date"),
        ({"date": ["2025-13-45"]}, "invalid date"),
        ({"amount": ["abc"]}, "invalid amount"),
        ({"amount": ["-5"]}, "invalid amount"),
        ({"amount": ["0"]}, "invalid amount"),
        ({"amount": ["inf"]}, "invalid amount"),
        ({"type": ["gift"]}, "invalid type"),
        ({"description": ["   "]}, "empty description"),
        ({"category": ["Salary"]}, "invalid category"),
    ],
)
def test_invalid_values_rejected(overrides, expected):
    with pytest.raises(CSVValidationError, match=expected):
        validate_transactions_df(_df(**overrides))


def test_reports_all_problems_not_just_first():
    raw = pd.DataFrame(
        {
            "date": ["2025-01-01"] * 3,
            "description": ["a", "b", "c"],
            "amount": ["abc", "10", "-1"],
            "type": ["expense", "gift", "expense"],
            "category": ["Food & Dining"] * 3,
        }
    )
    with pytest.raises(CSVValidationError) as exc_info:
        validate_transactions_df(raw)
    assert len(exc_info.value.problems) == 3


def test_line_numbers_match_the_file():
    raw = pd.concat([_df(), _df(amount=["abc"])], ignore_index=True)
    with pytest.raises(CSVValidationError) as exc_info:
        validate_transactions_df(raw)
    assert "Line 3" in exc_info.value.problems[0]  # header=1, first row=2, bad row=3


def test_empty_dataframe_rejected():
    empty = pd.DataFrame(columns=["date", "description", "amount", "type"])
    with pytest.raises(CSVValidationError, match="no data rows"):
        validate_transactions_df(empty)


def test_missing_columns_rejected():
    with pytest.raises(CSVValidationError, match="Missing columns"):
        validate_transactions_df(pd.DataFrame({"date": ["2025-01-01"]}))


def test_read_csv_file_keeps_raw_text(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text('date,description,amount,type\n2025-01-01,Tea,"1,200",expense\n')
    df = read_csv_file(path)
    assert df.loc[0, "amount"] == "1,200"


def test_empty_file_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(CSVValidationError, match="empty"):
        read_csv_file(path)


def test_synthetic_csv_passes_validation(tmp_path):
    original = generate_transactions(months=3)
    path = tmp_path / "tx.csv"
    save_transactions(original, path)
    clean = validate_transactions_df(read_csv_file(path))
    assert len(clean) == len(original)
    assert clean["amount"].sum() == pytest.approx(original["amount"].sum())