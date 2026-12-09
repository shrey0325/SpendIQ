"""Tests for importing CSV files with duplicate detection."""

import pandas as pd
import pytest

from spendiq.data.synthetic import generate_transactions
from spendiq.data.validation import CSVValidationError
from spendiq.database.connection import connection_scope
from spendiq.database.loader import import_transactions_file
from spendiq.database.repository import count_transactions
from spendiq.database.schema import create_tables


def _count(db_path):
    with connection_scope(db_path) as conn:
        create_tables(conn)
        return count_transactions(conn)


def test_first_import_inserts_everything(tmp_path):
    df = generate_transactions(months=3)
    csv_path = tmp_path / "tx.csv"
    df.to_csv(csv_path, index=False)
    db_path = tmp_path / "test.db"

    assert import_transactions_file(csv_path, db_path) == (len(df), 0)
    assert _count(db_path) == len(df)


def test_reimport_skips_all_duplicates(tmp_path):
    df = generate_transactions(months=3)
    csv_path = tmp_path / "tx.csv"
    df.to_csv(csv_path, index=False)
    db_path = tmp_path / "test.db"

    import_transactions_file(csv_path, db_path)
    assert import_transactions_file(csv_path, db_path) == (0, len(df))
    assert _count(db_path) == len(df)


def test_partial_overlap_inserts_only_new_rows(tmp_path):
    df = generate_transactions(months=3)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")  # plain text dates
    db_path = tmp_path / "test.db"
    first = tmp_path / "first.csv"
    df.to_csv(first, index=False)
    import_transactions_file(first, db_path)

    extra = pd.DataFrame(
        {
            "date": ["2025-06-15"],
            "description": ["Extra purchase"],
            "amount": [123.45],
            "type": ["expense"],
            "category": ["Shopping"],
        }
    )
    second = tmp_path / "second.csv"
    pd.concat([df, extra], ignore_index=True).to_csv(second, index=False)

    assert import_transactions_file(second, db_path) == (1, len(df))


def test_identical_rows_inside_one_file_are_kept_on_first_import(tmp_path):
    row = {
        "date": "2025-01-05",
        "description": "Chai",
        "amount": 20.0,
        "type": "expense",
        "category": "Food & Dining",
    }
    csv_path = tmp_path / "tx.csv"
    pd.DataFrame([row, row]).to_csv(csv_path, index=False)

    assert import_transactions_file(csv_path, tmp_path / "test.db") == (2, 0)


def test_invalid_file_inserts_nothing_and_missing_file_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("date,description,amount,type\n2025-01-01,Tea,abc,expense\n")
    db_path = tmp_path / "test.db"

    with pytest.raises(CSVValidationError):
        import_transactions_file(bad, db_path)
    assert _count(db_path) == 0

    with pytest.raises(FileNotFoundError):
        import_transactions_file(tmp_path / "nope.csv", db_path)