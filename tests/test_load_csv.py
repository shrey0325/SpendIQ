"""Tests for loading a CSV into the database."""

import pytest

from spendiq.data.synthetic import generate_transactions, save_transactions
from spendiq.database.connection import connection_scope
from spendiq.database.loader import load_csv_to_db
from spendiq.database.repository import count_transactions


def test_load_synthetic_csv(tmp_path):
    csv_path = tmp_path / "tx.csv"
    df = generate_transactions(months=3)
    save_transactions(df, csv_path)

    db_path = tmp_path / "test.db"
    inserted = load_csv_to_db(csv_path, db_path)

    assert inserted == len(df)
    with connection_scope(db_path) as conn:
        assert count_transactions(conn) == len(df)


def test_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csv_to_db(tmp_path / "nope.csv", tmp_path / "test.db")