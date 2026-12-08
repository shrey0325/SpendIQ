"""Tests for the database connection and schema."""

import sqlite3

import pytest

from spendiq.database.connection import connection_scope, get_connection
from spendiq.database.schema import create_tables


@pytest.fixture
def db_path(tmp_path):
    """A temporary DB file, deleted automatically after the test."""
    return tmp_path / "test.db"


def _insert(conn, amount=100.0, tx_type="expense"):
    conn.execute(
        "INSERT INTO transactions (date, description, amount, type, category) "
        "VALUES (?, ?, ?, ?, ?)",
        ("2025-01-01", "Test", amount, tx_type, "Food & Dining"),
    )


def test_create_tables_makes_transactions_table(db_path):
    with connection_scope(db_path) as conn:
        create_tables(conn)
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='transactions'"
        ).fetchone()
    assert row is not None


def test_create_tables_is_idempotent(db_path):
    with connection_scope(db_path) as conn:
        create_tables(conn)
        create_tables(conn)  # must not raise


def test_rejects_non_positive_amount(db_path):
    with connection_scope(db_path) as conn:
        create_tables(conn)
        with pytest.raises(sqlite3.IntegrityError):
            _insert(conn, amount=-5.0)


def test_rejects_invalid_type(db_path):
    with connection_scope(db_path) as conn:
        create_tables(conn)
        with pytest.raises(sqlite3.IntegrityError):
            _insert(conn, tx_type="gift")


def test_rollback_on_error(db_path):
    with pytest.raises(RuntimeError):
        with connection_scope(db_path) as conn:
            create_tables(conn)
            _insert(conn)
            raise RuntimeError("boom")
    conn = get_connection(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    finally:
        conn.close()
    assert count == 0