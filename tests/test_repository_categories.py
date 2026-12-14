"""Tests for update_missing_categories."""

import numpy as np
import pytest

from spendiq.database.connection import connection_scope
from spendiq.database.repository import update_missing_categories
from spendiq.database.schema import create_tables


@pytest.fixture
def conn_ctx(tmp_path):
    """An open connection to a fresh temporary DB with tables created."""
    with connection_scope(tmp_path / "test.db") as conn:
        create_tables(conn)
        yield conn


def _insert(conn, description, tx_type="expense", category=None):
    cursor = conn.execute(
        "INSERT INTO transactions (date, description, amount, type, category) "
        "VALUES (?, ?, ?, ?, ?)",
        ("2025-01-05", description, 100.0, tx_type, category),
    )
    return cursor.lastrowid


def _category(conn, row_id):
    return conn.execute(
        "SELECT category FROM transactions WHERE id = ?", (row_id,)
    ).fetchone()[0]


def test_fills_null_and_blank_categories(conn_ctx):
    null_id = _insert(conn_ctx, "a", category=None)
    empty_id = _insert(conn_ctx, "b", category="")
    spaces_id = _insert(conn_ctx, "c", category="   ")

    updated = update_missing_categories(
        conn_ctx,
        [(null_id, "Transport"), (empty_id, "Groceries"), (spaces_id, "Health")],
    )

    assert updated == 3
    assert _category(conn_ctx, null_id) == "Transport"
    assert _category(conn_ctx, empty_id) == "Groceries"
    assert _category(conn_ctx, spaces_id) == "Health"


def test_existing_category_is_never_overwritten(conn_ctx):
    row_id = _insert(conn_ctx, "rent", category="Rent")

    assert update_missing_categories(conn_ctx, [(row_id, "Transport")]) == 0
    assert _category(conn_ctx, row_id) == "Rent"


def test_income_rows_are_not_touched(conn_ctx):
    row_id = _insert(conn_ctx, "salary", tx_type="income", category=None)

    assert update_missing_categories(conn_ctx, [(row_id, "Transport")]) == 0
    assert _category(conn_ctx, row_id) is None


def test_unknown_id_updates_nothing(conn_ctx):
    assert update_missing_categories(conn_ctx, [(9999, "Transport")]) == 0


def test_numpy_integer_ids_are_accepted(conn_ctx):
    row_id = _insert(conn_ctx, "metro")

    assert update_missing_categories(conn_ctx, [(np.int64(row_id), "Transport")]) == 1


def test_invalid_category_raises_and_changes_nothing(conn_ctx):
    first = _insert(conn_ctx, "a")
    second = _insert(conn_ctx, "b")

    with pytest.raises(ValueError, match="Invalid expense category"):
        update_missing_categories(
            conn_ctx, [(first, "Transport"), (second, "Not a category")]
        )
    assert _category(conn_ctx, first) is None


def test_none_category_raises(conn_ctx):
    row_id = _insert(conn_ctx, "a")

    with pytest.raises(ValueError, match="Invalid expense category"):
        update_missing_categories(conn_ctx, [(row_id, None)])


@pytest.mark.parametrize("bad_id", ["x", True])
def test_invalid_id_raises(conn_ctx, bad_id):
    with pytest.raises(ValueError, match="Invalid transaction id"):
        update_missing_categories(conn_ctx, [(bad_id, "Transport")])


def test_empty_assignments_return_zero(conn_ctx):
    assert update_missing_categories(conn_ctx, []) == 0