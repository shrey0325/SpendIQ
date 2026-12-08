"""Tests for the transaction repository."""

import pandas as pd
import pytest

from spendiq.database.connection import connection_scope
from spendiq.database.repository import (
    add_transaction,
    add_transactions_bulk,
    count_transactions,
    get_all_transactions,
    get_transactions_between,
)
from spendiq.database.schema import create_tables


@pytest.fixture
def conn_ctx(tmp_path):
    """Yield an open connection to a fresh temporary DB with tables created."""
    with connection_scope(tmp_path / "test.db") as conn:
        create_tables(conn)
        yield conn


def test_add_and_read_back(conn_ctx):
    new_id = add_transaction(
        conn_ctx, "2025-03-05", "  Swiggy order  ", 450.5, "expense", "Food & Dining"
    )
    df = get_all_transactions(conn_ctx)
    assert new_id == 1
    assert len(df) == 1
    assert df.loc[0, "description"] == "Swiggy order"  # trimmed
    assert df.loc[0, "amount"] == 450.5


def test_category_is_optional(conn_ctx):
    add_transaction(conn_ctx, "2025-03-05", "Unknown shop", 100, "expense")
    df = get_all_transactions(conn_ctx)
    assert pd.isna(df.loc[0, "category"])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(date="not-a-date", description="x", amount=10, tx_type="expense"),
        dict(date="2025-01-01", description="   ", amount=10, tx_type="expense"),
        dict(date="2025-01-01", description="x", amount=-10, tx_type="expense"),
        dict(date="2025-01-01", description="x", amount=0, tx_type="expense"),
        dict(date="2025-01-01", description="x", amount="abc", tx_type="expense"),
        dict(date="2025-01-01", description="x", amount=float("nan"), tx_type="expense"),
        dict(date="2025-01-01", description="x", amount=10, tx_type="gift"),
        dict(date="2025-01-01", description="x", amount=10, tx_type="expense",
             category="Salary"),  # income category on an expense
    ],
)
def test_invalid_transactions_raise_value_error(conn_ctx, kwargs):
    with pytest.raises(ValueError):
        add_transaction(conn_ctx, **kwargs)
    assert count_transactions(conn_ctx) == 0


def test_bulk_insert(conn_ctx):
    df = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-02"],
            "description": ["Salary", "Metro"],
            "amount": [65000.0, 40.0],
            "type": ["income", "expense"],
            "category": ["Salary", "Transport"],
        }
    )
    assert add_transactions_bulk(conn_ctx, df) == 2
    assert count_transactions(conn_ctx) == 2


def test_bulk_insert_is_all_or_nothing(conn_ctx):
    df = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-02"],
            "description": ["Good row", "Bad row"],
            "amount": [100.0, -1.0],
            "type": ["expense", "expense"],
        }
    )
    with pytest.raises(ValueError, match="Row 1"):
        add_transactions_bulk(conn_ctx, df)
    assert count_transactions(conn_ctx) == 0


def test_bulk_insert_missing_columns(conn_ctx):
    df = pd.DataFrame({"date": ["2025-01-01"], "amount": [10.0]})
    with pytest.raises(ValueError, match="Missing columns"):
        add_transactions_bulk(conn_ctx, df)


def test_get_transactions_between(conn_ctx):
    for d in ["2025-01-10", "2025-02-10", "2025-03-10"]:
        add_transaction(conn_ctx, d, "Item", 10, "expense")
    df = get_transactions_between(conn_ctx, "2025-02-01", "2025-02-28")
    assert list(df["date"]) == ["2025-02-10"]