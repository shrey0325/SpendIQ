"""Tests for the budgets table and repository functions."""

import sqlite3

import pytest

from spendiq.database.connection import connection_scope
from spendiq.database.repository import delete_budget, get_budgets, set_budget
from spendiq.database.schema import create_tables


@pytest.fixture
def conn_ctx(tmp_path):
    """Yield an open connection to a fresh temporary DB with tables created."""
    with connection_scope(tmp_path / "test.db") as conn:
        create_tables(conn)
        yield conn


def test_set_and_get_budget(conn_ctx):
    set_budget(conn_ctx, "Food & Dining", 8000)
    df = get_budgets(conn_ctx)
    assert list(df.columns) == ["category", "monthly_limit"]
    assert list(df["category"]) == ["Food & Dining"]
    assert list(df["monthly_limit"]) == [8000.0]


def test_set_budget_twice_updates_instead_of_duplicating(conn_ctx):
    set_budget(conn_ctx, "Rent", 15000)
    set_budget(conn_ctx, "Rent", 18000)
    df = get_budgets(conn_ctx)
    assert len(df) == 1
    assert list(df["monthly_limit"]) == [18000.0]


def test_get_budgets_empty_keeps_columns(conn_ctx):
    df = get_budgets(conn_ctx)
    assert df.empty
    assert list(df.columns) == ["category", "monthly_limit"]


def test_get_budgets_sorted_by_category(conn_ctx):
    set_budget(conn_ctx, "Transport", 2000)
    set_budget(conn_ctx, "Groceries", 6000)
    assert list(get_budgets(conn_ctx)["category"]) == ["Groceries", "Transport"]


def test_delete_existing_budget(conn_ctx):
    set_budget(conn_ctx, "Health", 3000)
    assert delete_budget(conn_ctx, "Health") is True
    assert get_budgets(conn_ctx).empty


def test_delete_missing_budget_returns_false(conn_ctx):
    assert delete_budget(conn_ctx, "Health") is False


@pytest.mark.parametrize("bad_category", ["Salary", "Not a category", None])
def test_set_budget_invalid_category_raises(conn_ctx, bad_category):
    with pytest.raises(ValueError):
        set_budget(conn_ctx, bad_category, 1000)


@pytest.mark.parametrize(
    "bad_limit", [0, -5, "abc", None, float("nan"), float("inf"), True]
)
def test_set_budget_invalid_limit_raises(conn_ctx, bad_limit):
    with pytest.raises(ValueError):
        set_budget(conn_ctx, "Shopping", bad_limit)


def test_invalid_budget_writes_nothing(conn_ctx):
    with pytest.raises(ValueError):
        set_budget(conn_ctx, "Shopping", -1)
    assert get_budgets(conn_ctx).empty


def test_database_rejects_non_positive_limit_directly(conn_ctx):
    # Even if someone bypasses the Python validation, the CHECK constraint stops it.
    with pytest.raises(sqlite3.IntegrityError):
        conn_ctx.execute(
            "INSERT INTO budgets (category, monthly_limit) VALUES (?, ?)", ("Rent", 0)
        )


def test_create_tables_is_safe_to_call_again(conn_ctx):
    create_tables(conn_ctx)
    row = conn_ctx.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='budgets'"
    ).fetchone()
    assert row is not None