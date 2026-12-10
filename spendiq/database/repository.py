"""Repository: all SQL for the transactions table lives here."""
import math

import pandas as pd
import pandas as pd

from spendiq.config import EXPENSE_CATEGORIES, INCOME_CATEGORIES, TRANSACTION_TYPES

_INSERT_SQL = (
    "INSERT INTO transactions (date, description, amount, type, category) "
    "VALUES (?, ?, ?, ?, ?)"
)


def _validate(date, description, amount, tx_type, category):
    """Raise ValueError if a transaction is invalid. Returns cleaned values."""
    try:
        date = pd.Timestamp(date).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        raise ValueError(f"Invalid date: {date!r}")

    description = str(description).strip()
    if not description:
        raise ValueError("Description cannot be empty")

    try:
        amount = float(amount)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid amount: {amount!r}")
    if not amount > 0:  # also catches NaN
        raise ValueError("Amount must be greater than 0")

    if tx_type not in TRANSACTION_TYPES:
        raise ValueError(f"Type must be one of {TRANSACTION_TYPES}, got {tx_type!r}")

    if category is not None:
        allowed = EXPENSE_CATEGORIES if tx_type == "expense" else INCOME_CATEGORIES
        if category not in allowed:
            raise ValueError(f"Invalid category {category!r} for type {tx_type!r}")

    return date, description, amount, tx_type, category


def add_transaction(conn, date, description, amount, tx_type, category=None):
    """Validate and insert one transaction. Returns the new row id."""
    values = _validate(date, description, amount, tx_type, category)
    cursor = conn.execute(_INSERT_SQL, values)
    return cursor.lastrowid


def _validate_rows(df):
    """Validate every row of a DataFrame. Returns a list of cleaned tuples."""
    required = {"date", "description", "amount", "type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    rows = []
    for i, row in enumerate(df.itertuples(index=False)):
        category = getattr(row, "category", None)
        if pd.isna(category):
            category = None
        try:
            rows.append(
                _validate(row.date, row.description, row.amount, row.type, category)
            )
        except ValueError as exc:
            raise ValueError(f"Row {i}: {exc}") from exc
    return rows


def add_transactions_bulk(conn, df):
    """Validate every row, then insert all (all-or-nothing). Returns rows inserted."""
    rows = _validate_rows(df)
    conn.executemany(_INSERT_SQL, rows)
    return len(rows)


def _dedupe_key(date, description, amount, tx_type):
    return (date, description, round(float(amount), 2), tx_type)


def get_existing_keys(conn):
    """Return the set of (date, description, amount, type) already stored."""
    cursor = conn.execute("SELECT date, description, amount, type FROM transactions")
    return {_dedupe_key(*row) for row in cursor}


def add_new_transactions(conn, df):
    """Insert only rows not already in the DB. Returns (inserted, skipped)."""
    rows = _validate_rows(df)
    existing = get_existing_keys(conn)
    new_rows = [r for r in rows if _dedupe_key(*r[:4]) not in existing]
    conn.executemany(_INSERT_SQL, new_rows)
    return len(new_rows), len(rows) - len(new_rows)


def get_all_transactions(conn):
    """Return all transactions as a DataFrame, oldest first."""
    return pd.read_sql_query(
        "SELECT id, date, description, amount, type, category "
        "FROM transactions ORDER BY date, id",
        conn,
    )


def get_transactions_between(conn, start_date, end_date):
    """Return transactions with start_date <= date <= end_date (YYYY-MM-DD)."""
    return pd.read_sql_query(
        "SELECT id, date, description, amount, type, category "
        "FROM transactions WHERE date BETWEEN ? AND ? ORDER BY date, id",
        conn,
        params=(start_date, end_date),
    )


def count_transactions(conn):
    """Return the total number of stored transactions."""
    return conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]


def _validate_budget(category, monthly_limit):
    """Raise ValueError if a budget is invalid. Returns cleaned values."""
    if category not in EXPENSE_CATEGORIES:
        raise ValueError(f"Budget category must be one of {EXPENSE_CATEGORIES}, got {category!r}")

    if isinstance(monthly_limit, bool):  # True would silently become 1.0
        raise ValueError(f"Invalid monthly limit: {monthly_limit!r}")
    try:
        monthly_limit = float(monthly_limit)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid monthly limit: {monthly_limit!r}")
    if not math.isfinite(monthly_limit) or monthly_limit <= 0:  # catches NaN and inf
        raise ValueError("Monthly limit must be a finite number greater than 0")

    return category, round(monthly_limit, 2)


def set_budget(conn, category, monthly_limit):
    """Create the budget for a category, or update it if it already exists (upsert)."""
    category, monthly_limit = _validate_budget(category, monthly_limit)
    conn.execute(
        "INSERT INTO budgets (category, monthly_limit) VALUES (?, ?) "
        "ON CONFLICT(category) DO UPDATE SET "
        "monthly_limit = excluded.monthly_limit, updated_at = CURRENT_TIMESTAMP",
        (category, monthly_limit),
    )


def get_budgets(conn):
    """Return all budgets as a DataFrame [category, monthly_limit], sorted by category."""
    return pd.read_sql_query(
        "SELECT category, monthly_limit FROM budgets ORDER BY category", conn
    )


def delete_budget(conn, category):
    """Delete a category's budget. Returns True if one was deleted, False if none existed."""
    cursor = conn.execute("DELETE FROM budgets WHERE category = ?", (category,))
    return cursor.rowcount > 0

def update_missing_categories(conn, assignments):
    """Fill in the category of expenses that have none. Returns rows updated.

    assignments is an iterable of (transaction_id, category) pairs. Only
    expense rows whose category is NULL or blank are changed, so an existing
    category is never overwritten. Every pair is validated first: one bad
    pair means nothing is updated.
    """
    cleaned = []
    for transaction_id, category in assignments:
        if isinstance(transaction_id, bool):
            raise ValueError(f"Invalid transaction id: {transaction_id!r}")
        try:
            row_id = int(transaction_id)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid transaction id: {transaction_id!r}") from None
        if row_id != transaction_id:
            raise ValueError(f"Invalid transaction id: {transaction_id!r}")
        if category not in EXPENSE_CATEGORIES:
            raise ValueError(f"Invalid expense category: {category!r}")
        cleaned.append((category, row_id))

    updated = 0
    for category, row_id in cleaned:
        cursor = conn.execute(
            "UPDATE transactions SET category = ? "
            "WHERE id = ? AND type = 'expense' "
            "AND (category IS NULL OR TRIM(category) = '')",
            (category, row_id),
        )
        updated += cursor.rowcount
    return updated
