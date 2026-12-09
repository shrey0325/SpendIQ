"""Database schema (table definitions) for SpendIQ."""

CREATE_TRANSACTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS transactions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    date        TEXT    NOT NULL,
    description TEXT    NOT NULL,
    amount      REAL    NOT NULL CHECK (amount > 0),
    type        TEXT    NOT NULL CHECK (type IN ('income', 'expense')),
    category    TEXT,
    created_at  TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_DATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions (date);
"""

# One budget per category: the PRIMARY KEY makes duplicates impossible.
CREATE_BUDGETS_TABLE = """
CREATE TABLE IF NOT EXISTS budgets (
    category      TEXT PRIMARY KEY,
    monthly_limit REAL NOT NULL CHECK (monthly_limit > 0),
    updated_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def create_tables(conn):
    """Create all tables and indexes. Safe to call many times."""
    conn.execute(CREATE_TRANSACTIONS_TABLE)
    conn.execute(CREATE_DATE_INDEX)
    conn.execute(CREATE_BUDGETS_TABLE)
    conn.commit()