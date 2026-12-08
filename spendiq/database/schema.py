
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


def create_tables(conn):
    """Create all tables and indexes. Safe to call many times."""
    conn.execute(CREATE_TRANSACTIONS_TABLE)
    conn.execute(CREATE_DATE_INDEX)
    conn.commit()