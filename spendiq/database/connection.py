"""SQLite connection helpers for SpendIQ."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from spendiq.config import DB_PATH


def get_connection(db_path=None):
    """Open a SQLite connection. Uses DB_PATH from config if db_path is None."""
    path = Path(db_path) if db_path is not None else DB_PATH
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["amount"]
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def connection_scope(db_path=None):
    """Open a connection, commit on success, rollback on error, always close."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()