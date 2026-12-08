"""Load a transactions CSV into the SQLite database."""

from pathlib import Path

import pandas as pd

from spendiq.database.connection import connection_scope
from spendiq.database.repository import add_transactions_bulk
from spendiq.database.schema import create_tables


def load_csv_to_db(csv_path, db_path=None):
    """Read a CSV and insert all rows into the DB. Returns rows inserted.

    Raises FileNotFoundError if the CSV is missing, ValueError if any row
    is invalid (nothing is inserted in that case).
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    with connection_scope(db_path) as conn:
        create_tables(conn)
        return add_transactions_bulk(conn, df)