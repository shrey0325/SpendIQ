"""Load a transactions CSV into the SQLite database."""
from spendiq.data.validation import read_csv_file, validate_transactions_df
from spendiq.database.repository import add_new_transactions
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

def import_transactions_file(source, db_path=None):
    """Validate a CSV (path or file-like object) and insert only new rows.

    Returns (inserted, skipped). Raises FileNotFoundError for a missing path,
    CSVValidationError if the file is invalid (nothing is inserted).
    """
    if isinstance(source, (str, Path)) and not Path(source).is_file():
        raise FileNotFoundError(f"CSV not found: {source}")

    clean = validate_transactions_df(read_csv_file(source))
    with connection_scope(db_path) as conn:
        create_tables(conn)
        return add_new_transactions(conn, clean)