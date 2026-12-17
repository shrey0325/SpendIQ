"""CLI: list unusually large expenses using IQR and z-score.

Run from project root:
    python -m scripts.detect_unusual_spending
    python -m scripts.detect_unusual_spending --method iqr --top 10

The database is only read. Nothing is written.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from spendiq.analytics.anomalies import (
    DEFAULT_MIN_GROUP_SIZE,
    METHOD_IQR,
    METHOD_ZSCORE,
    flag_unusual_expenses,
)
from spendiq.analytics.anomaly_report import flagged_rows, method_comparison
from spendiq.config import DB_PATH
from spendiq.database.connection import connection_scope
from spendiq.database.repository import get_all_transactions

METHOD_CHOICES = {"iqr": METHOD_IQR, "zscore": METHOD_ZSCORE}


def load_transactions(db_path):
    """Read all transactions (read-only). Never creates a database."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")
    with connection_scope(db_path) as conn:
        return get_all_transactions(conn)


def print_comparison(transactions, min_group_size):
    table = method_comparison(transactions, min_group_size)
    print(f"Per category (categories with fewer than {min_group_size} expenses are not checked)")
    if table.empty:
        print("No expenses found.")
    else:
        print(table.to_string(index=False))
    print()


def print_flagged(transactions, method, min_group_size, top):
    result = flag_unusual_expenses(
        transactions, method=method, min_group_size=min_group_size
    )
    total = int(result["is_unusual"].sum()) if not result.empty else 0
    print(f"=== {method}: {total} unusual expenses (showing up to {top}) ===")
    flagged = flagged_rows(result, top)
    if flagged.empty:
        print("None flagged.")
    else:
        print(flagged.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description="List unusually large expenses.")
    parser.add_argument("--db", default=None, help="DB path (default: from config)")
    parser.add_argument(
        "--method",
        choices=["both", *METHOD_CHOICES],
        default="both",
        help="Detection method (default: both)",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=DEFAULT_MIN_GROUP_SIZE,
        help="Smallest category that is checked",
    )
    parser.add_argument("--top", type=int, default=20, help="Rows to show per method")
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else DB_PATH
    methods = (
        list(METHOD_CHOICES.values()) if args.method == "both" else [METHOD_CHOICES[args.method]]
    )

    try:
        transactions = load_transactions(db_path)
        print_comparison(transactions, args.min_group_size)
        for method in methods:
            print_flagged(transactions, method, args.min_group_size, args.top)
    except (FileNotFoundError, ValueError, sqlite3.Error, pd.errors.DatabaseError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())