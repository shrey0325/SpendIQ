"""CLI: test the unusual-spending detectors with INJECTED anomalies.

Run from project root:
    python -m scripts.evaluate_unusual_detection
    python -m scripts.evaluate_unusual_detection --multipliers 2 3 5 --seed 7

The database is only read. Known large expenses are added to an in-memory
copy, so the results describe this synthetic test, not real-world accuracy.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from scripts.detect_unusual_spending import load_transactions
from spendiq.analytics.anomalies import DEFAULT_MIN_GROUP_SIZE
from spendiq.analytics.anomaly_evaluation import (
    DEFAULT_MULTIPLIERS,
    evaluate_detectors,
)
from spendiq.analytics.isolation import DEFAULT_SEED
from spendiq.config import DB_PATH


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate unusual-spending detectors with injected anomalies."
    )
    parser.add_argument("--db", default=None, help="DB path (default: from config)")
    parser.add_argument(
        "--multipliers",
        type=float,
        nargs="+",
        default=list(DEFAULT_MULTIPLIERS),
        help="Injected amount = multiplier x the category median",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Isolation Forest random_state"
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=DEFAULT_MIN_GROUP_SIZE,
        help="Smallest category that is checked",
    )
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else DB_PATH

    try:
        transactions = load_transactions(db_path)
        table = evaluate_detectors(
            transactions,
            multipliers=args.multipliers,
            min_group_size=args.min_group_size,
            random_state=args.seed,
        )
    except (FileNotFoundError, ValueError, sqlite3.Error, pd.errors.DatabaseError) as exc:
        print(f"Error: {exc}")
        return 1

    print("INJECTED-anomaly test (synthetic, NOT real-world accuracy)")
    print(
        "Each multiplier adds one expense per category (Rent skipped) at "
        "multiplier x that category's median, to an in-memory copy. Nothing is written."
    )
    print(
        "injected_caught = injected expenses a method flags; "
        "normal_flagged = original expenses it flags as well."
    )
    print()
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())