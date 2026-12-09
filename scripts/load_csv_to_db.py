"""CLI: load a transactions CSV into the SpendIQ database.

Run from project root:
    python -m scripts.load_csv_to_db --csv data/sample/<file>.csv
"""

import argparse
import sys

from spendiq.database.loader import import_transactions_file


def main(argv=None):
    parser = argparse.ArgumentParser(description="Load a CSV into the SpendIQ DB.")
    parser.add_argument("--csv", required=True, help="Path to the transactions CSV")
    parser.add_argument("--db", default=None, help="DB path (default: from config)")
    args = parser.parse_args(argv)

    try:
        inserted, skipped = import_transactions_file(args.csv, args.db)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    print(f"Inserted {inserted} new transactions, skipped {skipped} duplicates.")
    return 0


if __name__ == "__main__":
    sys.exit(main())