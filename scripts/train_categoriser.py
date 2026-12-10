"""CLI: train the expense categoriser on categorised expenses in the database.

Run from project root:
    python -m scripts.train_categoriser
    python -m scripts.train_categoriser --db data/spendiq.db --balance

The database is only read. The trained model is saved to the models folder.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

from spendiq.config import CATEGORISER_MODEL_PATH, DB_PATH
from spendiq.database.connection import connection_scope
from spendiq.database.repository import get_all_transactions
from spendiq.ml.categoriser import save_model, train_categoriser
from spendiq.ml.dataset import LABEL_COLUMN, TEXT_COLUMN, training_data


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the expense categoriser.")
    parser.add_argument("--db", default=None, help="DB path (default: from config)")
    parser.add_argument("--model", default=None, help="Where to save the model")
    parser.add_argument(
        "--balance", action="store_true", help="Balance class weights"
    )
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else DB_PATH
    model_path = Path(args.model) if args.model else CATEGORISER_MODEL_PATH

    try:
        if not db_path.is_file():
            raise FileNotFoundError(f"Database not found: {db_path}")
        with connection_scope(db_path) as conn:
            transactions = get_all_transactions(conn)
        data = training_data(transactions)
        if data.empty:
            raise ValueError("No categorised expenses to train on")
        model = train_categoriser(
            data[TEXT_COLUMN], data[LABEL_COLUMN], balance_classes=args.balance
        )
        save_model(model, model_path)
    except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}")
        return 1

    print(
        f"Trained on {len(data)} expenses in "
        f"{data[LABEL_COLUMN].nunique()} categories."
    )
    print(f"Saved model to {model_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())