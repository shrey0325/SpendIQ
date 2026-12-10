"""CLI: evaluate the expense categoriser on held-out data.

Run from project root:
    python -m scripts.evaluate_categoriser
    python -m scripts.evaluate_categoriser --split merchants --details

The database is only read. Nothing is saved.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from spendiq.config import DB_PATH
from spendiq.database.connection import connection_scope
from spendiq.database.repository import get_all_transactions
from spendiq.ml.categoriser import train_categoriser
from spendiq.ml.dataset import LABEL_COLUMN, TEXT_COLUMN, training_data
from spendiq.ml.evaluation import DEFAULT_SEED, split_by_group
from spendiq.ml.evaluation_report import (
    SPLIT_MERCHANTS,
    SPLIT_RANDOM,
    SPLIT_TEXTS,
    group_values,
    merchant_overview,
    threshold_table,
)

SPLIT_CHOICES = {
    "random": SPLIT_RANDOM,
    "texts": SPLIT_TEXTS,
    "merchants": SPLIT_MERCHANTS,
}


def load_expense_data(db_path):
    """Read categorised expenses from the DB (read-only)."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")
    with connection_scope(db_path) as conn:
        transactions = get_all_transactions(conn)
    data = training_data(transactions)
    if data.empty:
        raise ValueError("No categorised expenses to evaluate")
    return data


def print_overview(data):
    overview = merchant_overview(data)
    print("Rows, distinct texts and distinct merchant keys per category")
    print(overview.drop(columns="merchant_keys").to_string(index=False))
    print()
    print("Merchant keys per category (check that NOISE_TOKENS covers every prefix/suffix)")
    for row in overview.itertuples(index=False):
        print(f"- {row.category}: {row.merchant_keys}")
    print()


def print_details(actual, predicted, classes):
    print()
    print(classification_report(actual, predicted, labels=classes, zero_division=0))
    matrix = confusion_matrix(actual, predicted, labels=classes)
    print("Confusion matrix (rows = actual, columns = predicted)")
    for number, name in enumerate(classes):
        print(f"  {number} = {name}")
    print(pd.DataFrame(matrix).to_string())


def evaluate_one(data, split_name, balance, seed, details):
    mode = "balanced class weights" if balance else "default class weights"
    print(f"=== Split: {split_name} | {mode} ===")

    train, test = split_by_group(data, group_values(split_name, data), seed=seed)
    if test.empty:
        print("No category has two or more groups, so there is nothing to test.\n")
        return

    model = train_categoriser(
        train[TEXT_COLUMN], train[LABEL_COLUMN], balance_classes=balance
    )
    probabilities = model.predict_proba(test[TEXT_COLUMN])
    classes = np.asarray(model.classes_)
    predicted = classes[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    actual = test[LABEL_COLUMN].to_numpy()

    print(
        f"Train rows: {len(train)} | test rows: {len(test)} | "
        f"categories in test: {test[LABEL_COLUMN].nunique()} of {data[LABEL_COLUMN].nunique()}"
    )
    print(f"Accuracy (all test rows): {accuracy_score(actual, predicted):.3f}")
    table = threshold_table(confidence, predicted, actual)
    print(table.to_string(index=False, na_rep="n/a", float_format=lambda v: f"{v:.3f}"))
    if details:
        print_details(actual, predicted, classes)
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the expense categoriser.")
    parser.add_argument("--db", default=None, help="DB path (default: from config)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Split seed")
    parser.add_argument(
        "--split",
        choices=["all", *SPLIT_CHOICES],
        default="all",
        help="Which split to run (default: all three)",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="Also print per-class report and confusion matrix",
    )
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else DB_PATH
    names = (
        list(SPLIT_CHOICES.values()) if args.split == "all" else [SPLIT_CHOICES[args.split]]
    )

    try:
        data = load_expense_data(db_path)
        print_overview(data)
        for name in names:
            for balance in (False, True):
                evaluate_one(data, name, balance, args.seed, args.details)
    except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())