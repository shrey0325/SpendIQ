"""Validate and clean uploaded transaction CSVs."""

import numpy as np
import pandas as pd

from spendiq.config import (
    EXPENSE_CATEGORIES,
    INCOME_CATEGORIES,
    TRANSACTION_COLUMNS,
    TRANSACTION_TYPES,
)

REQUIRED_COLUMNS = ["date", "description", "amount", "type"]
MAX_ROWS = 50_000
MAX_REPORTED_PER_CHECK = 5


class CSVValidationError(ValueError):
    """Raised when a CSV is invalid. `problems` lists every issue found."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def read_csv_file(source):
    """Read a CSV (path or file-like object) as raw text, without guessing types."""
    try:
        return pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise CSVValidationError(["File is empty"]) from None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise CSVValidationError([f"Could not read CSV: {exc}"]) from exc


def _flag(problems, mask, message):
    """Add one problem per flagged row (first few only, then a summary)."""
    bad = mask[mask].index
    for idx in bad[:MAX_REPORTED_PER_CHECK]:
        problems.append(f"Line {idx + 2}: {message}")  # +2: header is line 1
    extra = len(bad) - MAX_REPORTED_PER_CHECK
    if extra > 0:
        problems.append(f"... and {extra} more rows with: {message}")


def validate_transactions_df(df):
    """Validate and clean a raw transactions DataFrame.

    Returns a clean DataFrame with exactly TRANSACTION_COLUMNS.
    Raises CSVValidationError listing all problems if anything is invalid.
    """
    if df is None or len(df) == 0:
        raise CSVValidationError(["File has no data rows"])
    if len(df) > MAX_ROWS:
        raise CSVValidationError([f"Too many rows ({len(df)}); maximum is {MAX_ROWS}"])

    df = df.reset_index(drop=True)
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise CSVValidationError([f"Missing columns: {missing}"])

    problems = []

    date_text = df["date"].fillna("").astype(str).str.strip()
    dates = pd.to_datetime(date_text, format="%Y-%m-%d", errors="coerce")
    _flag(problems, dates.isna(), "invalid date (use YYYY-MM-DD)")

    amount_text = (
        df["amount"].fillna("").astype(str).str.replace(",", "", regex=False).str.strip()
    )
    amounts = pd.to_numeric(amount_text, errors="coerce")
    _flag(
        problems,
        ~np.isfinite(amounts) | (amounts <= 0),
        "invalid amount (must be a number greater than 0)",
    )

    tx_type = df["type"].fillna("").astype(str).str.strip().str.lower()
    _flag(
        problems,
        ~tx_type.isin(TRANSACTION_TYPES),
        f"invalid type (use one of {TRANSACTION_TYPES})",
    )

    description = df["description"].fillna("").astype(str).str.strip()
    _flag(problems, description == "", "empty description")

    if "category" in df.columns:
        category = df["category"].fillna("").astype(str).str.strip()
    else:
        category = pd.Series([""] * len(df))
    bad_expense = (
        (tx_type == "expense") & (category != "") & ~category.isin(EXPENSE_CATEGORIES)
    )
    bad_income = (
        (tx_type == "income") & (category != "") & ~category.isin(INCOME_CATEGORIES)
    )
    _flag(problems, bad_expense | bad_income, "invalid category for this type")

    if problems:
        raise CSVValidationError(problems)

    clean = pd.DataFrame(
        {
            "date": dates.dt.strftime("%Y-%m-%d"),
            "description": description,
            "amount": amounts.astype(float),
            "type": tx_type,
            "category": category.where(category != ""),  # blank -> missing
        }
    )
    return clean[TRANSACTION_COLUMNS]