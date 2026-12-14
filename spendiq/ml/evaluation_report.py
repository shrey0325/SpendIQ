"""Pure helpers that summarise categoriser evaluation results for printing."""

import numpy as np
import pandas as pd

from spendiq.ml.dataset import LABEL_COLUMN, TEXT_COLUMN
from spendiq.ml.evaluation import merchant_key

SPLIT_RANDOM = "random rows"
SPLIT_TEXTS = "held-out texts"
SPLIT_MERCHANTS = "held-out merchants"
SPLIT_NAMES = (SPLIT_RANDOM, SPLIT_TEXTS, SPLIT_MERCHANTS)

DEFAULT_THRESHOLDS = (0.3, 0.5, 0.7)
OVERVIEW_COLUMNS = ["category", "rows", "texts", "merchants", "merchant_keys"]
THRESHOLD_COLUMNS = [
    "threshold",
    "labelled",
    "total",
    "labelled_share",
    "accuracy_on_labelled",
]


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def merchant_overview(data: pd.DataFrame) -> pd.DataFrame:
    """One row per category: rows, distinct texts, distinct merchants, merchant list."""
    _check_columns(data, [TEXT_COLUMN, LABEL_COLUMN])
    frame = pd.DataFrame(
        {
            "category": data[LABEL_COLUMN],
            "text": data[TEXT_COLUMN],
            "merchant": data[TEXT_COLUMN].map(merchant_key),
        }
    )
    rows = []
    for category, group in frame.groupby("category", sort=True):
        merchants = sorted(group["merchant"].unique())
        rows.append(
            {
                "category": category,
                "rows": len(group),
                "texts": group["text"].nunique(),
                "merchants": len(merchants),
                "merchant_keys": ", ".join(merchants),
            }
        )
    return pd.DataFrame(rows, columns=OVERVIEW_COLUMNS)


def group_values(split_name: str, data: pd.DataFrame) -> np.ndarray:
    """Group value per row for a named split (see evaluation.split_by_group)."""
    _check_columns(data, [TEXT_COLUMN])
    if split_name == SPLIT_RANDOM:
        return np.arange(len(data))  # every row is its own group
    if split_name == SPLIT_TEXTS:
        return data[TEXT_COLUMN].to_numpy()
    if split_name == SPLIT_MERCHANTS:
        return data[TEXT_COLUMN].map(merchant_key).to_numpy()
    raise ValueError(f"Unknown split {split_name!r}; use one of {SPLIT_NAMES}")


def threshold_table(confidence, predicted, actual, thresholds=DEFAULT_THRESHOLDS):
    """For each threshold: how many predictions are kept, and how often they are right.

    A prediction is kept ("labelled") when confidence >= threshold.
    accuracy_on_labelled is None when nothing is labelled.
    """
    confidence = np.asarray(confidence, dtype=float)
    predicted = np.asarray(predicted, dtype=object)
    actual = np.asarray(actual, dtype=object)
    if not len(confidence) == len(predicted) == len(actual):
        raise ValueError("confidence, predicted and actual must have the same length")

    total = len(confidence)
    rows = []
    for threshold in thresholds:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0 <= threshold <= 1
        ):
            raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
        kept = confidence >= threshold
        labelled = int(kept.sum())
        accuracy = (
            float((predicted[kept] == actual[kept]).mean()) if labelled else None
        )
        rows.append(
            {
                "threshold": threshold,
                "labelled": labelled,
                "total": total,
                "labelled_share": labelled / total if total else None,
                "accuracy_on_labelled": accuracy,
            }
        )
    return pd.DataFrame(rows, columns=THRESHOLD_COLUMNS)