"""Find unusually large expenses. Pure functions: DataFrame in, DataFrame out.

Each expense is compared with the other expenses of its own category, so a
rent payment is never judged against grocery bills. Only unusually HIGH
amounts are flagged.
"""

import numpy as np
import pandas as pd

METHOD_IQR = "iqr"
METHOD_ZSCORE = "zscore"
METHODS = (METHOD_IQR, METHOD_ZSCORE)

UNCATEGORISED = "Uncategorised"
DEFAULT_MIN_GROUP_SIZE = 8
DEFAULT_IQR_FACTOR = 1.5
DEFAULT_Z_THRESHOLD = 3.0

REQUIRED_COLUMNS = ["id", "date", "description", "amount", "type", "category"]
RESULT_COLUMNS = [
    "id",
    "date",
    "description",
    "amount",
    "group",
    "group_size",
    "upper_limit",
    "checked",
    "is_unusual",
]


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _check_positive_number(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{name} must be a number greater than 0, got {value!r}")


def _check_parameters(method, min_group_size, iqr_factor, z_threshold) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if (
        isinstance(min_group_size, bool)
        or not isinstance(min_group_size, int)
        or min_group_size < 2
    ):
        raise ValueError(f"min_group_size must be an integer >= 2, got {min_group_size!r}")
    _check_positive_number(iqr_factor, "iqr_factor")
    _check_positive_number(z_threshold, "z_threshold")


def _group_labels(categories: pd.Series) -> np.ndarray:
    """Category per row; missing or blank categories become UNCATEGORISED."""
    text = categories.astype("string").str.strip()
    blank = (text.isna() | text.eq("").fillna(False)).to_numpy(dtype=bool)
    return np.where(blank, UNCATEGORISED, text.to_numpy(dtype=object))


def _upper_limit(amounts: pd.Series, method, iqr_factor, z_threshold) -> float:
    """Amounts above this value count as unusual for the group."""
    if method == METHOD_IQR:
        q1 = amounts.quantile(0.25)
        q3 = amounts.quantile(0.75)
        return float(q3 + iqr_factor * (q3 - q1))
    std = amounts.std()
    if pd.isna(std):
        std = 0.0
    return float(amounts.mean() + z_threshold * std)


def flag_unusual_expenses(
    df: pd.DataFrame,
    method: str = METHOD_IQR,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    iqr_factor: float = DEFAULT_IQR_FACTOR,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> pd.DataFrame:
    """One row per expense with its category's upper limit and an is_unusual flag.

    Categories with fewer than min_group_size expenses are not checked
    (checked is False, upper_limit is NaN, is_unusual is False).
    Income rows are ignored. Nothing is written anywhere.
    """
    _check_columns(df, REQUIRED_COLUMNS)
    _check_parameters(method, min_group_size, iqr_factor, z_threshold)

    expenses = df[df["type"] == "expense"].reset_index(drop=True)
    if expenses.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    amount = pd.to_numeric(expenses["amount"], errors="coerce")
    group = _group_labels(expenses["category"])

    upper = np.full(len(expenses), np.nan)
    size = np.zeros(len(expenses), dtype=int)
    checked = np.zeros(len(expenses), dtype=bool)
    for name in sorted(set(group)):
        rows = np.flatnonzero(group == name)
        size[rows] = len(rows)
        if len(rows) < min_group_size:
            continue
        upper[rows] = _upper_limit(
            amount.iloc[rows].dropna(), method, iqr_factor, z_threshold
        )
        checked[rows] = True

    unusual = checked & (amount.to_numpy(dtype=float) > upper)

    result = expenses[["id", "date", "description"]].copy()
    result["amount"] = amount.to_numpy(dtype=float)
    result["group"] = group
    result["group_size"] = size
    result["upper_limit"] = upper
    result["checked"] = checked
    result["is_unusual"] = unusual
    return result[RESULT_COLUMNS]


def only_unusual(result: pd.DataFrame) -> pd.DataFrame:
    """Flagged rows only, the ones furthest above their limit first."""
    _check_columns(result, ["amount", "upper_limit", "is_unusual"])
    flagged = result[result["is_unusual"].astype(bool)].copy()
    flagged["above_limit"] = flagged["amount"] - flagged["upper_limit"]
    return flagged.sort_values(
        "above_limit", ascending=False, kind="stable"
    ).reset_index(drop=True)