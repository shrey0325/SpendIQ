"""Isolation Forest for unusual spending. Pure functions: DataFrame in, DataFrame out.

Every expense is compared with the typical (median) amount of its own
category, so a rent payment is never judged against grocery bills. The forest
looks at one number per expense: log(amount / category median).

anomaly_score is only a RANKING (higher = more unusual). It is not a
probability. With a numeric contamination the forest flags about that share of
rows even when all the data is normal.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from spendiq.analytics.anomalies import (
    DEFAULT_MIN_GROUP_SIZE,
    REQUIRED_COLUMNS,
    _group_labels,
)

CONTAMINATION_AUTO = "auto"
DEFAULT_CONTAMINATION = CONTAMINATION_AUTO
DEFAULT_TREES = 200
DEFAULT_SEED = 42

RESULT_COLUMNS = [
    "id",
    "date",
    "description",
    "amount",
    "group",
    "group_size",
    "ratio_to_median",
    "anomaly_score",
    "checked",
    "is_unusual",
]


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _check_contamination(value) -> None:
    if isinstance(value, str):
        if value != CONTAMINATION_AUTO:
            raise ValueError(f"contamination must be 'auto' or a number, got {value!r}")
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 0.5:
        raise ValueError(
            f"contamination must be 'auto' or a number in (0, 0.5], got {value!r}"
        )


def _check_int(value, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def flag_with_isolation_forest(
    df: pd.DataFrame,
    contamination=DEFAULT_CONTAMINATION,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    n_estimators: int = DEFAULT_TREES,
    random_state: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """One row per expense with ratio_to_median, anomaly_score and is_unusual.

    ratio_to_median 2.0 means twice the typical amount of its category.
    Only unusually HIGH amounts (ratio above 1) can be flagged. Categories with
    fewer than min_group_size usable expenses are not checked (checked False,
    ratio and score are NaN, is_unusual False). Income rows are ignored.
    Nothing is written anywhere.
    """
    _check_columns(df, REQUIRED_COLUMNS)
    _check_contamination(contamination)
    _check_int(min_group_size, "min_group_size", 2)
    _check_int(n_estimators, "n_estimators", 1)
    _check_int(random_state, "random_state", 0)

    expenses = df[df["type"] == "expense"].reset_index(drop=True)
    if expenses.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    amount = pd.to_numeric(expenses["amount"], errors="coerce").to_numpy(dtype=float)
    usable = np.isfinite(amount) & (amount > 0)
    group = _group_labels(expenses["category"])

    count = len(expenses)
    size = np.zeros(count, dtype=int)
    median = np.full(count, np.nan)
    checked = np.zeros(count, dtype=bool)
    for name in sorted(set(group)):
        rows = np.flatnonzero(group == name)
        size[rows] = len(rows)
        valid = rows[usable[rows]]
        if len(valid) < min_group_size:
            continue
        median[valid] = np.median(amount[valid])
        checked[valid] = True

    ratio = np.full(count, np.nan)
    ratio[checked] = amount[checked] / median[checked]
    score = np.full(count, np.nan)
    unusual = np.zeros(count, dtype=bool)

    if checked.sum() >= 2:
        features = np.log(ratio[checked]).reshape(-1, 1)
        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        model.fit(features)
        score[checked] = -model.score_samples(features)
        outlier = model.predict(features) == -1
        unusual[checked] = outlier & (ratio[checked] > 1.0)

    result = expenses[["id", "date", "description"]].copy()
    result["amount"] = amount
    result["group"] = group
    result["group_size"] = size
    result["ratio_to_median"] = ratio
    result["anomaly_score"] = score
    result["checked"] = checked
    result["is_unusual"] = unusual
    return result[RESULT_COLUMNS]


def only_flagged(result: pd.DataFrame) -> pd.DataFrame:
    """Flagged rows only, the highest anomaly_score first."""
    _check_columns(result, ["anomaly_score", "is_unusual"])
    flagged = result[result["is_unusual"].astype(bool)]
    return flagged.sort_values(
        "anomaly_score", ascending=False, kind="stable"
    ).reset_index(drop=True)