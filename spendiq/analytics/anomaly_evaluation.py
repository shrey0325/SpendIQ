"""Test the unusual-spending detectors with INJECTED anomalies (pure functions).

The real data has no labelled anomalies, so known large expenses are added to
an in-memory copy and each method is checked on whether it finds them. The
results only describe this synthetic test, not real-world accuracy.
"""

import numpy as np
import pandas as pd

from spendiq.analytics.anomalies import (
    DEFAULT_MIN_GROUP_SIZE,
    METHOD_IQR,
    METHOD_ZSCORE,
    REQUIRED_COLUMNS,
    UNCATEGORISED,
    _group_labels,
    flag_unusual_expenses,
)
from spendiq.analytics.isolation import DEFAULT_SEED, flag_with_isolation_forest

DEFAULT_MULTIPLIERS = (1.5, 2.0, 3.0, 5.0)
DEFAULT_SKIP_CATEGORIES = ("Rent",)
DEFAULT_FOREST_CONTAMINATIONS = ("auto", 0.05)
INJECTED_DATE = "2025-06-15"
INJECTED_PREFIX = "INJECTED test expense"

EVALUATION_COLUMNS = [
    "method",
    "multiplier",
    "injected_caught",
    "injected_total",
    "normal_flagged",
    "normal_total",
]


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def inject_expenses(
    df: pd.DataFrame,
    multiplier: float,
    skip_categories=DEFAULT_SKIP_CATEGORIES,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
):
    """Add one large expense per category to a COPY of df.

    The amount is multiplier x the category's median expense. Categories in
    skip_categories and categories with fewer than min_group_size usable
    expenses get nothing. Returns (combined_df, injected_ids); df itself is not
    changed.
    """
    _check_columns(df, REQUIRED_COLUMNS)
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, (int, float))
        or not multiplier > 0
    ):
        raise ValueError(f"multiplier must be a number greater than 0, got {multiplier!r}")

    expenses = df[df["type"] == "expense"]
    amount = pd.to_numeric(expenses["amount"], errors="coerce")
    group = pd.Series(_group_labels(expenses["category"]), index=expenses.index)
    next_id = int(pd.to_numeric(df["id"]).max()) + 1 if len(df) else 1

    rows = []
    for name in sorted(set(group)):
        if name in skip_categories:
            continue
        values = amount[group == name]
        values = values[np.isfinite(values) & (values > 0)]
        if len(values) < min_group_size:
            continue
        rows.append(
            {
                "id": next_id + len(rows),
                "date": INJECTED_DATE,
                "description": f"{INJECTED_PREFIX} {name}",
                "amount": round(float(values.median() * multiplier), 2),
                "type": "expense",
                "category": None if name == UNCATEGORISED else name,
            }
        )
    if not rows:
        raise ValueError("No category has enough expenses to inject into")

    injected = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    combined = pd.concat([df[REQUIRED_COLUMNS], injected], ignore_index=True)
    return combined, [row["id"] for row in rows]


def _flagged_ids(result: pd.DataFrame) -> set:
    if result.empty:
        return set()
    return set(result.loc[result["is_unusual"].astype(bool), "id"].tolist())


def evaluate_detectors(
    df: pd.DataFrame,
    multipliers=DEFAULT_MULTIPLIERS,
    forest_contaminations=DEFAULT_FOREST_CONTAMINATIONS,
    skip_categories=DEFAULT_SKIP_CATEGORIES,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    random_state: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """For each multiplier and method: injected caught, normal rows flagged.

    normal_flagged counts the ORIGINAL expenses a method flags (anything that
    is not injected); normal_total is how many original expenses there are.
    """
    _check_columns(df, REQUIRED_COLUMNS)
    multipliers = list(multipliers)
    if not multipliers:
        raise ValueError("multipliers must not be empty")

    normal_total = int((df["type"] == "expense").sum())
    rows = []
    for multiplier in multipliers:
        combined, injected_ids = inject_expenses(
            df, multiplier, skip_categories, min_group_size
        )
        injected = set(injected_ids)

        flagged = {
            METHOD_IQR: _flagged_ids(
                flag_unusual_expenses(
                    combined, method=METHOD_IQR, min_group_size=min_group_size
                )
            ),
            METHOD_ZSCORE: _flagged_ids(
                flag_unusual_expenses(
                    combined, method=METHOD_ZSCORE, min_group_size=min_group_size
                )
            ),
        }
        for contamination in forest_contaminations:
            flagged[f"forest {contamination}"] = _flagged_ids(
                flag_with_isolation_forest(
                    combined,
                    contamination=contamination,
                    min_group_size=min_group_size,
                    random_state=random_state,
                )
            )

        for method, ids in flagged.items():
            rows.append(
                {
                    "method": method,
                    "multiplier": multiplier,
                    "injected_caught": len(ids & injected),
                    "injected_total": len(injected),
                    "normal_flagged": len(ids - injected),
                    "normal_total": normal_total,
                }
            )
    return pd.DataFrame(rows, columns=EVALUATION_COLUMNS)