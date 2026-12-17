"""Prepare unusual-spending results for the Streamlit page (pure functions)."""

import pandas as pd

from spendiq.analytics.anomalies import (
    DEFAULT_MIN_GROUP_SIZE,
    METHOD_IQR,
    flag_unusual_expenses,
    only_unusual,
)
from spendiq.analytics.isolation import (
    DEFAULT_CONTAMINATION,
    DEFAULT_SEED,
    flag_with_isolation_forest,
    only_flagged,
)

METHOD_FOREST = "forest"
VIEW_METHODS = (METHOD_IQR, METHOD_FOREST)

IQR_TABLE_COLUMNS = [
    "date",
    "description",
    "amount",
    "group",
    "upper_limit",
    "above_limit",
]
FOREST_TABLE_COLUMNS = [
    "date",
    "description",
    "amount",
    "group",
    "ratio_to_median",
    "anomaly_score",
]


def _summary(result: pd.DataFrame, flagged: pd.DataFrame) -> dict:
    if result.empty:
        return {"expenses": 0, "checked": 0, "categories_not_checked": 0, "flagged": 0}
    unchecked = ~result["checked"].astype(bool)
    return {
        "expenses": len(result),
        "checked": int(result["checked"].sum()),
        "categories_not_checked": int(result.loc[unchecked, "group"].nunique()),
        "flagged": len(flagged),
    }


def unusual_expense_view(
    transactions: pd.DataFrame,
    method: str = METHOD_IQR,
    contamination=DEFAULT_CONTAMINATION,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    random_state: int = DEFAULT_SEED,
):
    """Return (table, summary) for the page. Nothing is written anywhere.

    table: the flagged expenses, most unusual first. IQR tables have
    upper_limit and above_limit; Isolation Forest tables have ratio_to_median
    and anomaly_score. summary: expenses, checked, categories_not_checked,
    flagged. contamination and random_state only matter for the forest.
    """
    if method not in VIEW_METHODS:
        raise ValueError(f"method must be one of {VIEW_METHODS}, got {method!r}")

    if method == METHOD_IQR:
        result = flag_unusual_expenses(
            transactions, method=METHOD_IQR, min_group_size=min_group_size
        )
        flagged = only_unusual(result)
        columns = IQR_TABLE_COLUMNS
    else:
        result = flag_with_isolation_forest(
            transactions,
            contamination=contamination,
            min_group_size=min_group_size,
            random_state=random_state,
        )
        flagged = only_flagged(result)
        columns = FOREST_TABLE_COLUMNS

    return flagged[columns].reset_index(drop=True), _summary(result, flagged)