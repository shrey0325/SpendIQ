"""Summaries of unusual-spending results, ready for printing (pure functions)."""

import pandas as pd

from spendiq.analytics.anomalies import (
    DEFAULT_MIN_GROUP_SIZE,
    METHOD_IQR,
    METHOD_ZSCORE,
    flag_unusual_expenses,
    only_unusual,
)

COMPARISON_COLUMNS = ["group", "rows", "checked", "iqr_flagged", "zscore_flagged"]
FLAGGED_COLUMNS = [
    "date",
    "description",
    "amount",
    "group",
    "upper_limit",
    "above_limit",
]


def method_comparison(df, min_group_size=DEFAULT_MIN_GROUP_SIZE):
    """One row per category: expense count, whether it was checked, and how many
    expenses IQR and z-score flag. Both methods use the same groups."""
    iqr = flag_unusual_expenses(df, method=METHOD_IQR, min_group_size=min_group_size)
    zscore = flag_unusual_expenses(
        df, method=METHOD_ZSCORE, min_group_size=min_group_size
    )
    if iqr.empty:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)

    by_iqr = iqr.groupby("group")
    table = pd.DataFrame(
        {
            "rows": by_iqr["id"].size(),
            "checked": by_iqr["checked"].first(),
            "iqr_flagged": by_iqr["is_unusual"].sum(),
            "zscore_flagged": zscore.groupby("group")["is_unusual"].sum(),
        }
    )
    table.index.name = "group"
    table = table.reset_index()
    for column in ("rows", "iqr_flagged", "zscore_flagged"):
        table[column] = table[column].astype(int)
    table["checked"] = table["checked"].astype(bool)
    return table[COMPARISON_COLUMNS]


def flagged_rows(result, top=20):
    """The top flagged rows of a flag_unusual_expenses() result, biggest excess first."""
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError(f"top must be an integer >= 1, got {top!r}")
    return only_unusual(result).head(top)[FLAGGED_COLUMNS].reset_index(drop=True)