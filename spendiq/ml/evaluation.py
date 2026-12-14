"""Train/test splits for judging the categoriser honestly.

Pure functions: DataFrame in, DataFrames out. No scikit-learn here.

Splitting by group keeps related rows together. If every row of a merchant
is on the same side of the split, the test shows how the model behaves on a
merchant it has never seen, which is the hard (and realistic) case.
"""

import numpy as np
import pandas as pd

from spendiq.ml.dataset import LABEL_COLUMN, TEXT_COLUMN

# Words that decorate a merchant name but are not the merchant itself.
NOISE_TOKENS = ("upi", "pos", "order")
DEFAULT_TEST_FRACTION = 0.25
DEFAULT_SEED = 42


def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _check_fraction(test_fraction) -> None:
    if (
        isinstance(test_fraction, bool)
        or not isinstance(test_fraction, (int, float))
        or not 0 < test_fraction < 1
    ):
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction!r}")


def merchant_key(text, noise_tokens=NOISE_TOKENS) -> str:
    """Reduce a cleaned description to its merchant.

    "upi swiggy" and "swiggy order" both become "swiggy". If removing the
    noise words would leave nothing, the original words are kept.
    Missing values become "".
    """
    if text is None or pd.isna(text):
        return ""
    words = str(text).split()
    kept = [word for word in words if word not in noise_tokens]
    return " ".join(kept or words)


def split_by_group(
    data: pd.DataFrame,
    groups,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
):
    """Split training data into (train, test) so that no group is on both sides.

    groups has one value per row of data (same order). Groups are chosen
    separately inside each category, so every category with at least two
    groups appears in both train and test. A category with a single group
    goes entirely to train (it cannot be tested on something unseen).
    The result is deterministic for a given seed.
    """
    _check_columns(data, [TEXT_COLUMN, LABEL_COLUMN])
    _check_fraction(test_fraction)

    data = data.reset_index(drop=True)
    group_values = np.asarray(groups, dtype=object)
    if len(group_values) != len(data):
        raise ValueError(
            f"groups must have one value per row: {len(group_values)} groups, {len(data)} rows"
        )

    rng = np.random.default_rng(seed)
    in_test = np.zeros(len(data), dtype=bool)
    for category in sorted(data[LABEL_COLUMN].unique()):
        rows = np.flatnonzero((data[LABEL_COLUMN] == category).to_numpy())
        unique = sorted(set(group_values[rows]), key=str)
        if len(unique) < 2:
            continue
        n_test = min(max(round(len(unique) * test_fraction), 1), len(unique) - 1)
        chosen = {unique[i] for i in rng.permutation(len(unique))[:n_test]}
        in_test[rows] = [value in chosen for value in group_values[rows]]

    return data[~in_test].reset_index(drop=True), data[in_test].reset_index(drop=True)