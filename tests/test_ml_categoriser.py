import numpy as np
import pandas as pd
import pytest

from spendiq.ml.categoriser import (
    PREDICTION_COLUMNS,
    load_model,
    predict_with_confidence,
    save_model,
    train_categoriser,
)

TEXTS = [
    "swiggy order", "zomato order", "dominos pizza", "mcdonalds burger", "cafe coffee day",
    "uber ride", "ola cab", "metro ride", "rapido bike", "petrol pump",
    "dmart", "bigbasket order", "reliance fresh", "grocery store", "vegetable market",
]
LABELS = ["Food & Dining"] * 5 + ["Transport"] * 5 + ["Groceries"] * 5


@pytest.fixture
def model():
    return train_categoriser(TEXTS, LABELS)


def test_train_returns_fitted_model_with_all_classes(model):
    assert sorted(model.classes_) == ["Food & Dining", "Groceries", "Transport"]


def test_train_with_balanced_classes_works():
    balanced = train_categoriser(TEXTS, LABELS, balance_classes=True)
    assert sorted(balanced.classes_) == ["Food & Dining", "Groceries", "Transport"]


def test_train_is_deterministic():
    first = train_categoriser(TEXTS, LABELS)
    second = train_categoriser(TEXTS, LABELS)
    assert np.allclose(first.predict_proba(["swiggy"]), second.predict_proba(["swiggy"]))


def test_train_empty_raises():
    with pytest.raises(ValueError):
        train_categoriser([], [])


def test_train_length_mismatch_raises():
    with pytest.raises(ValueError):
        train_categoriser(["a", "b"], ["Food & Dining"])


def test_train_single_class_raises():
    with pytest.raises(ValueError):
        train_categoriser(["a", "b"], ["Food & Dining", "Food & Dining"])


def test_obvious_examples_get_the_right_category(model):
    result = predict_with_confidence(model, ["swiggy order", "uber ride"], threshold=0.01)
    assert list(result["category"]) == ["Food & Dining", "Transport"]


def test_predict_columns_and_length(model):
    result = predict_with_confidence(model, ["swiggy order", "dmart", "metro ride"])
    assert list(result.columns) == PREDICTION_COLUMNS
    assert len(result) == 3


def test_very_low_threshold_labels_everything(model):
    # With 3 classes the top probability is always at least 1/3.
    result = predict_with_confidence(model, ["swiggy order", "qqqq zzzz"], threshold=0.01)
    assert result["category"].notna().all()


def test_threshold_one_labels_nothing(model):
    # Probabilities of a regularised model are always below 1.0.
    result = predict_with_confidence(model, ["swiggy order", "uber ride"], threshold=1.0)
    assert result["category"].isna().all()


def test_confidence_is_between_zero_and_one(model):
    result = predict_with_confidence(model, ["swiggy order", "dmart", "qqqq zzzz"])
    assert ((result["confidence"] > 0) & (result["confidence"] <= 1)).all()


def test_unknown_words_still_return_a_row(model):
    result = predict_with_confidence(model, ["qqqq zzzz"])
    assert len(result) == 1


def test_predict_empty_input_returns_empty_with_columns(model):
    result = predict_with_confidence(model, [])
    assert result.empty
    assert list(result.columns) == PREDICTION_COLUMNS


@pytest.mark.parametrize("bad_threshold", [0, -0.1, 1.1, None, "x", True])
def test_invalid_threshold_raises(model, bad_threshold):
    with pytest.raises(ValueError):
        predict_with_confidence(model, ["swiggy order"], threshold=bad_threshold)


def test_save_creates_folder_and_load_round_trips(model, tmp_path):
    path = tmp_path / "nested" / "categoriser.joblib"
    save_model(model, path)
    assert path.is_file()

    loaded = load_model(path)
    original = predict_with_confidence(model, TEXTS, threshold=0.01)
    restored = predict_with_confidence(loaded, TEXTS, threshold=0.01)
    pd.testing.assert_frame_equal(original, restored)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")