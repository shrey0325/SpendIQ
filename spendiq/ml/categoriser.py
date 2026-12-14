"""Expense categoriser: TF-IDF + Logistic Regression with a confidence threshold.

The functions take plain lists/Series of cleaned descriptions (see
spendiq.ml.dataset) and know nothing about SQL or Streamlit.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DEFAULT_CONFIDENCE_THRESHOLD = 0.5
PREDICTION_COLUMNS = ["category", "confidence"]


def _check_threshold(threshold) -> None:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"Threshold must be a number, got {threshold!r}")
    if not 0 < threshold <= 1:  # also rejects NaN
        raise ValueError(f"Threshold must be above 0 and at most 1, got {threshold!r}")


def build_pipeline(balance_classes: bool = False) -> Pipeline:
    """An untrained pipeline: TF-IDF features, then Logistic Regression."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced" if balance_classes else None,
                ),
            ),
        ]
    )


def train_categoriser(texts, labels, balance_classes: bool = False) -> Pipeline:
    """Train on cleaned descriptions and their known categories.

    Training is deterministic (the lbfgs solver has no randomness), so the
    same data always gives the same model.
    """
    texts = [str(text) for text in texts]
    labels = [str(label) for label in labels]
    if not texts:
        raise ValueError("No training data")
    if len(texts) != len(labels):
        raise ValueError(
            f"texts and labels must have the same length, got {len(texts)} and {len(labels)}"
        )
    if len(set(labels)) < 2:
        raise ValueError("Need at least two different categories to train")

    model = build_pipeline(balance_classes)
    model.fit(texts, labels)
    return model


def predict_with_confidence(
    model: Pipeline, texts, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
) -> pd.DataFrame:
    """Predict a category for each text, or None when the model is not sure.

    Returns columns: category, confidence. Row i belongs to texts[i]
    (positional order, not any index the input had). confidence is the
    highest class probability.
    """
    _check_threshold(threshold)
    texts = [str(text) for text in texts]
    if not texts:
        return pd.DataFrame(
            {
                "category": pd.Series(dtype=object),
                "confidence": pd.Series(dtype="float64"),
            }
        )

    probabilities = model.predict_proba(texts)
    best = probabilities.argmax(axis=1)
    confidence = probabilities[np.arange(len(texts)), best]
    categories = np.asarray(model.classes_, dtype=object)[best]
    categories = np.where(confidence >= threshold, categories, None)

    return pd.DataFrame(
        {
            "category": pd.Series(categories, dtype=object),
            "confidence": confidence.round(4),
        }
    )


def save_model(model: Pipeline, path) -> None:
    """Save a trained model, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path) -> Pipeline:
    """Load a model saved by save_model. Only load files you created yourself."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No trained model at {path}. Train one first.")
    return joblib.load(path)