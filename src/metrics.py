"""
Model training and evaluation utilities.

The single public entry point is `compute_all_metrics()` which:
1. Fits every model registered in src.config.MODELS on the training split.
2. Evaluates each model on the held-out test set.
3. Returns a tidy pandas DataFrame with one row per model and columns:
   model, accuracy, macro_f1, macro_precision, macro_recall, train_macro_f1.

`scripts/main.py` calls this function and persists the result to
`results/model_metrics.csv`.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import MODELS
from src.data import load_dataset_split


def evaluate_model(
    name: str,
    estimator,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """Fit `estimator` on the training set and return a metrics dict.

    Macro-averaged precision/recall/F1 are reported (the primary metric for
    this project, as defended in Deliverables 1 and 3). Accuracy is included
    as a secondary metric and a sanity check against the most-frequent
    baseline (~27.5% on this dataset).

    The estimator is cloned so the caller's model registry is not mutated.
    """
    model = clone(estimator)
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred_test),
        "macro_f1": f1_score(y_test, y_pred_test, average="macro"),
        "macro_precision": precision_score(
            y_test, y_pred_test, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_test, y_pred_test, average="macro", zero_division=0
        ),
        # Train macro-F1 is reported to surface overfitting: a model with
        # train-F1 near 1.0 but test-F1 near 0.25 is memorizing rather
        # than learning. This is the diagnostic from Deliverable 3.
        "train_macro_f1": f1_score(y_train, y_pred_train, average="macro"),
    }


def compute_all_metrics(
    models: dict | None = None,
) -> pd.DataFrame:
    """Train and evaluate every model in the registry.

    Parameters
    ----------
    models : dict, optional
        Mapping `{name: estimator}`. Defaults to `src.config.MODELS`.

    Returns
    -------
    pd.DataFrame
        One row per model with metric columns. Sorted by macro_f1 descending
        so the leading model is on top.
    """
    if models is None:
        models = MODELS

    X_train, X_test, y_train, y_test = load_dataset_split()

    rows: Iterable[dict] = (
        evaluate_model(name, est, X_train, X_test, y_train, y_test)
        for name, est in models.items()
    )

    df = pd.DataFrame(list(rows))
    df = df.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    return df
