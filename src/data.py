"""
Data loading utilities for the Dating-App ML POC.

Exposes:
- load_original(): returns the raw dataset as a DataFrame.
- load_engineered(): returns the V2 (feature-engineered) dataset.
- load_dataset_split(): returns (X_train, X_test, y_train, y_test) with a
  reproducible 80/20 stratified split. This is the canonical split consumed
  by metrics.py and scripts/main.py.

All paths come from src/config.py; no hardcoded paths here.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ORIGINAL_DATA_FILE,
    ENGINEERED_DATA_FILE,
    TARGET_COL,
    RANDOM_STATE,
)


def load_original() -> pd.DataFrame:
    """Load the raw, untouched dataset as delivered."""
    df = pd.read_csv(ORIGINAL_DATA_FILE)
    return df


def load_engineered() -> pd.DataFrame:
    """Load the V2 engineered dataset (from Deliverable 2).

    Columns are all numeric except the target column (`Looking_For`).
    Expected columns include `engagement` (the engagement_score composite),
    `interest_count`, age/swipe band one-hots, and the standard one-hots
    for Gender / Children / Occupation / Interests.
    """
    df = pd.read_csv(ENGINEERED_DATA_FILE)
    return df


def load_dataset_split(
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return a stratified 80/20 train/test split of the engineered dataset.

    Parameters
    ----------
    test_size : float
        Fraction of the data reserved for the held-out test set. Default 0.2.
    random_state : int
        Seed for reproducibility. Default from config.RANDOM_STATE (=42).

    Returns
    -------
    X_train, X_test : pd.DataFrame
        Feature matrices.
    y_train, y_test : pd.Series
        Target series (string labels: Casual Dating / Long-term Relationship /
        Friendship / Marriage).

    Notes
    -----
    The split is stratified on the target to preserve the (mild) class
    imbalance in both train and test sets.
    """
    df = load_engineered()

    if TARGET_COL not in df.columns:
        raise KeyError(
            f"Target column '{TARGET_COL}' not found in engineered dataset. "
            f"Available columns: {list(df.columns)}"
        )

    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
