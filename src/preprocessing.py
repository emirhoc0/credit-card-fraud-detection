"""Stratified train/test splitting and leakage-safe feature scaling.

The split happens BEFORE scaling, and the scaler is fit on the training set
only. Many public notebooks for this dataset scale before splitting, which
lets test-set values leak into the scaler's median/IQR statistics.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.config import RANDOM_SEED, SCALE_COLUMNS, TARGET_COL, TEST_SIZE


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split, preserving the fraud rate in both splits."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def fit_scaler(X_train: pd.DataFrame, columns: tuple[str, ...] = SCALE_COLUMNS) -> RobustScaler:
    """Fit a RobustScaler using only training-set statistics (median/IQR).

    RobustScaler is preferred over StandardScaler here because Amount has
    heavy outliers (large legitimate purchases) that would otherwise skew a
    mean/std-based scale. V1-V28 are already PCA-derived and roughly
    standardized, so they are intentionally left untouched.
    """
    scaler = RobustScaler()
    scaler.fit(X_train[list(columns)])
    return scaler


def apply_scaler(
    X: pd.DataFrame, scaler: RobustScaler, columns: tuple[str, ...] = SCALE_COLUMNS
) -> pd.DataFrame:
    """Transform Time/Amount on a copy of X using an already-fit scaler."""
    X_scaled = X.copy()
    X_scaled[list(columns)] = scaler.transform(X[list(columns)])
    return X_scaled
