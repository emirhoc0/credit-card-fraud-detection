"""Class imbalance handling: SMOTE (over-sampling) and random under-sampling.

These must only ever be applied to the training set. Resampling the test set
would fabricate or discard real evaluation examples and produce metrics that
don't reflect real-world performance.
"""

from typing import Literal

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from src.config import RANDOM_SEED

Strategy = Literal["none", "smote", "undersample"]


def get_resampler(strategy: Strategy, random_state: int = RANDOM_SEED):
    """Return an imbalanced-learn resampler for the given strategy, or None for 'none'."""
    if strategy == "smote":
        return SMOTE(random_state=random_state)
    if strategy == "undersample":
        return RandomUnderSampler(random_state=random_state)
    if strategy == "none":
        return None
    raise ValueError(f"Unknown resampling strategy: {strategy!r}")


def resample_training_data(
    X_train: pd.DataFrame, y_train: pd.Series, strategy: Strategy
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply the given resampling strategy to the TRAINING data only.

    strategy='none' returns X_train/y_train unchanged, serving as a baseline
    to demonstrate why imbalance handling matters.
    """
    resampler = get_resampler(strategy)
    if resampler is None:
        return X_train, y_train
    X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
    return X_resampled, y_resampled
