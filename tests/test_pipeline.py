"""Unit tests against synthetic data — never touches the real Kaggle CSV."""

import numpy as np
import pandas as pd
import pytest

from src.config import RANDOM_SEED
from src.evaluation import find_threshold_for_recall
from src.preprocessing import split_data
from src.resampling import resample_training_data


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """A small, heavily imbalanced synthetic dataset shaped like creditcard.csv."""
    rng = np.random.default_rng(RANDOM_SEED)
    n_legit, n_fraud = 980, 20
    legit = pd.DataFrame(
        {
            "Time": rng.uniform(0, 100_000, n_legit),
            "V1": rng.normal(0, 1, n_legit),
            "V2": rng.normal(0, 1, n_legit),
            "Amount": rng.exponential(50, n_legit),
            "Class": 0,
        }
    )
    fraud = pd.DataFrame(
        {
            "Time": rng.uniform(0, 100_000, n_fraud),
            "V1": rng.normal(3, 1, n_fraud),
            "V2": rng.normal(3, 1, n_fraud),
            "Amount": rng.exponential(200, n_fraud),
            "Class": 1,
        }
    )
    return pd.concat([legit, fraud], ignore_index=True)


def test_split_data_preserves_class_ratio(synthetic_df):
    X_train, X_test, y_train, y_test = split_data(synthetic_df, test_size=0.2)

    overall_ratio = synthetic_df["Class"].mean()
    train_ratio = y_train.mean()
    test_ratio = y_test.mean()

    assert train_ratio == pytest.approx(overall_ratio, abs=0.02)
    assert test_ratio == pytest.approx(overall_ratio, abs=0.02)
    assert len(X_train) + len(X_test) == len(synthetic_df)


def test_resample_training_data_smote_balances_classes(synthetic_df):
    X_train, _, y_train, _ = split_data(synthetic_df, test_size=0.2)
    X_res, y_res = resample_training_data(X_train, y_train, "smote")
    counts = y_res.value_counts()
    assert counts[0] == counts[1]


def test_resample_training_data_undersample_balances_classes(synthetic_df):
    X_train, _, y_train, _ = split_data(synthetic_df, test_size=0.2)
    X_res, y_res = resample_training_data(X_train, y_train, "undersample")
    counts = y_res.value_counts()
    assert counts[0] == counts[1]
    assert len(X_res) < len(X_train)


def test_resample_training_data_none_is_passthrough(synthetic_df):
    X_train, _, y_train, _ = split_data(synthetic_df, test_size=0.2)
    X_res, y_res = resample_training_data(X_train, y_train, "none")
    assert X_res is X_train
    assert y_res is y_train


def test_find_threshold_for_recall_meets_target():
    # Construct a toy scenario where probability rank order is known:
    # the model separates positives (mostly higher scores) from negatives.
    y_true = np.array([0] * 8 + [1] * 8)
    y_proba = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                         0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85])

    threshold, precision, recall = find_threshold_for_recall(y_true, y_proba, target_recall=0.75)

    assert recall >= 0.75
    predicted = (y_proba >= threshold).astype(int)
    achieved_recall = predicted[y_true == 1].mean()
    assert achieved_recall >= 0.75


def test_find_threshold_for_recall_raises_when_unreachable():
    # Recall can never exceed 1.0, regardless of the data, so any target
    # above 1.0 is unreachable by construction.
    y_true = np.array([0, 0, 0, 1])
    y_proba = np.array([0.9, 0.8, 0.7, 0.1])
    with pytest.raises(ValueError):
        find_threshold_for_recall(y_true, y_proba, target_recall=1.5)
