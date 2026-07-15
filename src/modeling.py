"""Model definitions and training orchestration.

Baseline: Logistic Regression.
Advanced/ensemble: Random Forest and XGBoost.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_SEED


def get_models(random_state: int = RANDOM_SEED) -> dict[str, ClassifierMixin]:
    """Return the fresh, untrained model instances used throughout the project."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=random_state
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def train_model(model: ClassifierMixin, X_train: pd.DataFrame, y_train: pd.Series) -> ClassifierMixin:
    """Fit a single model in place and return it."""
    model.fit(X_train, y_train)
    return model


def train_all_combinations(
    models: dict[str, ClassifierMixin],
    strategies: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[tuple[str, str], ClassifierMixin]:
    """Train every (strategy, model) combination.

    Resampling is applied once per strategy (not once per model) since it
    only depends on the training data, not the classifier.
    """
    from src.resampling import resample_training_data

    fitted: dict[tuple[str, str], ClassifierMixin] = {}
    for strategy in strategies:
        X_res, y_res = resample_training_data(X_train, y_train, strategy)
        for model_name, model_template in models.items():
            # Clone a fresh instance per combination so fits don't share state.
            model = model_template.__class__(**model_template.get_params())
            train_model(model, X_res, y_res)
            fitted[(strategy, model_name)] = model
    return fitted


def save_model(model: ClassifierMixin, name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Save a fitted model to models_dir/<name>.joblib."""
    path = models_dir / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    return path


def load_model(path: Path) -> ClassifierMixin:
    """Load a previously saved model.

    joblib.load deserializes via pickle; safe here since it only ever loads
    artifacts this project trained and saved itself under models/, never
    files from an untrusted/external source.
    """
    return joblib.load(path)
