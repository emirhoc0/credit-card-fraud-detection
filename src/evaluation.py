"""Imbalance-aware evaluation: metrics, comparison table, plots, and threshold tuning.

Accuracy is not used anywhere here: with ~0.17% fraud, a model that predicts
"legitimate" for everything scores ~99.83% accuracy while catching zero
fraud. Precision/Recall/F1/AUPRC (average precision) are used instead, with
AUPRC as the headline ranking metric.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict[str, float]:
    """Precision, recall, F1, AUPRC (average precision), and ROC-AUC.

    ROC-AUC is included for reference but should not be used to pick a
    winner on this dataset: its false-positive-rate term is diluted by the
    huge negative class, so it stays misleadingly high even for weak models.
    """
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auprc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def build_comparison_table(
    fitted_models: dict[tuple[str, str], ClassifierMixin],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """One row per (strategy, model), sorted by AUPRC descending."""
    rows = []
    for (strategy, model_name), model in fitted_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        metrics = compute_classification_metrics(y_test, y_pred, y_proba)
        rows.append({"strategy": strategy, "model": model_name, **metrics})
    table = pd.DataFrame(rows).sort_values("auprc", ascending=False).reset_index(drop=True)
    return table


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "",
    ax: plt.Axes | None = None,
    save_path: Path | None = None,
) -> plt.Axes:
    """Plot a 2x2 confusion matrix with counts (Legitimate/Fraud labels)."""
    cm = confusion_matrix(y_true, y_pred)
    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_yticklabels(["Legitimate", "Fraud"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    if owns_fig and save_path is not None:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
    return ax


def plot_precision_recall_curve(
    y_true: np.ndarray, y_proba: np.ndarray, label: str = "", ax: plt.Axes | None = None
) -> plt.Axes:
    """Plot a single precision-recall curve."""
    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(figsize=(6, 5))
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    ax.plot(recall, precision, label=f"{label} (AUPRC={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    return ax


def plot_pr_curves_comparison(
    fitted_models: dict[tuple[str, str], ClassifierMixin],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: Path | None = None,
) -> plt.Figure:
    """Overlay PR curves for every fitted (strategy, model) combination on one axis."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for (strategy, model_name), model in fitted_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        plot_precision_recall_curve(y_test, y_proba, label=f"{strategy}/{model_name}", ax=ax)
    ax.set_title("Precision-Recall Curve Comparison")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


def find_threshold_for_recall(
    y_true: np.ndarray, y_proba: np.ndarray, target_recall: float = 0.9
) -> tuple[float, float, float]:
    """Find the largest decision threshold that still achieves >= target_recall.

    A larger threshold means fewer false positives, so among thresholds that
    meet the recall target we pick the largest (most conservative) one.

    Returns:
        (threshold, precision_at_threshold, recall_at_threshold)
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision/recall have one more element than thresholds (final point is
    # threshold=inf); drop that last point so arrays align.
    precision, recall = precision[:-1], recall[:-1]

    eligible = recall >= target_recall
    if not eligible.any():
        raise ValueError(
            f"No threshold in the observed range achieves recall >= {target_recall}."
        )
    eligible_idx = np.where(eligible)[0]
    best_idx = eligible_idx[np.argmax(thresholds[eligible_idx])]
    return float(thresholds[best_idx]), float(precision[best_idx]), float(recall[best_idx])


def apply_threshold(y_proba: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert probabilities to hard 0/1 predictions at the given threshold."""
    return (y_proba >= threshold).astype(int)
