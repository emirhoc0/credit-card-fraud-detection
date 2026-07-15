"""Exploratory data analysis: class balance and Time/Amount distributions."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import TARGET_COL

sns.set_theme(style="whitegrid")


def class_balance_summary(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """Return a table of counts and percentages per class.

    Makes the severity of the imbalance (~0.17% fraud) explicit rather than
    leaving it implicit in a raw value_counts() call.
    """
    counts = df[target_col].value_counts().sort_index()
    percentages = df[target_col].value_counts(normalize=True).sort_index() * 100
    summary = pd.DataFrame({"count": counts, "percentage": percentages.round(4)})
    summary.index = summary.index.map({0: "Legitimate (0)", 1: "Fraud (1)"})
    return summary


def plot_class_distribution(
    df: pd.DataFrame, target_col: str = TARGET_COL, save_path: Path | None = None
) -> plt.Figure:
    """Bar plot of class counts on a log scale (a linear scale would make the fraud bar invisible)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[target_col].value_counts().sort_index()
    sns.barplot(x=["Legitimate", "Fraud"], y=counts.values, hue=["Legitimate", "Fraud"], legend=False, ax=ax)
    ax.set_yscale("log")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Class Distribution: Legitimate vs. Fraud")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_time_amount_distributions(
    df: pd.DataFrame, target_col: str = TARGET_COL, save_path: Path | None = None
) -> plt.Figure:
    """Histograms of Time and Amount, split by class, since these are the only human-interpretable features."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    sns.histplot(df["Time"], bins=50, ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title("Time Distribution (all transactions)")

    sns.histplot(
        data=df, x="Time", hue=target_col, bins=50, stat="density", common_norm=False, ax=axes[0, 1]
    )
    axes[0, 1].set_title("Time Distribution by Class (density)")

    sns.histplot(df["Amount"], bins=50, ax=axes[1, 0], color="darkorange")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Amount Distribution (all transactions, log y)")

    sns.boxplot(data=df, x=target_col, y="Amount", hue=target_col, legend=False, ax=axes[1, 1])
    axes[1, 1].set_ylim(0, df["Amount"].quantile(0.99))
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["Legitimate", "Fraud"])
    axes[1, 1].set_title("Amount by Class (clipped at 99th percentile)")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig
