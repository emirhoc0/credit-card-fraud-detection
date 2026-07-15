#!/usr/bin/env python
"""Headless CLI entrypoint for the fraud detection pipeline.

Usage:
    python run_pipeline.py            # full 3-strategy x 3-model grid
    python run_pipeline.py --quick    # 1 strategy x 1 model, small n_estimators, for fast verification
"""

import argparse
import json
import sys

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_SEED, RAW_DATA_PATH, STRATEGIES
from src.data_loader import DatasetNotFoundError, load_raw_data
from src.eda import plot_class_distribution, plot_time_amount_distributions
from src.evaluation import build_comparison_table, find_threshold_for_recall, plot_pr_curves_comparison
from src.modeling import get_models, save_model, train_all_combinations
from src.preprocessing import apply_scaler, fit_scaler, split_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the credit card fraud detection pipeline.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke test: one strategy, one model, small n_estimators.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        df = load_raw_data(RAW_DATA_PATH)
    except DatasetNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    print(f"Loaded {len(df):,} rows. Fraud rate: {df['Class'].mean() * 100:.4f}%")

    X_train, X_test, y_train, y_test = split_data(df)
    scaler = fit_scaler(X_train)
    X_train = apply_scaler(X_train, scaler)
    X_test = apply_scaler(X_test, scaler)

    models = get_models(random_state=RANDOM_SEED)
    strategies = list(STRATEGIES)

    if args.quick:
        strategies = ["undersample"]
        models = {"logistic_regression": models["logistic_regression"]}
        print("Quick mode: strategy='undersample', model='logistic_regression' only.")

    print(f"Training {len(strategies)} strategy(ies) x {len(models)} model(s)...")
    fitted_models = train_all_combinations(models, strategies, X_train, y_train)

    for (strategy, model_name), model in fitted_models.items():
        save_model(model, f"{strategy}_{model_name}", MODELS_DIR)
    save_model(scaler, "scaler", MODELS_DIR)

    comparison = build_comparison_table(fitted_models, X_test, y_test)
    print("\nModel comparison (sorted by AUPRC):")
    print(comparison.to_string(index=False))

    best_strategy, best_model_name = comparison.iloc[0][["strategy", "model"]]
    best_model = fitted_models[(best_strategy, best_model_name)]
    y_proba_best = best_model.predict_proba(X_test)[:, 1]

    best_info = {
        "strategy": best_strategy,
        "model": best_model_name,
        "metrics_at_default_threshold": comparison.iloc[0].drop(["strategy", "model"]).to_dict(),
    }
    try:
        threshold, precision_at, recall_at = find_threshold_for_recall(
            y_test, y_proba_best, target_recall=0.9
        )
        best_info["tuned_threshold_for_recall_0.9"] = {
            "threshold": threshold,
            "precision": precision_at,
            "recall": recall_at,
        }
    except ValueError as exc:
        print(f"Threshold tuning skipped: {exc}")

    with open(MODELS_DIR / "best_model_info.json", "w") as f:
        json.dump(best_info, f, indent=2, default=str)

    if not args.quick:
        plot_class_distribution(df, save_path=FIGURES_DIR / "class_distribution.png")
        plot_time_amount_distributions(df, save_path=FIGURES_DIR / "time_amount_distributions.png")
        plot_pr_curves_comparison(fitted_models, X_test, y_test, save_path=FIGURES_DIR / "pr_curves_comparison.png")

    print(f"\nBest combination: {best_strategy}/{best_model_name}")
    print(f"Artifacts saved to {MODELS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
