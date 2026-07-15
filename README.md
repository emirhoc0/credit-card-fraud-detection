# Credit Card Fraud Detection

A portfolio project I put together to get hands-on with severe class imbalance: an end-to-end fraud detection pipeline on the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Worldline / Université Libre de Bruxelles Machine Learning Group).

## Problem statement

The dataset has 284,807 European card transactions from September 2013, and only 492 of them (about 0.172%) are fraud. Features `V1`–`V28` are PCA-transformed for confidentiality, so `Time` (seconds since the first transaction) and `Amount` are really the only two columns you can reason about directly. The goal is to flag fraud (`Class = 1`) without burying analysts in false alarms — a pretty classic severe-imbalance setup, and one where plain accuracy is basically useless as a metric (more on that below).

## Dataset setup

1. Download the dataset from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Extract it and place `creditcard.csv` at:
   ```
   data/raw/creditcard.csv
   ```
   The file is intentionally not committed to git (see `.gitignore`) due to size and dataset redistribution terms.

## Project structure

```
CreditCardFraudDetection/
├── requirements.txt
├── run_pipeline.py                     # headless CLI: full pipeline, or --quick smoke run
├── fraud_detection_analysis.ipynb      # step-by-step notebook (the main narrative)
├── data/raw/                           # put creditcard.csv here (gitignored)
├── src/
│   ├── config.py                       # paths, random seed, column conventions
│   ├── data_loader.py                  # load + validate the raw CSV
│   ├── eda.py                          # class balance & Time/Amount distribution plots
│   ├── preprocessing.py                # stratified split + leakage-safe RobustScaler
│   ├── resampling.py                   # SMOTE / random under-sampling (train set only)
│   ├── modeling.py                     # Logistic Regression / Random Forest / XGBoost
│   └── evaluation.py                   # metrics, comparison table, plots, threshold tuning
├── models/                             # saved model artifacts (gitignored)
├── reports/figures/                    # saved plots (tracked, so results are viewable on GitHub)
└── tests/test_pipeline.py              # unit tests on synthetic data (no CSV required)
```

## Setup

```bash
brew install libomp   # required by xgboost's OpenMP runtime on macOS
cd CreditCardFraudDetection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python -m ipykernel install --user --name creditcard-fraud --display-name "Python (creditcard-fraud)"
```

Python 3.12 or 3.13 is recommended over the very latest Python release, to avoid landing on a version for which numpy/pandas/scikit-learn/xgboost don't yet publish prebuilt wheels.

**Troubleshooting:** on macOS, `import xgboost` fails with a `libomp`/`dyld` error unless the OpenMP runtime is installed via `brew install libomp` (PyPI's xgboost wheel does not bundle it on this platform).

## How to run

- **Notebook (recommended for the full walkthrough):**
  ```bash
  jupyter notebook fraud_detection_analysis.ipynb
  ```
- **Headless CLI:**
  ```bash
  python run_pipeline.py            # full 3-strategy x 3-model grid
  python run_pipeline.py --quick    # fast smoke test (one strategy, one model)
  ```
- **Unit tests** (synthetic data, no dataset required):
  ```bash
  pytest tests/ -q
  ```

## Methodology

1. **EDA** — quantify the class imbalance (~0.172% fraud) and look at how `Time`/`Amount` are distributed.
2. **Preprocessing** — stratified train/test split *before* scaling, then `RobustScaler` (median/IQR) fit on the training set only, applied to `Time`/`Amount`. I went with `RobustScaler` over `StandardScaler` because `Amount` has some heavy outliers; `V1`–`V28` are already PCA-scaled so I left those alone.
3. **Imbalance handling** — SMOTE (synthetic over-sampling) and random under-sampling, applied to the training set only, plus a no-resampling baseline so I'd have something to compare against.
4. **Modeling** — Logistic Regression as a baseline, then Random Forest and XGBoost. All three trained across all three resampling strategies (9 combinations total), fixed random seed throughout so results are reproducible.
5. **Evaluation** — Precision, Recall, F1, and AUPRC (average precision) as the metric I actually trust here, plus confusion matrices and precision-recall curves. ROC-AUC is in the table too but only for reference (see below for why).
6. **Threshold tuning** — the default 0.5 cutoff doesn't mean much for fraud detection, so the notebook tunes the best model's threshold to hit a target recall and shows what that costs in precision.

### Why AUPRC instead of ROC-AUC

ROC-AUC's false-positive-rate term is computed against the huge legitimate class, so it stays misleadingly high even for a fairly mediocre model — there are just so many true negatives that a chunk of false positives barely moves the number. AUPRC measures precision directly against recall instead, which is what actually matters once the positive class gets this rare (~0.17%).

### Threshold tuning as a business lever

In fraud detection a missed fraud (false negative) usually costs a lot more than a false alarm (which just means an analyst reviews a transaction, or a customer confirms one). So instead of settling for the default 0.5 threshold, `find_threshold_for_recall` in `src/evaluation.py` picks a threshold that hits a target recall (say, catching 90% of fraud) and reports what precision — and therefore what false-positive rate — you'd have to accept to get there.

## Key findings

These numbers are from running the full pipeline against the real dataset (284,807 transactions, 492 fraud, 20% stratified test split):

| Strategy    | Model               | Precision | Recall | F1     | AUPRC  | ROC-AUC |
|-------------|----------------------|-----------|--------|--------|--------|---------|
| none        | random_forest        | 0.9412    | 0.8163 | 0.8743 | **0.8734** | 0.9630  |
| smote       | random_forest        | 0.8454    | 0.8367 | 0.8410 | 0.8703 | 0.9733  |
| smote       | xgboost              | 0.6277    | 0.8776 | 0.7319 | 0.8615 | 0.9786  |
| none        | xgboost              | 0.9286    | 0.7959 | 0.8571 | 0.8443 | 0.9611  |
| none        | logistic_regression  | 0.8289    | 0.6429 | 0.7241 | 0.7388 | 0.9572  |
| smote       | logistic_regression  | 0.0589    | 0.9184 | 0.1106 | 0.7251 | 0.9712  |
| undersample | random_forest        | 0.0403    | 0.9184 | 0.0772 | 0.6956 | 0.9778  |
| undersample | logistic_regression  | 0.0384    | 0.9184 | 0.0737 | 0.6933 | 0.9761  |
| undersample | xgboost              | 0.0341    | 0.9184 | 0.0658 | 0.6554 | 0.9746  |

The winner by AUPRC ended up being the simplest combination: no resampling at all, just Random Forest, with precision 0.94 / recall 0.82 / F1 0.87 at the default threshold. Honestly I expected SMOTE or XGBoost to come out on top, so this was a bit of a surprise. Pushing the decision threshold down to 0.04 (instead of the default 0.5) gets recall up to 0.91, but precision drops to 0.46 — meaning roughly half of what gets flagged is actually a false alarm. That's the kind of tradeoff a real fraud team would have to negotiate against how much manual review capacity they actually have.

The more interesting result, to me, is how badly undersampling did across the board. With only 394 fraud rows out of 227,845 training rows, balancing classes by undersampling means throwing away almost everything else — you're left with well under 1,000 rows to train on. Every model trained that way collapsed to 4-6% precision, even though recall looked great. It learned to flag way too much once tested against the real, imbalanced test set. SMOTE (which adds synthetic fraud examples instead of deleting legitimate ones) and just training on the full data with no resampling both held up much better. Basically: "add an imbalance technique" isn't automatically the right move — it really depends on whether you can afford to lose that much data.

## Limitations & future work

A few things worth flagging:

- `V1`–`V28` are anonymized PCA components, so I can't point to individual feature importance in a way that would mean anything to a non-technical stakeholder.
- The dataset only covers a two-day window from one processor, so anything seasonal or time-of-year related in fraud patterns just isn't in here.

If I keep working on this, the next things I'd try are cost-sensitive learning (assigning an actual dollar cost to false negatives vs. false positives instead of picking an arbitrary recall target), probability calibration (`CalibratedClassifierCV`), and maybe layering in an unsupervised angle like isolation forests or autoencoders as a second signal.

## Acknowledgments

Dataset collected and analyzed during a research collaboration between Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB), made publicly available on Kaggle.
