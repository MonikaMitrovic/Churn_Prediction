# Churn Prediction Project

## Project Overview

The goal of this project is to predict customer churn and identify users who are at high risk of leaving the service. Customer churn represents a significant business cost, as losing existing customers is usually more expensive than retaining them. For this reason, the main focus of the project is to correctly identify churn customers while keeping a reasonable balance between false negatives and false positives.

The dataset used in this project (Telco Customer Churn) is imbalanced (about 27% churn), which makes it particularly suitable for practicing real-world binary classification problems and evaluating models using appropriate metrics beyond simple accuracy.

---

## Exploratory Data Analysis

The EDA answers a business question: *which customers leave, when do they leave, and where should a retention team act first?*

The data is split into an EDA set (80%) and a test set (20%) **before** the analysis, so the test set never influences any decision (no data leakage).

Key findings:
- **Contract type** is the strongest signal: month-to-month customers churn at ~43% versus ~3% on two-year contracts.
- **The first year is critical:** churn is ~52% in the first six months of tenure and ~10% after four years.
- **Fiber optic customers** account for a disproportionate share of departures (roughly two-thirds), especially when new and on month-to-month contracts.
- **Protective services** (Online Security, Tech Support) go with retention: churn is ~42% without them and ~14–15% with them. Streaming services show little relationship with churn.
- **Electronic check** is a specific risk indicator (~46% churn versus ~15–19% for other payment methods).
- **Gender and phone service** carry no useful signal.

These are associations, not proven causes, so any retention action should be tested experimentally before scaling.

---

## Models

The project has two modeling notebooks with different goals.

**`junior_modeling.ipynb`: model selection for production.** Seven models (Logistic Regression, Random Forest, SVC, XGBoost, LightGBM, CatBoost and Stacking) are compared against a baseline, using the same preprocessing pipeline and 5-fold cross-validation. The four best models (Stacking, CatBoost, Logistic Regression and XGBoost) are practically tied (ROC-AUC 0.844–0.849, while scores vary by about 0.014 between folds), so the simplest one is chosen: **Logistic Regression** with `class_weight="balanced"`. It trains in a fraction of a second, its coefficients are easy to explain, and it is less prone to overfitting. This is the model implemented in the `churn_prediction` package and the scripts.

**`churn_prediction_svc.ipynb`: an in-depth study of SVC.** SVC was chosen deliberately, to practice a complete, structured workflow on one model: preprocessing and feature engineering, hyperparameter tuning with cross-validation, probability calibration, and threshold optimization with a focus on recall and the F2-score.

---

## Results

The final model (Logistic Regression, threshold 0.5) on the held-out test set, 1,409 customers that were not used for any decision:

| Metric | Test |
|---|---|
| ROC-AUC | 0.842 |
| Recall | 0.783 |
| Precision | 0.504 |
| F1 | 0.614 |
| Accuracy | 0.738 |

The model catches 78% of the customers who leave (293 of 374). About one in two flagged customers actually churns, compared with roughly one in four when picking customers at random.

---

## Business Perspective

From a business point of view, the priority is customer retention. The model is designed to identify as many churn customers as possible, even if this leads to some false positives. Offering a retention incentive to a customer who would not churn is generally less costly than losing a customer who would.

Instead of using only a binary prediction, a more practical approach is to use churn probabilities as the final output. Customers can then be grouped based on their predicted risk, for example:
- **Low risk (< 0.3):** unlikely to churn, no action needed
- **Medium risk (0.3 – 0.6):** customer contact and satisfaction assessment
- **High risk (> 0.6):** proactive retention actions such as better offers or service upgrades

This probability-based strategy allows for more flexible and cost-effective decision-making.

**A note on the scores.** The model is trained with `class_weight="balanced"`, so it pays more attention to the customers who leave, but this also pushes its scores up: on the test set the average score is 0.42, while only 26.5% of the customers churn. The scores **rank** customers well, but they are not real probabilities. On the test set:

| Risk group | Customers | Actually churned |
|---|---|---|
| Low (< 0.3) | 601 | 4.5% |
| Medium (0.3 – 0.6) | 319 | 26% |
| High (> 0.6) | 489 | 54% |

If real probabilities are needed (for example, to compute the expected cost of losing a customer), the model has to be calibrated first, as shown in `churn_prediction_svc.ipynb`.

---

## Project Structure

```
├── config/model.toml           # model hyperparameters and decision threshold
├── data/
│   ├── 01_raw/                 # original dataset and new customers to score
│   ├── 03_processed/           # cleaned EDA (80%) and test (20%) sets
│   └── 04_predictions/         # generated predictions (not in git)
├── models/                     # trained model (not in git)
├── notebooks/                  # EDA and modeling experiments
├── scripts/                    # entry points: prepare_data, train, evaluate, predict
├── src/churn_prediction/       # reusable package code
│   ├── paths.py                # project paths
│   ├── config.py               # loads config/model.toml
│   ├── data.py                 # cleaning and EDA/test split
│   ├── features.py             # feature columns and preprocessing
│   ├── train.py                # model definition and training
│   ├── evaluate.py             # metrics
│   └── predict.py              # scoring new customers
├── tests/                      # pytest tests
├── pyproject.toml, uv.lock     # dependencies, managed with uv
└── utils.py                    # legacy helpers used by churn_prediction_svc.ipynb
```

---

## How to Run

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                 # create .venv and install dependencies
uv run python scripts/prepare_data.py   # raw CSV -> data/03_processed/
uv run python scripts/train.py          # train the model -> models/churn_logreg.joblib
uv run python scripts/evaluate.py       # metrics on the test set
uv run python scripts/predict.py        # score new customers -> data/04_predictions/
uv run pytest                           # run the tests
uv run jupyter lab                      # open the notebooks
```

Hyperparameters and the decision threshold are set in `config/model.toml`. To run an experiment, change them there and re-run the scripts; no code changes are needed.

`data/01_raw/new_customers.csv` simulates incoming customers: it contains the raw records of the test-set customers, without the `Churn` column. The output, `predictions.csv`, has one row per customer with `customerid`, `churn_probability` and `churn_flag`. `churn_probability` can be used for the risk groups described in Business Perspective (see the note there: it ranks customers well, but it is not a calibrated probability).
