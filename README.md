# Credit Card Default Risk Prediction

A machine learning project that estimates how likely a credit card client is to default on next month's payment and turns that estimate into a risk band and a recommendation for credit decisions. It covers the whole workflow: data cleaning, feature engineering, model comparison with cross-validation, decision threshold tuning, evaluation, batch and single-applicant prediction, and a Flask web app with a JSON API.

## Problem

A card issuer has to decide which clients to approve, give a lower limit or review by hand. Defaults are the minority class (about 22% of clients in this dataset), so accuracy alone is misleading: predicting "no default" for everyone is already 78% accurate and useless. The project therefore focuses on ranking quality (ROC-AUC, PR-AUC) and on a decision threshold that balances precision and recall for the default class.

## Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) from the UCI Machine Learning Repository: 30,000 clients of a Taiwanese bank (April to September 2005) with 23 explanatory variables (credit limit, sex, education, marital status, age, and six months of repayment status, bill amounts and payment amounts) and a binary target, `default payment next month`. See [data/README.md](data/README.md) for the column reference.

## Approach

**Cleaning** (`src/data.py`)

- Loads the CSV written by the download script or the original `.xls` file, whose extra header row is skipped.
- Renames `PAY_0` to `PAY_1` so the six status columns line up with `BILL_AMT1-6` and `PAY_AMT1-6`, renames the target to `default` and drops `ID`.
- Folds undocumented category codes: `EDUCATION` 0, 5 and 6 into 4 (others) and `MARRIAGE` 0 into 3 (others).
- Validates required columns, numeric values, positive credit limits and a binary target.

**Feature engineering** (`src/features.py`)

- `utilisation`, `avg_utilisation`: latest and average bill amount relative to the credit limit.
- `repayment_ratio`, `avg_repayment_ratio`: share of a statement that was paid back, matching each payment with the previous month's statement it settles, capped at 1.
- `avg_delay`, `max_delay`, `months_delayed`: payment delay statistics over the six months.
- `bill_trend`: change in the bill amount between the oldest and latest statement relative to the limit.

**Preprocessing** (`src/preprocessing.py`)

One scikit-learn `Pipeline` runs the feature engineering, a `ColumnTransformer` (signed log transform and standard scaling for monetary columns, scaling for the other numeric columns, one-hot encoding for sex, education and marital status) and the classifier, so the saved model works directly on raw applicant columns.

**Models** (`src/models.py`, `src/train.py`)

- Logistic Regression, Random Forest and HistGradientBoosting, each with balanced class weights to handle the class imbalance.
- A stratified 80/20 train/test split, then stratified 5-fold cross-validation on the training set, reporting ROC-AUC and F1 for every model. The model with the highest mean ROC-AUC is refitted on the full training set.

**Decision threshold and risk bands**

- The decision threshold maximises F1 on the out-of-fold predictions of the selected model, so the test set is never used for tuning.
- Risk bands: **High** at or above the threshold (predicted default), **Medium** from half the threshold up to it, **Low** below that. Each band comes with a recommendation: approve, approve with a reduced limit or review, decline or refer.
- Class weighting shifts the scores upwards compared with the 22% base rate, so they are best read as risk scores rather than calibrated probabilities.

**Evaluation** (`src/evaluate.py`)

The final model is evaluated once on the held-out test set: ROC-AUC, PR-AUC, accuracy, precision, recall, F1 and the confusion matrix. Permutation importance (mean drop in ROC-AUC) is computed on the engineered feature set. Metrics are written to `reports/metrics.json` after training, together with the cross-validation summary, and figures to `reports/figures/`: ROC curve, precision-recall curve with the chosen threshold, confusion matrix and feature importance.

## Results

These numbers come from one training run on the full dataset (24,000 training rows, 6,000 held-out test rows, random seed 42, scikit-learn 1.10). Running `python -m src.train` again regenerates them in `reports/metrics.json`.

**Cross-validation** (5 folds on the training set)

| Model | ROC-AUC | F1 at 0.5 |
| --- | --- | --- |
| Logistic Regression | 0.767 ± 0.007 | 0.524 ± 0.010 |
| Random Forest | 0.785 ± 0.005 | 0.548 ± 0.005 |
| HistGradientBoosting | **0.786 ± 0.005** | 0.540 ± 0.009 |

HistGradientBoosting was selected, and the threshold that maximises F1 on its out-of-fold predictions is 0.555.

**Held-out test set** (6,000 clients)

| ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.783 | 0.561 | 0.785 | 0.512 | 0.580 | 0.544 |

The model flags 1,504 of the 6,000 test clients and catches 770 of the 1,327 who actually defaulted (58%); about half of the flagged clients go on to default. Predicting "no default" for everyone would already reach 77.9% accuracy, which is why the threshold and the evaluation focus on recall, precision and the ranking metrics.

The most recent repayment status (`PAY_1`) and the engineered average payment delay are by far the strongest signals, followed by credit utilisation and the latest bill amount.

<p>
  <img src="reports/figures/roc_curve.png" alt="ROC curve on the test set" width="49%">
  <img src="reports/figures/precision_recall_curve.png" alt="Precision-recall curve with the chosen threshold" width="49%">
</p>
<p>
  <img src="reports/figures/confusion_matrix.png" alt="Confusion matrix on the test set" width="49%">
  <img src="reports/figures/feature_importance.png" alt="Permutation feature importance" width="49%">
</p>

## Project structure

```
credit-card-risk-prediction/
├── app/
│   ├── __init__.py          # Flask app factory
│   ├── form.py              # form defaults and select options
│   ├── model_store.py       # lazy model loading
│   ├── routes.py            # web form, /api/predict, /health
│   ├── static/style.css
│   └── templates/index.html
├── data/
│   └── README.md            # dataset source and columns
├── examples/
│   └── applicant.json       # sample applicant for the CLI and API
├── models/                  # trained model bundle (git-ignored)
├── reports/                 # metrics.json and figures from the latest training run
├── scripts/
│   └── download_data.py
├── src/
│   ├── config.py            # paths and column groups
│   ├── data.py              # loading, cleaning and validation
│   ├── features.py          # engineered features
│   ├── preprocessing.py     # ColumnTransformer and pipeline
│   ├── models.py            # candidate classifiers
│   ├── evaluate.py          # metrics, threshold search and plots
│   ├── train.py             # training CLI
│   ├── validation.py        # checks for single-applicant input
│   └── predict.py           # prediction CLI and helpers
├── tests/
├── pyproject.toml           # pytest settings
└── requirements.txt
```

## Setup

Requires Python 3.10 or newer (developed and tested with Python 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Download the dataset into `data/raw/`:

```bash
python scripts/download_data.py
```

Train, compare the models and write the reports:

```bash
python -m src.train
```

| Option | Default | Description |
| --- | --- | --- |
| `--data` | `data/raw/credit_card_default.csv` | Dataset as CSV or the original XLS |
| `--model-dir` | `models` | Where the model bundle is saved |
| `--reports-dir` | `reports` | Where `metrics.json` and `figures/` are written |
| `--fast` | off | Skip cross-validation and train HistGradientBoosting with a 0.5 threshold |

Training saves `models/credit_risk_model.joblib`, a bundle holding the fitted pipeline, the decision threshold, the expected feature list and metadata (model name, training time, scikit-learn version and test metrics).

Score a file of applicants, which writes the input columns plus `default_probability`, `predicted_default` and `risk_band` to `reports/predictions.csv` (change it with `--output`):

```bash
python -m src.predict --input data/raw/credit_card_default.csv
```

Score a single applicant described in a JSON file:

```bash
python -m src.predict --applicant examples/applicant.json
```

Start the web app:

```bash
flask --app app run --port 5000
```

Then open http://127.0.0.1:5000. The app loads `models/credit_risk_model.joblib` by default; set the `MODEL_PATH` environment variable to use another bundle. Until a model has been trained, the page and the API explain how to create one instead of failing.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Applicant form showing the probability, risk band and recommendation |
| `POST` | `/api/predict` | Scores one applicant sent as JSON |
| `GET` | `/health` | Service status and whether a model is loaded |

The request body for `/api/predict` holds the 23 raw fields: `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_1` to `PAY_6`, `BILL_AMT1` to `BILL_AMT6` and `PAY_AMT1` to `PAY_AMT6`, as in [examples/applicant.json](examples/applicant.json).

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d @examples/applicant.json
```

The response contains `default_probability`, `predicted_default` (1 when the probability reaches the threshold), `risk_band` (`Low`, `Medium` or `High`), a short `recommendation` and the `threshold` used. Invalid input returns `400` with a list of the problems, and `503` means no model has been trained yet.

## Tests

```bash
pytest
```

The tests build a small synthetic dataset with the same schema as the UCI file, so they do not need the real data. They cover the cleaning rules, feature engineering, applicant input validation, end-to-end training (with cross-validation and in fast mode), prediction outputs and risk bands, and the Flask endpoints using a model trained in a temporary directory.

## Notes

- The data comes from one Taiwanese bank in 2005, so the model illustrates the method rather than a ready-to-use credit policy.
- Sex and marital status are kept to stay faithful to the benchmark dataset. A production credit model would normally exclude protected attributes like these or audit the model for fairness.
