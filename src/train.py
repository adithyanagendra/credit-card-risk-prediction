import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.config import DATA_PATH, FEATURES, MODEL_DIR, MODEL_FILENAME, RANDOM_STATE, REPORTS_DIR
from src.data import load_dataset
from src.evaluate import (
    best_f1_threshold,
    classification_metrics,
    permutation_importances,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall,
    plot_roc_curve,
)
from src.models import DEFAULT_MODEL, candidate_models
from src.preprocessing import build_pipeline

logger = logging.getLogger(__name__)

CV_FOLDS = 5
TEST_SIZE = 0.2
DEFAULT_THRESHOLD = 0.5


def cross_validate_models(
    X: pd.DataFrame, y: pd.Series, seed: int
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    folds = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed).split(X, y))
    summary, oof_proba = {}, {}
    for name, model in candidate_models(seed).items():
        proba = cross_val_predict(build_pipeline(model), X, y, cv=folds, method="predict_proba")[:, 1]
        auc = [roc_auc_score(y.iloc[val], proba[val]) for _, val in folds]
        f1 = [f1_score(y.iloc[val], proba[val] >= DEFAULT_THRESHOLD, zero_division=0) for _, val in folds]
        summary[name] = {
            "roc_auc_mean": round(float(np.mean(auc)), 4),
            "roc_auc_std": round(float(np.std(auc)), 4),
            "f1_mean": round(float(np.mean(f1)), 4),
            "f1_std": round(float(np.std(f1)), 4),
        }
        oof_proba[name] = proba
        logger.info(
            "%-24s ROC-AUC %.4f +/- %.4f  F1 %.4f +/- %.4f",
            name, np.mean(auc), np.std(auc), np.mean(f1), np.std(f1),
        )
    return summary, oof_proba


def select_model(X: pd.DataFrame, y: pd.Series, seed: int) -> tuple[str, float, dict[str, dict[str, float]]]:
    summary, oof_proba = cross_validate_models(X, y, seed)
    name = max(summary, key=lambda candidate: summary[candidate]["roc_auc_mean"])
    threshold, oof_f1 = best_f1_threshold(y, oof_proba[name])
    logger.info("Selected %s with threshold %.4f (out-of-fold F1 %.4f)", name, threshold, oof_f1)
    return name, threshold, summary


def save_figures(
    y_true: pd.Series, proba: np.ndarray, threshold: float, metrics: dict, importance: pd.DataFrame, out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_roc_curve(y_true, proba, out_dir / "roc_curve.png")
    plot_precision_recall(y_true, proba, threshold, out_dir / "precision_recall_curve.png")
    plot_confusion_matrix(metrics["confusion_matrix"], out_dir / "confusion_matrix.png")
    plot_feature_importance(importance, out_dir / "feature_importance.png")


def save_bundle(pipeline: Pipeline, threshold: float, metadata: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": pipeline, "threshold": threshold, "features": FEATURES, "metadata": metadata}
    joblib.dump(bundle, path, compress=3)


def train(
    data_path: Path,
    model_dir: Path = MODEL_DIR,
    reports_dir: Path = REPORTS_DIR,
    fast: bool = False,
    seed: int = RANDOM_STATE,
) -> dict:
    X, y = load_dataset(data_path)
    logger.info("Loaded %d applicants from %s (default rate %.1f%%)", len(X), data_path, 100 * y.mean())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed
    )

    if fast:
        name, threshold, cv_summary = DEFAULT_MODEL, DEFAULT_THRESHOLD, None
        logger.info("Fast mode: skipping cross-validation and training %s", name)
    else:
        name, threshold, cv_summary = select_model(X_train, y_train, seed)

    pipeline = build_pipeline(candidate_models(seed)[name]).fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = classification_metrics(y_test, proba, threshold)
    logger.info(
        "Test set: ROC-AUC %.4f  PR-AUC %.4f  precision %.4f  recall %.4f  F1 %.4f",
        test_metrics["roc_auc"], test_metrics["pr_auc"], test_metrics["precision"],
        test_metrics["recall"], test_metrics["f1"],
    )

    importance = permutation_importances(pipeline, X_test, y_test, seed)
    save_figures(y_test, proba, threshold, test_metrics, importance, reports_dir / "figures")

    threshold_source = "default" if fast else "max out-of-fold F1"
    metrics = {
        "model": name,
        "threshold": round(threshold, 4),
        "threshold_source": threshold_source,
        "data": {
            "rows": len(X),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "default_rate": round(float(y.mean()), 4),
        },
        "cross_validation": cv_summary,
        "test": test_metrics,
        "top_features": importance["mean"].head(10).round(4).to_dict(),
    }
    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    metadata = {
        "model": name,
        "threshold_source": threshold_source,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "train_rows": len(X_train),
        "test_metrics": test_metrics,
    }
    model_path = model_dir / MODEL_FILENAME
    save_bundle(pipeline, threshold, metadata, model_path)
    logger.info("Saved model to %s and metrics to %s", model_path, metrics_path)
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the credit card default risk model.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="dataset as CSV or the original XLS")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="where to save the model bundle")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="where to write metrics and figures")
    parser.add_argument(
        "--fast", action="store_true", help="skip cross-validation and train the default model with threshold 0.5"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.data.exists():
        raise SystemExit(f"Dataset not found at {args.data}. Run `python scripts/download_data.py` first.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train(args.data, args.model_dir, args.reports_dir, fast=args.fast)


if __name__ == "__main__":
    main()
