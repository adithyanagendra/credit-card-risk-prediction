import json

import joblib
import numpy as np
import pytest

from src.config import FEATURES, MODEL_FILENAME
from src.evaluate import best_f1_threshold, classification_metrics
from src.models import DEFAULT_MODEL, candidate_models
from src.train import main, train

FIGURES = ["roc_curve.png", "precision_recall_curve.png", "confusion_matrix.png", "feature_importance.png"]
TEST_METRICS = {"roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "confusion_matrix"}


def test_best_f1_threshold_picks_the_cut_with_highest_f1():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.6, 0.4, 0.7, 0.9])

    threshold, f1 = best_f1_threshold(y_true, proba)

    assert threshold == pytest.approx(0.4)
    assert f1 == pytest.approx(6 / 7)


def test_classification_metrics_at_threshold():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([0.2, 0.6, 0.4, 0.8])

    metrics = classification_metrics(y_true, proba, threshold=0.5)

    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["accuracy"] == metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.5
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]


def test_training_compares_models_and_saves_artifacts(tmp_path, data_csv):
    model_dir, reports_dir = tmp_path / "models", tmp_path / "reports"

    metrics = train(data_csv, model_dir, reports_dir)

    assert set(metrics["cross_validation"]) == set(candidate_models(seed=0))
    assert metrics["model"] in metrics["cross_validation"]
    assert metrics["threshold_source"] == "max out-of-fold F1"
    assert 0 < metrics["threshold"] < 1
    assert set(metrics["test"]) == TEST_METRICS
    assert metrics["test"]["roc_auc"] > 0.7
    assert json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8")) == metrics
    for figure in FIGURES:
        assert (reports_dir / "figures" / figure).stat().st_size > 0

    bundle = joblib.load(model_dir / MODEL_FILENAME)
    assert set(bundle) == {"pipeline", "threshold", "features", "metadata"}
    assert bundle["features"] == FEATURES
    assert bundle["threshold"] == pytest.approx(metrics["threshold"], abs=1e-4)
    assert bundle["metadata"]["model"] == metrics["model"]


def test_fast_mode_skips_cross_validation(tmp_path, data_csv):
    metrics = train(data_csv, tmp_path / "models", tmp_path / "reports", fast=True)

    assert metrics["cross_validation"] is None
    assert metrics["model"] == DEFAULT_MODEL
    assert metrics["threshold"] == 0.5
    assert (tmp_path / "models" / MODEL_FILENAME).exists()


def test_cli_reports_missing_dataset(tmp_path):
    with pytest.raises(SystemExit, match="download_data"):
        main(["--data", str(tmp_path / "missing.csv"), "--model-dir", str(tmp_path), "--fast"])
