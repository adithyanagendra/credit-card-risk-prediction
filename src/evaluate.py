from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

CLASS_NAMES = ["No default", "Default"]


def best_f1_threshold(y_true: pd.Series, proba: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def classification_metrics(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict:
    predicted = (proba >= threshold).astype(int)
    scores = {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
    }
    metrics = {name: round(float(value), 4) for name, value in scores.items()}
    metrics["confusion_matrix"] = confusion_matrix(y_true, predicted, labels=[0, 1]).tolist()
    return metrics


def permutation_importances(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int) -> pd.DataFrame:
    # Permuting the engineered frame ranks derived features alongside the raw inputs.
    engineer, model = pipeline[:1], pipeline[1:]
    engineered = engineer.transform(X)
    result = permutation_importance(model, engineered, y, scoring="roc_auc", n_repeats=5, random_state=seed)
    importance = pd.DataFrame(
        {"mean": result.importances_mean, "std": result.importances_std},
        index=engineered.columns,
    )
    return importance.sort_values("mean", ascending=False)


def _new_axes(width: float = 6, height: float = 5) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(width, height), layout="constrained")
    return figure, figure.subplots()


def plot_roc_curve(y_true: pd.Series, proba: np.ndarray, path: Path) -> None:
    figure, ax = _new_axes()
    RocCurveDisplay.from_predictions(y_true, proba, name="Test set", ax=ax, plot_chance_level=True)
    ax.set_title("ROC curve")
    figure.savefig(path, dpi=150)


def plot_precision_recall(y_true: pd.Series, proba: np.ndarray, threshold: float, path: Path) -> None:
    figure, ax = _new_axes()
    PrecisionRecallDisplay.from_predictions(y_true, proba, name="Test set", ax=ax, plot_chance_level=True)
    predicted = proba >= threshold
    ax.scatter(
        recall_score(y_true, predicted),
        precision_score(y_true, predicted, zero_division=0),
        color="tab:red",
        zorder=3,
        label=f"Threshold {threshold:.2f}",
    )
    ax.legend(loc="lower left")
    ax.set_title("Precision-recall curve")
    figure.savefig(path, dpi=150)


def plot_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    figure, ax = _new_axes(5, 4.5)
    display = ConfusionMatrixDisplay(np.asarray(matrix), display_labels=CLASS_NAMES)
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Confusion matrix")
    figure.savefig(path, dpi=150)


def plot_feature_importance(importance: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    top = importance.head(top_n).iloc[::-1]
    figure, ax = _new_axes(7, 6)
    ax.barh(top.index, top["mean"], xerr=top["std"], color="tab:blue")
    ax.set_xlabel("Mean decrease in ROC-AUC")
    ax.set_title("Permutation feature importance (test set)")
    figure.savefig(path, dpi=150)
