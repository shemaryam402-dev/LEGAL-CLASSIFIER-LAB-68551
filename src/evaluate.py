"""
evaluate.py
===========
Shared evaluation utilities: metrics computation and confusion-matrix
plotting. Used identically for every model/feature combination so results
are directly comparable.
"""

import time

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def time_fit(model, X_train, y_train):
    """Fit a model and return (fitted_model, training_time_seconds).

    Parameters
    ----------
    model : sklearn estimator
    X_train, y_train : training data

    Returns
    -------
    tuple[estimator, float]
    """
    start = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    return model, elapsed


def time_predict(model, X_test):
    """Predict and return (predictions, inference_time_seconds)."""
    start = time.perf_counter()
    preds = model.predict(X_test)
    elapsed = time.perf_counter() - start
    return preds, elapsed


def compute_metrics(y_true, y_pred) -> dict:
    """Compute accuracy, macro and weighted precision/recall/F1.

    Parameters
    ----------
    y_true, y_pred : array-like

    Returns
    -------
    dict
        Keys: accuracy, precision_macro, recall_macro, f1_macro,
        precision_weighted, recall_weighted, f1_weighted.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    """Plot and save a confusion matrix heatmap.

    Parameters
    ----------
    y_true, y_pred : array-like
    labels : list[str]
        Ordered class labels for the axes.
    title : str
        Plot title (and used to derive the figure).
    save_path : str
        File path (.png) to save the figure to.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm
