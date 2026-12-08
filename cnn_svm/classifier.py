"""
Build the patch-level SVM and calculate binary-classification metrics.

The same metric helper is used for patch-level and image-level predictions.
ROC-AUC and average precision use continuous decision scores; the remaining
classification metrics use the supplied hard predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import PATCH_CLASS_WEIGHT, SVM_C, SVM_COEF0, SVM_DEGREE, SVM_GAMMA


def build_svm(*, patch_level: bool = False):
    """Create a standardized polynomial SVM pipeline.

    patch_level: enables the configured balanced class weights for patch training.
    The fitted classifier itself always operates on patch features.
    """
    return make_pipeline(
        StandardScaler(),
        SVC(
            kernel="poly",
            degree=SVM_DEGREE,
            C=SVM_C,
            gamma=SVM_GAMMA,
            coef0=SVM_COEF0,
            class_weight=PATCH_CLASS_WEIGHT if patch_level else None,
        ),
    )


def evaluate_binary(y_true, y_pred, scores) -> dict:
    """Calculate binary metrics in the project's established result schema.

    y_true and y_pred use 0/1 labels;
    scores contains continuous positive-class decision scores for ROC-AUC and average precision.
    Ranking metrics are returned as None when the supplied labels contain one class.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    scores = np.asarray(scores, dtype=float)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    result = {
        "n_samples": int(len(y_true)),
        "n_negative": int((y_true == 0).sum()),
        "n_positive": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }
    if np.unique(y_true).size == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["average_precision"] = float(average_precision_score(y_true, scores))
    else:
        result["roc_auc"] = None
        result["average_precision"] = None
    return result
