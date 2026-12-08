import numpy as np
from classifier import build_svm, evaluate_binary
from main import summarize_folds


def test_metrics_and_model():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    score = np.array([-1.0, 0.2, 0.7, 1.1])
    metrics = evaluate_binary(y, pred, score)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["accuracy"] == 0.75
    assert "average_precision" in metrics
    assert build_svm(patch_level=True) is not None


def test_fold_summary_uses_nested_level_metrics():
    folds = {
        "00": {
            "status": "completed",
            "image_level": {"accuracy": 0.8, "balanced_accuracy": 0.7},
            "patch_level": {"accuracy": 0.9, "balanced_accuracy": 0.85},
        },
        "01": {
            "status": "completed",
            "image_level": {"accuracy": 0.6, "balanced_accuracy": 0.5},
            "patch_level": {"accuracy": 0.7, "balanced_accuracy": 0.65},
        },
    }
    s = summarize_folds(folds)
    assert s["image_level"]["accuracy"]["mean"] == 0.7
    assert s["patch_level"]["accuracy"]["mean"] == 0.8
