"""
Run the AITEX patch-based ResNet101-SVM experiments.

The workflow inventories eligible source images, extracts or loads fixed CNN features,
creates mask-derived patch labels, and evaluates image-level splits.
Optional runs include leave-one-fabric-type-out evaluation and repeated grouped cross-validation.
Results and run metadata retain the existing CSV and JSON formats in the configured output directory.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision

from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from classifier import build_svm, evaluate_binary
from config import (
    EXPECTED_FABRIC_TYPES,
    MASK_PIXEL_THRESHOLD,
    MIN_DEFECT_PIXELS_PER_PATCH,
    AMBIGUOUS_MIN_PIXELS,
    TARGET_IMAGE_FALSE_POSITIVE_RATE,
    CALIBRATION_FOLDS,
    REPEATED_CV_FOLDS,
    REPEATED_CV_REPEATS,
    OUTPUT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    EXCLUDE_EMPTY_MASK_IMAGES,
)
from dataset import load_records, read_combined_mask
from features import extract_features, VARIANTS
from preprocessing import label_tiles

METHOD = (
    "AITEX-adapted patch-based ResNet101 fc1000 feature extraction with polynomial SVM "
    "classification, optional MPF preprocessing ablations, and OOF-calibrated max-patch "
    "image-level decisions"
)


def save_json(path: Path, payload: dict):
    """Write a JSON result file with stable indentation and strict NaN checks."""
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def build_patch_targets(records, offsets, x_positions):
    """
    Create patch labels, patch metadata, and per-image validity flags.

    Defect masks are combined before tile labeling.
    Defective images without a tile meeting the positive-patch rule are marked invalid for patch-level raining/evaluation;
    their image-level records remain available.
    """
    labels, metadata, valid_image = [], [], np.ones(len(records), dtype=bool)
    for i, record in enumerate(records):
        start, end = int(offsets[i]), int(offsets[i + 1])
        xs = x_positions[start:end].tolist()
        if record.label:
            mask = read_combined_mask(record)
            tile_labels, pixel_counts = label_tiles(mask, xs)
            if not np.any(tile_labels == 1):
                valid_image[i] = False
        else:
            tile_labels = np.zeros(len(xs), dtype=np.int8)
            pixel_counts = np.zeros(len(xs), dtype=np.int64)
        labels.extend(tile_labels.tolist())
        for local, (x, count, label) in enumerate(zip(xs, pixel_counts, tile_labels)):
            metadata.append(
                {
                    "image_index": i,
                    "image_id": record.image_id,
                    "fabric": record.fabric,
                    "patch_index": local,
                    "x": int(x),
                    "y": 0,
                    "mask_pixels": int(count),
                    "patch_label": int(label),
                    "image_label": record.label,
                }
            )
    return np.asarray(labels, dtype=np.int8), pd.DataFrame(metadata), valid_image


def _image_score_frame(records, indices, patch_info, patch_scores):
    """Aggregate patch decision scores into one maximum score per image."""
    selected = set(map(int, indices))
    frame = patch_info[patch_info.image_index.isin(selected)].copy()
    frame["decision_score"] = patch_scores[frame.index.to_numpy()]
    rows = []
    for idx, g in frame.groupby("image_index", sort=True):
        rows.append(
            {
                "image_index": int(idx),
                "image_id": records[int(idx)].image_id,
                "fabric": records[int(idx)].fabric,
                "true_label": int(records[int(idx)].label),
                "decision_score": float(g.decision_score.max()),
                "total_patches": int(len(g)),
            }
        )
    return pd.DataFrame(rows).sort_values("image_index").reset_index(drop=True)


def _training_patch_rows(indices, records, patch_info, patch_labels, valid_image):
    """
    Select eligible training patches belonging to the requested images.

    Ambiguous patches are omitted, as are patches from defective images that contain no tile meeting the positive ground-truth patch rule.
    """
    image_set = set(map(int, indices))
    image_idx = patch_info.image_index.to_numpy()
    rows = np.isin(image_idx, list(image_set)) & (patch_labels >= 0)
    for i in indices:
        if records[int(i)].label == 1 and not valid_image[int(i)]:
            rows &= image_idx != int(i)
    return rows


def calibrate_image_threshold(
    records,
    train_indices,
    patch_features,
    patch_labels,
    patch_info,
    valid_image,
    random_state=RANDOM_STATE,
):
    """
    Calibrate the image threshold from out-of-fold normal-image scores.

    Each fold holds out complete source images, preventing patches from one image from appearing in both fold partitions.
    The threshold is the configured upper quantile of held-out defect-free image scores.
    """
    train_indices = np.asarray(train_indices, dtype=int)
    y = np.asarray([records[i].label for i in train_indices], dtype=int)
    # Stratify on the binary target only. Fabric/class strata can contain a
    # single image (e.g., rare defective fabrics), which makes 5-fold
    # stratification impossible. Grouping by source image still prevents
    # patches from the same image crossing folds.
    min_class_count = int(np.bincount(y, minlength=2).min())
    n_splits = min(CALIBRATION_FOLDS, min_class_count)
    if n_splits < 2:
        raise RuntimeError(
            "OOF threshold calibration requires at least two images in each class; "
            f"found class counts {np.bincount(y, minlength=2).tolist()}"
        )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    oof_scores = {}
    for fold, (tr_pos, va_pos) in enumerate(
        splitter.split(train_indices, y, groups=train_indices), 1
    ):
        tr_images, va_images = train_indices[tr_pos], train_indices[va_pos]
        tr_rows = _training_patch_rows(
            tr_images, records, patch_info, patch_labels, valid_image
        )
        if np.unique(patch_labels[tr_rows]).size < 2:
            continue
        model = build_svm(patch_level=True)
        model.fit(patch_features[tr_rows], patch_labels[tr_rows])
        va_rows = patch_info.image_index.isin(set(map(int, va_images))).to_numpy()
        scores = model.decision_function(patch_features[va_rows])
        local = patch_info.loc[va_rows].copy()
        local["score"] = scores
        for idx, g in local.groupby("image_index"):
            oof_scores[int(idx)] = float(g.score.max())
    normal_scores = np.asarray(
        [
            oof_scores[i]
            for i in train_indices
            if records[int(i)].label == 0 and int(i) in oof_scores
        ],
        dtype=float,
    )
    if normal_scores.size < 3:
        raise RuntimeError(
            "Insufficient out-of-fold normal-image scores to calibrate threshold"
        )
    q = 1.0 - TARGET_IMAGE_FALSE_POSITIVE_RATE
    threshold = float(np.quantile(normal_scores, q, method="higher"))
    return threshold, {
        "method": "out_of_fold_normal_image_quantile",
        "target_false_positive_rate": TARGET_IMAGE_FALSE_POSITIVE_RATE,
        "calibration_images": int(len(oof_scores)),
        "normal_images": int(normal_scores.size),
        "quantile": q,
        "threshold": threshold,
        "folds": n_splits,
        "random_state": random_state,
    }


def run_split(
    name,
    records,
    train_indices,
    test_indices,
    patch_features,
    patch_labels,
    patch_info,
    valid_image,
    out_dir,
):
    """
    Fit on training-image patches and evaluate held-out images and patches.

    The SVM is fitted only on eligible training patches.
    Its image-level threshold is calibrated from OOF training-image predictions,
    while test image scores use maximum-patch aggregation.
    Prediction CSV schemas remain unchanged.
    """
    train_rows = _training_patch_rows(
        train_indices, records, patch_info, patch_labels, valid_image
    )
    if np.unique(patch_labels[train_rows]).size < 2:
        raise RuntimeError(
            f"{name}: training patch labels contain fewer than two classes"
        )
    threshold, calibration = calibrate_image_threshold(
        records,
        train_indices,
        patch_features,
        patch_labels,
        patch_info,
        valid_image,
        random_state=RANDOM_STATE + len(test_indices),
    )
    model = build_svm(patch_level=True)
    model.fit(patch_features[train_rows], patch_labels[train_rows])
    test_rows = patch_info.image_index.isin(set(map(int, test_indices))).to_numpy()
    test_scores = model.decision_function(patch_features[test_rows])
    test_predictions = model.predict(patch_features[test_rows])
    all_scores = np.full(len(patch_info), np.nan, dtype=float)
    all_predictions = np.zeros(len(patch_info), dtype=np.int8)
    all_scores[test_rows] = test_scores
    all_predictions[test_rows] = test_predictions

    # Patch metrics: exclude ambiguous 1-3 pixel labels and empty-mask defect images.
    patch_eval = test_rows & (patch_labels >= 0)
    for i in test_indices:
        if records[int(i)].label == 1 and not valid_image[int(i)]:
            patch_eval &= patch_info.image_index.to_numpy() != int(i)
    patch_result = evaluate_binary(
        patch_labels[patch_eval], all_predictions[patch_eval], all_scores[patch_eval]
    )
    patch_result.update(
        {
            "experiment": name,
            "level": "patch",
            "patch_label_rule": f"0 pixels=clean; 1-{MIN_DEFECT_PIXELS_PER_PATCH-1}=ambiguous/excluded; >= {MIN_DEFECT_PIXELS_PER_PATCH}=defective",
            "ambiguous_patches_excluded": int(np.sum(test_rows & (patch_labels < 0))),
            "method": METHOD,
        }
    )
    patch_frame = patch_info.loc[patch_eval].copy()
    patch_frame["predicted_label"] = all_predictions[patch_eval]
    patch_frame["decision_score"] = all_scores[patch_eval]
    patch_frame.to_csv(out_dir / f"{name}_patch_predictions.csv", index=False)

    image_frame = _image_score_frame(records, test_indices, patch_info, all_scores)
    image_frame["predicted_label"] = (image_frame.decision_score >= threshold).astype(
        int
    )
    image_result = evaluate_binary(
        image_frame.true_label, image_frame.predicted_label, image_frame.decision_score
    )
    image_result.update(
        {
            "experiment": name,
            "level": "image",
            "aggregation": "maximum patch decision score",
            "decision_threshold": threshold,
            "threshold_calibration": calibration,
            "method": METHOD,
        }
    )
    image_frame.drop(columns=["image_index"]).to_csv(
        out_dir / f"{name}_image_predictions.csv", index=False
    )
    return {"patch_level": patch_result, "image_level": image_result}


def summarize_folds(folds):
    """Calculate mean and sample standard deviation across completed folds."""
    metrics = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "macro_f1",
        "roc_auc",
        "average_precision",
    )
    summary = {}
    for level in ("image_level", "patch_level"):
        summary[level] = {}
        completed = [v[level] for v in folds.values() if v.get("status") == "completed"]
        for metric in metrics:
            vals = [v[metric] for v in completed if v.get(metric) is not None]
            summary[level][metric] = {
                "mean": float(np.mean(vals)) if vals else None,
                "std": (
                    float(np.std(vals, ddof=1))
                    if len(vals) > 1
                    else (0.0 if vals else None)
                ),
                "folds": len(vals),
            }
    return summary


def run_repeated_grouped_cv(
    records, features, labels, patch_info, valid_image, out_dir, variant
):
    """
    Run repeated stratified cross-validation grouped by source image.

    Stratification uses the binary image label, and each source image remains fully within one fold.
    Each fold delegates fitting, OOF calibration, score aggregation, metric calculation, and prediction export to run_split.
    Failed folds are retained with their failure reasons.
    """
    indices = np.arange(len(records))
    y = np.asarray([records[i].label for i in indices], dtype=int)
    class_counts = np.bincount(y, minlength=2)
    n_splits = min(REPEATED_CV_FOLDS, int(class_counts.min()))
    if n_splits < 2:
        raise RuntimeError(
            "Repeated CV requires at least two images in each class; "
            f"found class counts {class_counts.tolist()}"
        )

    results = []
    for repeat in range(REPEATED_CV_REPEATS):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE + repeat
        )
        for fold, (tr, te) in enumerate(splitter.split(indices, y, groups=indices), 1):
            tag = f"RCV_{variant}_r{repeat+1}_f{fold}"
            try:
                result = run_split(
                    tag,
                    records,
                    tr,
                    te,
                    features,
                    labels,
                    patch_info,
                    valid_image,
                    out_dir,
                )
                results.append(
                    {
                        "repeat": repeat + 1,
                        "fold": fold,
                        "status": "completed",
                        **result,
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "repeat": repeat + 1,
                        "fold": fold,
                        "status": "failed",
                        "reason": str(exc),
                    }
                )
            status = results[-1]["status"]
            print(
                f"Completed {tag}"
                if status == "completed"
                else f"Failed {tag}: {results[-1].get('reason')}"
            )

    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "macro_f1",
        "roc_auc",
        "average_precision",
    )
    summary = {}
    for level in ("image_level", "patch_level"):
        summary[level] = {}
        completed = [r[level] for r in results if r.get("status") == "completed"]
        for metric in metric_names:
            values = [r[metric] for r in completed if r.get(metric) is not None]
            summary[level][metric] = {
                "mean": float(np.mean(values)) if values else None,
                "std": (
                    float(np.std(values, ddof=1))
                    if len(values) > 1
                    else (0.0 if values else None)
                ),
                "folds": len(values),
            }

    output = {
        "experiment": "repeated_stratified_grouped_cv",
        "variant": variant,
        "requested_folds": REPEATED_CV_FOLDS,
        "actual_folds_per_repeat": n_splits,
        "repeats": REPEATED_CV_REPEATS,
        "stratification": "binary image label; groups are source images",
        "folds": results,
        "summary": summary,
    }
    save_json(out_dir / "repeated_grouped_cv_metrics.json", output)
    return output


def main():
    """
    Parse run options and execute the requested AITEX experiments.

    The default run evaluates the combined mean/max feature variant.
    Optional flags enable the four-way ablation, skip leave-one-fabric-out evaluation,
    disable feature-cache loading, or run repeated grouped cross-validation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Recompute raw and MPF ResNet101 features",
    )
    parser.add_argument(
        "--skip-e2", action="store_true", help="Skip leave-one-fabric-out experiment"
    )
    parser.add_argument(
        "--run-ablation",
        action="store_true",
        help="Run raw, mean-only, max-only, and mean+max experiments",
    )
    parser.add_argument(
        "--repeated-cv",
        action="store_true",
        help="Run repeated grouped CV for raw and mean+max variants",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records, excluded = load_records()
    if not records:
        raise RuntimeError("No eligible AITEX images found")
    pd.DataFrame(excluded).to_csv(OUTPUT_DIR / "excluded_images.csv", index=False)
    pd.DataFrame(
        [
            {
                "image_id": r.image_id,
                "label": r.label,
                "fabric": r.fabric,
                "defect_code": r.defect_code,
                "mask_count": len(r.mask_paths),
            }
            for r in records
        ]
    ).to_csv(OUTPUT_DIR / "image_inventory.csv", index=False)
    print(
        f"Eligible images after empty-mask exclusion: {len(records)} | normal: {sum(r.label==0 for r in records)} | defective: {sum(r.label==1 for r in records)}"
    )
    feature_sets, offsets, x_positions = extract_features(
        records, OUTPUT_DIR, use_cache=not args.no_cache
    )
    patch_labels, patch_info, valid_image = build_patch_targets(
        records, offsets, x_positions
    )
    patch_info.to_csv(OUTPUT_DIR / "patch_ground_truth.csv", index=False)
    print(
        f"Tiles: {len(x_positions)} | positive tiles: {int((patch_labels==1).sum())} | ambiguous tiles: {int((patch_labels==-1).sum())}"
    )
    labels = np.asarray([r.label for r in records], dtype=int)
    tr, te = train_test_split(
        np.arange(len(records)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    variants = VARIANTS if args.run_ablation else ("mean_max",)
    all_results = {}
    for variant in variants:
        print(f"\n===== Variant: {variant} =====")
        variant_dir = OUTPUT_DIR / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        e1 = run_split(
            "E1",
            records,
            tr,
            te,
            feature_sets[variant],
            patch_labels,
            patch_info,
            valid_image,
            variant_dir,
        )
        save_json(variant_dir / "E1_metrics.json", e1)
        all_results.setdefault(variant, {})["E1"] = e1
        print("E1 image metrics:", json.dumps(e1["image_level"], indent=2))
        if not args.skip_e2:
            folds = {}
            for fabric in EXPECTED_FABRIC_TYPES:
                train = np.asarray(
                    [i for i, r in enumerate(records) if r.fabric != fabric], dtype=int
                )
                test = np.asarray(
                    [i for i, r in enumerate(records) if r.fabric == fabric], dtype=int
                )
                if len(test) == 0 or np.unique(labels[train]).size < 2:
                    folds[fabric] = {
                        "status": "skipped",
                        "reason": "empty test fold or one-class training labels",
                    }
                    continue
                try:
                    result = run_split(
                        f"E2_fabric_{fabric}",
                        records,
                        train,
                        test,
                        feature_sets[variant],
                        patch_labels,
                        patch_info,
                        valid_image,
                        variant_dir,
                    )
                    result["status"] = "completed"
                    result["test_images"] = int(len(test))
                    folds[fabric] = result
                    print(f"Completed E2 held-out fabric {fabric}")
                except Exception as exc:
                    folds[fabric] = {"status": "failed", "reason": str(exc)}
                    print(f"Failed E2 {fabric}: {exc}")
            e2 = {
                "experiment": "leave_one_fabric_type_out",
                "folds": folds,
                "mean_fold_metrics": summarize_folds(folds),
            }
            save_json(variant_dir / "E2_metrics.json", e2)
            all_results[variant]["E2"] = e2
    save_json(
        OUTPUT_DIR / "ablation_summary.json",
        {
            "variants": list(variants),
            "feature_layer": "ResNet101 fc1000",
            "classifier": "one polynomial SVM per variant",
            "label_protocol": {
                "mask_threshold": MASK_PIXEL_THRESHOLD,
                "positive_min_pixels": MIN_DEFECT_PIXELS_PER_PATCH,
                "ambiguous_pixels": [
                    AMBIGUOUS_MIN_PIXELS,
                    MIN_DEFECT_PIXELS_PER_PATCH - 1,
                ],
                "ambiguous_excluded": True,
                "empty_mask_images_excluded": EXCLUDE_EMPTY_MASK_IMAGES,
                "partial_edge_tiles": "dropped; no overlap",
            },
            "results": all_results,
        },
    )
    if args.repeated_cv:
        # Compare the selected raw baseline against the original combined MPF
        # representation under the same repeated grouped-CV protocol.
        for variant in ("raw", "mean_max"):
            variant_dir = OUTPUT_DIR / variant
            variant_dir.mkdir(parents=True, exist_ok=True)
            rcv = run_repeated_grouped_cv(
                records,
                feature_sets[variant],
                patch_labels,
                patch_info,
                valid_image,
                variant_dir,
                variant,
            )
            print(
                f"Repeated grouped CV ({variant}):",
                json.dumps(rcv["summary"]["image_level"], indent=2),
            )
    metadata = {
        "method": METHOD,
        "eligible_images": len(records),
        "normal_images": int(sum(labels == 0)),
        "defective_images": int(sum(labels == 1)),
        "patches": int(len(patch_labels)),
        "tile_size": 256,
        "tile_stride": 256,
        "partial_edge_tiles": "dropped",
        "patch_label_rule": "0 mask pixels=clean; 1-3=ambiguous/excluded; >=4=defective",
        "mask_pixel_threshold": MASK_PIXEL_THRESHOLD,
        "empty_mask_images_excluded": EXCLUDE_EMPTY_MASK_IMAGES,
        "image_aggregation": "maximum patch decision score",
        "threshold_calibration": "OOF normal-image score quantile",
        "target_image_false_positive_rate": TARGET_IMAGE_FALSE_POSITIVE_RATE,
        "calibration_folds_requested": CALIBRATION_FOLDS,
        "calibration_stratification": "binary image label; grouped by source image",
        "repeated_cv_folds_requested": REPEATED_CV_FOLDS,
        "repeated_cv_repeats": REPEATED_CV_REPEATS,
        "repeated_cv_stratification": "binary image label; grouped by source image",
        "e1_test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "features": {v: int(feature_sets[v].shape[1]) for v in VARIANTS},
        "svm": {
            "kernel": "polynomial",
            "degree": 3,
            "C": 1.0,
            "gamma": "scale",
            "coef0": 1.0,
            "class_weight": "balanced",
        },
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "sklearn": sklearn.__version__,
    }
    save_json(OUTPUT_DIR / "run_metadata.json", metadata)
    print(f"\nFinished. Updated results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
