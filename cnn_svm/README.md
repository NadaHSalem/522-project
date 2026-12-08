# AITEX Patch-Based ResNet101-SVM Evaluation

This code evaluates a patch-based ResNet101 feature extractor with an SVM on the AITEX fabric-defect dataset. 
It includes a raw-tile baseline and three MPF-inspired preprocessing ablations (mean-only, max-only, and mean+max).

Refer to https://www.sciencedirect.com/science/article/abs/pii/S0957417421002797?via%3Dihub
& https://github.com/mturkoglu23/Multiple-Pooling-and-Filter-Ensemble-based-on-Deep-Neural-Network

## Method

1. Load normal and defective AITEX images and their masks.
2. Exclude defective images whose available masks contain no foreground pixels (`>127`).
3. Divide each image into complete, non-overlapping 256 x 256 tiles. Incomplete trailing regions are dropped.
4. Label tiles using the binary defect mask:
   - 0 foreground pixels: clean;
   - 1–3 foreground pixels: ambiguous and excluded from patch-level fitting/evaluation;
   - at least 4 foreground pixels: defective.
5. Extract pretrained ResNet101 `fc1000` features (1,000 dimensions) for raw, mean-only and max-only tiles. The combined MPF representation concatenates mean and max features (2,000 dimensions).
6. Fit a standardized degree-3 polynomial SVM to patch features.
7. Aggregate patch decision scores to the image level using the maximum patch score. Calibrate the image threshold from out-of-fold normal training-image scores, targeting a 5% false-positive rate.

## Evaluation protocols

- **E1:** stratified 80/20 image-level train/test split (`random_state=42`).
- **E2:** leave-one-fabric-type-out evaluation over fabric types 00–06.
- **Repeated grouped CV:** repeated stratified 5-fold evaluation. Splits are made at the source-image level, so patches from one image cannot be divided between training and validation. Stratification uses the binary image label, **not the fabric-by-label combination**. This avoids impossible folds when a fabric/class combination has only one image. The number of folds is reduced automatically only if the overall minority class has fewer samples than the requested fold count.

Repeated grouped CV is run for both **raw** and **mean+max** so the selected raw baseline can be compared with the combined MPF representation under the same protocol.

## Requirements

Use Python 3.10+ (the code was developed and run by the project team in Python 3.14). Install the packages listed in `requirements.txt`. PyTorch and torchvision must be installed with compatible builds for your machine and CPU/GPU.

## Dataset location

The dataset folder must contain:

```text
aitex-dataset/
  Defect_images/
  NODefect_images/
  Mask_images/
```

Either place `aitex-dataset` beside the project folder (as detected by `config.py`) or set the environment variable `AITEX_DATASET_DIR` to its full path.

Windows PowerShell example:

```powershell
$env:AITEX_DATASET_DIR = "C:\path\to\aitex-dataset"
```

## Run

From the `Binary_Detection` directory:

```bash
pip install -r requirements.txt
python main.py --run-ablation --repeated-cv
```

This runs:
- E1 and E2 for raw, mean-only, max-only, and mean+max;
- repeated grouped CV for raw and mean+max.

Useful alternatives:

```bash
# Default combined mean+max E1/E2 run
python main.py

# Four-way ablation, E1/E2
python main.py --run-ablation

# Repeated grouped CV for raw and mean+max (also runs default E1/E2)
python main.py --repeated-cv

# Recompute all CNN features rather than loading a valid cache
python main.py --run-ablation --repeated-cv --no-cache

# Skip E2 when only checking the E1/ablation workflow
python main.py --run-ablation --skip-e2
```

The `--repeated-cv` option runs repeated CV for raw and mean+max even if `--run-ablation` is omitted. For a full final comparison, use `--run-ablation --repeated-cv`.

## Outputs

Results are written under `outputs_updated/`:
- `image_inventory.csv`, `excluded_images.csv`, and `patch_ground_truth.csv`;
- per-variant E1/E2 metric JSON files;
- image- and patch-level prediction CSV files;
- `repeated_grouped_cv_metrics.json` inside the `raw/` and `mean_max/` folders;
- `ablation_summary.json` and `run_metadata.json`.

The feature cache is stored in `outputs_updated/aitex_mpf_ablation_features_v2.npz`. Use `--no-cache` to rebuild it.

## Interpretation and reporting notes

- Image-level and patch-level results are different evaluation units; do not compare them directly.
- Patch accuracy can be inflated by the large number of clean patches. Emphasize balanced accuracy, recall, F1, ROC-AUC and average precision.
- Image ROC-AUC and average precision are threshold-independent. Precision, recall, F1 and confusion matrices depend on the calibrated threshold.
- E2 results should be summarized across held-out fabric folds. Scores from independently trained fold models should not be pooled into one ROC-AUC calculation.
- Repeated grouped CV is a supplementary stability estimate; E2 is the explicit test of generalization to unseen fabric types.
- The raw-tile configuration is the ResNet101-SVM baseline. Mean-only, max-only and mean+max are preprocessing ablations; do not describe the final raw model as the original MPF-DNN method.
- Report the empty-mask exclusion and patch-label rules exactly. Do not silently remove rare fabric types to address class-imbalance warnings.
