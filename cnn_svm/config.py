"""
Central configuration for the AITEX ResNet101--SVM experiments.

Dataset paths, patch-label rules, feature-cache settings, classifier parameters,
and evaluation settings are defined here so experiment runs use one consistent set of values.
Changing these constants can change model outputs.
"""

from __future__ import annotations
import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXPECTED_FABRIC_TYPES = tuple(f"{i:02d}" for i in range(7))


def _valid_root(path: Path) -> bool:
    """Return whether path contains all expected AITEX directories."""
    return all(
        (path / name).is_dir()
        for name in ("Defect_images", "NODefect_images", "Mask_images")
    )


def find_dataset_root() -> Path:
    """
    Resolve the dataset directory from the environment or project location.

    AITEX_DATASET_DIR takes precedence; otherwise parent directories are searched for an aitex-dataset folder.
    """
    configured = os.environ.get("AITEX_DATASET_DIR")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not _valid_root(path):
            raise FileNotFoundError(
                f"AITEX_DATASET_DIR must contain Defect_images, NODefect_images, and Mask_images: {path}"
            )
        return path
    for parent in (SCRIPT_DIR, *SCRIPT_DIR.parents):
        candidate = parent / "aitex-dataset"
        if _valid_root(candidate):
            return candidate
    return SCRIPT_DIR.parent / "aitex-dataset"


DATASET_ROOT = find_dataset_root()
DEFECT_DIR = DATASET_ROOT / "Defect_images"
NORMAL_DIR = DATASET_ROOT / "NODefect_images"
MASK_DIR = DATASET_ROOT / "Mask_images"
OUTPUT_DIR = SCRIPT_DIR / "outputs_updated"

TILE_SIZE = 256
TILE_STRIDE = 256
POOL_WINDOW = 3
MASK_PIXEL_THRESHOLD = 127
MIN_DEFECT_PIXELS_PER_PATCH = 4
AMBIGUOUS_MIN_PIXELS = 1
# Empty-mask defective images are excluded from both patch- and image-level evaluation.
EXCLUDE_EMPTY_MASK_IMAGES = True
CNN_BATCH_SIZE = 2

SVM_C = 1.0
SVM_DEGREE = 3
SVM_GAMMA = "scale"
SVM_COEF0 = 1.0
PATCH_CLASS_WEIGHT = "balanced"

TEST_SIZE = 0.20
RANDOM_STATE = 42
DEVICE = "auto"
NUM_WORKERS = 0

# New cache schema includes raw, mean-only, max-only, and combined representations.
CACHE_VERSION = 2
CACHE_NAME = "aitex_mpf_ablation_features_v2.npz"

# Image-level threshold is calibrated using OOF training-image scores only.
# Fold stratification uses the binary image label; source images remain grouped.
TARGET_IMAGE_FALSE_POSITIVE_RATE = 0.05
CALIBRATION_FOLDS = 5
REPEATED_CV_FOLDS = 5
REPEATED_CV_REPEATS = 2
