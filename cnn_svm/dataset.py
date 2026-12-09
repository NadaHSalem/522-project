"""
Read AITEX images, identify matching masks, and build image records.

Filename patterns distinguish defective images from normal images (defect code 000).
Multiple masks for one defective image are retained and combined when its ground-truth mask is requested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from config import (
    DEFECT_DIR,
    EXPECTED_FABRIC_TYPES,
    MASK_DIR,
    MASK_PIXEL_THRESHOLD,
    NORMAL_DIR,
)

DEFECT_RE = re.compile(r"^(?P<sample>\d{4})_(?P<defect>\d{3})_(?P<fabric>\d{2})$")
NORMAL_RE = re.compile(r"^(?P<sample>\d{4})_000_(?P<fabric>\d{2})$")


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    image_id: str
    label: int  # 0 = defect-free, 1 = defective
    fabric: str
    defect_code: str | None
    mask_paths: tuple[Path, ...]


def _read_gray(path: Path) -> np.ndarray:
    """Read an image as a two-dimensional grayscale array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def load_records() -> tuple[list[ImageRecord], list[dict]]:
    """
    Discover eligible images and return records plus exclusion reasons.

    Defective images without masks or with empty masks are excluded.
    Only the configured fabric identifiers are included.
    Normal images are searched recursively beneath their data directory.
    """
    records: list[ImageRecord] = []
    excluded: list[dict] = []

    if not DEFECT_DIR.is_dir() or not NORMAL_DIR.is_dir() or not MASK_DIR.is_dir():
        raise FileNotFoundError(
            "Dataset must contain Defect_images, NODefect_images, and Mask_images. "
            "Set AITEX_DATASET_DIR to the aitex-dataset folder."
        )

    for path in sorted(DEFECT_DIR.glob("*.png")):
        match = DEFECT_RE.fullmatch(path.stem)
        if not match:
            excluded.append(
                {"image": path.name, "reason": "unexpected defective-image filename"}
            )
            continue
        fabric = match.group("fabric")
        if fabric not in EXPECTED_FABRIC_TYPES:
            excluded.append(
                {"image": path.name, "reason": f"fabric {fabric} is outside 00-06"}
            )
            continue
        masks = tuple(sorted(MASK_DIR.glob(f"{path.stem}_mask*.png")))
        if not masks:
            excluded.append(
                {"image": path.name, "reason": "no ground-truth mask found"}
            )
            continue
        # Empty masks cannot support reliable defect-patch supervision. Exclude
        # the image consistently from both patch- and image-level evaluation.
        has_foreground = False
        for mask_path in masks:
            if np.any(_read_gray(mask_path) > MASK_PIXEL_THRESHOLD):
                has_foreground = True
                break
        if not has_foreground:
            excluded.append({"image": path.name, "reason": "empty ground-truth mask"})
            continue
        records.append(
            ImageRecord(path, path.stem, 1, fabric, match.group("defect"), masks)
        )

    # Normal images may be stored directly in NODefect_images or in subfolders.
    for path in sorted(NORMAL_DIR.rglob("*.png")):
        match = NORMAL_RE.fullmatch(path.stem)
        if not match:
            excluded.append(
                {
                    "image": str(path.relative_to(NORMAL_DIR)),
                    "reason": "unexpected normal-image filename",
                }
            )
            continue
        fabric = match.group("fabric")
        if fabric not in EXPECTED_FABRIC_TYPES:
            excluded.append(
                {"image": path.name, "reason": f"fabric {fabric} is outside 00-06"}
            )
            continue
        records.append(ImageRecord(path, path.stem, 0, fabric, None, ()))

    records.sort(key=lambda r: (r.image_id, str(r.path)))
    return records, excluded


def read_image(record: ImageRecord) -> np.ndarray:
    """Load the source image associated with an ImageRecord."""
    return _read_gray(record.path)


def read_combined_mask(record: ImageRecord) -> np.ndarray:
    """
    Combine all ground-truth masks associated with one image.

    Normal images receive an all-zero mask.
    Foreground pixels from every matching defective-image mask are combined with a logical OR.
    A shape mismatch raises an error rather than silently misaligning labels.
    """
    if record.label == 0:
        image = read_image(record)
        return np.zeros(image.shape, dtype=bool)
    image = read_image(record)
    combined = np.zeros(image.shape, dtype=bool)
    for path in record.mask_paths:
        mask = _read_gray(path) > MASK_PIXEL_THRESHOLD
        if mask.shape != combined.shape:
            raise ValueError(
                f"Mask/image shape mismatch for {record.image_id}: {mask.shape} vs {combined.shape}"
            )
        combined |= mask
    return combined
