"""
Non-overlapping AITEX tiles and MPF preprocessing / mask labeling.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

from config import (
    AMBIGUOUS_MIN_PIXELS,
    MIN_DEFECT_PIXELS_PER_PATCH,
    POOL_WINDOW,
    TILE_SIZE,
    TILE_STRIDE,
)


def _resize_float(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    image = Image.fromarray(np.asarray(array, dtype=np.float32), mode="F")
    return np.asarray(image.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)


def _pool_region(region: np.ndarray, mode: str) -> np.ndarray:
    h, w = region.shape
    uh, uw = (h // POOL_WINDOW) * POOL_WINDOW, (w // POOL_WINDOW) * POOL_WINDOW
    source = region[:uh, :uw]
    blocks = source.reshape(
        uh // POOL_WINDOW, POOL_WINDOW, uw // POOL_WINDOW, POOL_WINDOW
    )
    if mode == "mean":
        pooled = blocks.astype(np.float32).mean(axis=(1, 3))
    elif mode == "max":
        pooled = blocks.max(axis=(1, 3)).astype(np.float32)
    else:
        raise ValueError(f"Unsupported pooling mode: {mode}")
    filtered = maximum_filter(pooled, size=3, mode="constant", cval=0)
    return _resize_float(filtered, (h, w))


def mpf_preprocess_tile(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean- and max-branch RGB images for one square tile."""
    gray = np.asarray(tile)
    if gray.ndim == 3:
        gray = gray[:, :, 0]
    if gray.shape != (TILE_SIZE, TILE_SIZE):
        raise ValueError(f"Expected {(TILE_SIZE, TILE_SIZE)}, got {gray.shape}")
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    mean_image, max_image = np.zeros_like(gray, dtype=np.float32), np.zeros_like(
        gray, dtype=np.float32
    )
    y_edges, x_edges = np.linspace(0, TILE_SIZE, 4, dtype=int), np.linspace(
        0, TILE_SIZE, 4, dtype=int
    )
    for row in range(3):
        for col in range(3):
            y0, y1, x0, x1 = (
                y_edges[row],
                y_edges[row + 1],
                x_edges[col],
                x_edges[col + 1],
            )
            region = gray[y0:y1, x0:x1]
            mean_image[y0:y1, x0:x1] = _pool_region(region, "mean")
            max_image[y0:y1, x0:x1] = _pool_region(region, "max")
    mean_u8 = np.clip(np.rint(mean_image), 0, 255).astype(np.uint8)
    max_u8 = np.clip(np.rint(max_image), 0, 255).astype(np.uint8)
    return np.repeat(mean_u8[..., None], 3, axis=2), np.repeat(
        max_u8[..., None], 3, axis=2
    )


def tile_positions(length: int) -> list[int]:
    """Use complete, non-overlapping tiles only; discard a partial trailing tile."""
    if length < TILE_SIZE:
        return []
    return list(range(0, length - TILE_SIZE + 1, TILE_STRIDE))


def extract_tiles(image: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    gray = np.asarray(image)
    if gray.ndim == 3:
        gray = gray[:, :, 0]
    if gray.ndim != 2 or gray.shape[0] < TILE_SIZE:
        raise ValueError(
            f"Expected image at least {TILE_SIZE}px high; got {gray.shape}"
        )
    return [
        (x, 0, gray[:, x : x + TILE_SIZE].astype(np.uint8, copy=False))
        for x in tile_positions(gray.shape[1])
    ]


def label_tiles(
    mask: np.ndarray, positions: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return 1=defect (>=4 pixels), 0=clean (0 pixels), -1=ambiguous (1-3)."""
    labels, counts = [], []
    for x in positions:
        count = int(np.count_nonzero(np.asarray(mask)[:, x : x + TILE_SIZE]))
        counts.append(count)
        if count >= MIN_DEFECT_PIXELS_PER_PATCH:
            labels.append(1)
        elif count < AMBIGUOUS_MIN_PIXELS:
            labels.append(0)
        else:
            labels.append(-1)
    return np.asarray(labels, dtype=np.int8), np.asarray(counts, dtype=np.int64)
