"""
Create AITEX tiles, apply optional MPF transforms, and assign patch labels.

Tiles are extracted horizontally using the configured size and stride.
Only complete tiles are retained. Partial tiles at the right image boundary are discarded.
Mask overlap determines each tile's clean, ambiguous, or defective label under the configured pixel-count rule.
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
    """Resize a floating-point image to (height, width) using bicubic interpolation."""
    h, w = shape
    image = Image.fromarray(np.asarray(array, dtype=np.float32), mode="F")
    return np.asarray(image.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)


def _pool_region(region: np.ndarray, mode: str) -> np.ndarray:
    """Apply block mean/max pooling, a 3x3 maximum filter, and resizing."""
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
    """
    Build the mean- and max-pooling preprocessing branches for one tile.

    Each tile is divided into a 3x3 grid. Pooling is applied within each region,
    the regions are reassembled, and each result is replicated across three channels for the pretrained CNN input.
    """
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
    """
    Return start positions for complete, non-overlapping horizontal tiles.

    Any incomplete trailing region is intentionally omitted.
    """
    if length < TILE_SIZE:
        return []
    return list(range(0, length - TILE_SIZE + 1, TILE_STRIDE))


def extract_tiles(image: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """
    Extract complete square tiles as (x, y, pixels) tuples.

    AITEX strips are tiled along their width, so each returned y-coordinate is zero.
    Images shorter than one tile are rejected.
    """
    gray = np.asarray(image)
    if gray.ndim == 3:
        gray = gray[:, :, 0]
    if gray.ndim != 2 or gray.shape[0] < TILE_SIZE:
        raise ValueError(
            f"Expected image at least {TILE_SIZE}px high, got {gray.shape}"
        )
    return [
        (x, 0, gray[:, x : x + TILE_SIZE].astype(np.uint8, copy=False))
        for x in tile_positions(gray.shape[1])
    ]


def label_tiles(
    mask: np.ndarray, positions: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Assign labels from the number of foreground mask pixels in each tile.

    Returns parallel arrays of labels and foreground-pixel counts.
    Labels are 0 for clean tiles, 1 for tiles meeting the configured defect-pixel minimum, and -1 for ambiguous tiles.
    Callers exclude label -1 from supervised patch training and patch-level metric calculations.
    """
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
