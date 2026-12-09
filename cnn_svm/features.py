"""
Extract fixed ResNet101 fc1000 features for the AITEX tile variants.

The four representations are the unpooled tile, mean-pooled branch, max-pooled branch, and concatenated mean/max branch.
ResNet101 remains a frozen ImageNet-pretrained feature extractor. This module does not fine-tune it.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet101_Weights, resnet101
from torchvision.transforms import Normalize, ToTensor

from config import CACHE_NAME, CACHE_VERSION, CNN_BATCH_SIZE, DEVICE
from dataset import ImageRecord, read_image
from preprocessing import extract_tiles, mpf_preprocess_tile

VARIANTS = ("raw", "mean_only", "max_only", "mean_max")
FEATURE_DIM = 1000


def _device():
    """Resolve the configured CPU/CUDA device, validating explicit CUDA use."""
    if DEVICE == "cpu":
        return torch.device("cpu")
    if DEVICE == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fingerprint(records):
    """
    Create a cache key from model settings and source-image/mask metadata.

    File paths, sizes, modification times, pretrained weights,
    and the feature schema help prevent reuse of a cache built from different inputs/settings.
    """
    rows = []
    for r in records:
        st = r.path.stat()
        rows.append((str(r.path.resolve()), st.st_size, st.st_mtime_ns))
        for m in r.mask_paths:
            ms = m.stat()
            rows.append((str(m.resolve()), ms.st_size, ms.st_mtime_ns))
    payload = {
        "version": CACHE_VERSION,
        "weights": ResNet101_Weights.DEFAULT.name,
        "layer": "fc1000",
        "tile": 256,
        "stride": 256,
        "preprocess": "raw plus MPF mean/max branches",
        "records": rows,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _tensor(rgb, mean, std):
    """Convert an RGB tile to a tensor and apply ImageNet normalization."""
    return Normalize(mean=mean, std=std)(
        ToTensor()(Image.fromarray(rgb).convert("RGB"))
    )


def extract_features(
    records: list[ImageRecord], output_dir: Path, use_cache: bool = True
):
    """
    Extract or load patch embeddings for every configured feature variant.

    Records defines the image order, output_dir stores the compressed cache,
    use_cache controls whether a matching cache is loaded.

    Returns: a mapping of variant names to feature matrices,
    offsets delimiting each image's patches, and the horizontal tile positions.

    The combined mean/max representation concatenates two 1000-dimensional branch embeddings.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / CACHE_NAME
    fingerprint = _fingerprint(records)
    if use_cache and cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as d:
                if str(d["fingerprint"].item()) == fingerprint:
                    feats = {v: d[f"features_{v}"].astype(np.float32) for v in VARIANTS}
                    offsets = d["offsets"].astype(np.int64)
                    xs = d["x_positions"].astype(np.int32)
                    if offsets.shape == (len(records) + 1,) and offsets[-1] == len(xs):
                        print(f"Loaded ablation feature cache: {cache}")
                        return feats, offsets, xs
        except (OSError, ValueError, KeyError):
            pass
    device = _device()
    weights = ResNet101_Weights.DEFAULT
    model = resnet101(weights=weights).to(device).eval()
    mean, std = weights.transforms().mean, weights.transforms().std
    store = {v: [] for v in VARIANTS}
    all_x = []
    offsets = [0]
    with torch.inference_mode():
        for i, r in enumerate(records, 1):
            image = read_image(r)
            tiles = extract_tiles(image)
            inputs = {v: [] for v in VARIANTS}
            xs = []
            for x, _y, tile in tiles:
                mean_rgb, max_rgb = mpf_preprocess_tile(tile)
                raw_rgb = np.repeat(tile[..., None], 3, axis=2)
                inputs["raw"].append(_tensor(raw_rgb, mean, std))
                inputs["mean_only"].append(_tensor(mean_rgb, mean, std))
                inputs["max_only"].append(_tensor(max_rgb, mean, std))
                inputs["mean_max"].append(
                    None
                )  # combined from the two branch embeddings below
                xs.append(x)
            branch_outputs = {}
            for variant in ("raw", "mean_only", "max_only"):
                chunks = []
                for start in range(0, len(inputs[variant]), CNN_BATCH_SIZE):
                    batch = torch.stack(
                        inputs[variant][start : start + CNN_BATCH_SIZE]
                    ).to(device)
                    chunks.append(model(batch).cpu().numpy())
                branch_outputs[variant] = np.concatenate(chunks, axis=0).astype(
                    np.float32
                )
                store[variant].append(branch_outputs[variant])
            store["mean_max"].append(
                np.concatenate(
                    (branch_outputs["mean_only"], branch_outputs["max_only"]), axis=1
                )
            )
            all_x.extend(xs)
            offsets.append(offsets[-1] + len(xs))
            print(
                f"\rExtracting raw/mean/max ResNet101 features: {i}/{len(records)} images",
                end="",
                flush=True,
            )
    print()
    features = {
        v: np.concatenate(store[v], axis=0).astype(np.float32) for v in VARIANTS
    }
    for v, a in features.items():
        if not np.isfinite(a).all():
            raise RuntimeError(f"Non-finite features in {v}")
    np.savez_compressed(
        cache,
        **{f"features_{v}": a for v, a in features.items()},
        offsets=np.asarray(offsets, dtype=np.int64),
        x_positions=np.asarray(all_x, dtype=np.int32),
        fingerprint=np.asarray(fingerprint),
    )
    return (
        features,
        np.asarray(offsets, dtype=np.int64),
        np.asarray(all_x, dtype=np.int32),
    )
