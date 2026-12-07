"""
K-means fabric defect detection exactly as in

  F. G. Yasar Ciklacandir, S. Utku, H. Ozdemir (2020). "An Unsupervised
  System Locally Seeking Fabric Defects" (Kumaslarda Hatayi Yerel Olarak
  Arayan Denetimsiz Bir Sistem). Tekstil ve Muhendis 27(120): 252-259.
  doi:10.7216/1300759920202712005

evaluated on the AITEX dataset. Only the paper's GLCM pipeline is here:

  1. 256x256 grey-level image.
  2. Equal, non-overlapping blocks.
  3. Per block: GLCM contrast, correlation, energy, homogeneity.
  4. K-means, K=2, initial centres at the minimum and maximum feature
     values, Euclidean distance, stop when the centres no longer move.
  5. One cluster = defective blocks, the other = defect-free blocks.

The method is unsupervised and has no training phase, so there is no
train/test split: the method is run on every AITEX image and every image
is scored.

Things the paper does not state, and what is assumed here (ASSUMED):
  * GLCM settings. The paper used MATLAB, so MATLAB's graycomatrix /
    graycoprops definitions and default offset [0 1] are used, with 256
    grey levels (--levels).
  * Block size. The paper says "16 blocks of 32x32" and "64 blocks of
    16x16", which do not add up to 256x256. Default: 64 blocks per
    256x256 image (32x32 pixels), the layout the paper found best.
    --sensitivity also runs the other readings.
  * No feature scaling before k-means (none is mentioned).
  * Which cluster is "defective": the smaller one.

Things added because AITEX and the requested metrics need them (ADDED):
  * AITEX images are 256x4096, so each is cut into sixteen 256x256
    tiles and the paper's method is run on every tile separately.
  * Accuracy, recall, precision and F1 use the paper's own output, the
    cluster label of each block, with no threshold. They are reported per
    block (the paper's unit) and per image (an image is called defective
    if any of its blocks is in a defective cluster).
  * ROC-AUC and PR-AUC need a continuous score, which the paper does not
    have:
      tile score  = Euclidean distance between the two final centres;
      image score = the largest tile score;
      block score = tile score if the block is in the defective cluster,
                    otherwise 0.

Needs: numpy, opencv-python-headless, scikit-learn.
Usage: python ciklacandir_kmeans.py --data path/to/aitex-dataset --out results_ciklacandir
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

SEED = 42
TILE = 256


# --------------------------------------------------------------------------
# AITEX loading
# --------------------------------------------------------------------------
DEFECT_NAMES = {
    "002": "Broken end", "006": "Broken yarn", "010": "Broken pick",
    "016": "Weft curling", "019": "Fuzzyball", "022": "Cut selvage",
    "023": "Crease", "025": "Warp ball", "027": "Knots",
    "029": "Contamination", "030": "Nep", "036": "Weft crack",
}


NAME_RE = re.compile(r"^(\d{4})_(\d{2,3})_(\d{2})")   # one file is named 0018_00_01.png


@dataclass
class Sample:
    path: Path
    image_id: str
    defect_code: str          # "000" = defect-free
    fabric: str
    mask_paths: list = field(default_factory=list)

    @property
    def label(self) -> int:
        return int(self.defect_code != "000")


def load_index(root: Path) -> list[Sample]:
    """Find AITEX images anywhere under root. File names are
    nnnn_ddd_ff.png (image id, defect code, fabric code); masks are in a
    folder named like Mask_images as nnnn_ddd_ff_mask*.png."""
    masks: dict[str, list[Path]] = {}
    samples: list[Sample] = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in {".png", ".bmp", ".tif", ".tiff", ".jpg"}:
            continue
        m = NAME_RE.match(p.name)
        if not m:
            continue
        key = f"{m.group(1)}_{m.group(2).zfill(3)}_{m.group(3)}"
        if "mask" in p.stem.lower():
            masks.setdefault(key, []).append(p)
        else:
            samples.append(Sample(p, m.group(1), m.group(2).zfill(3), m.group(3)))
    for s in samples:
        s.mask_paths = masks.get(f"{s.image_id}_{s.defect_code}_{s.fabric}", [])
    return samples


def read_gray(p: Path) -> np.ndarray:
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(p)
    return img


def read_mask(s: Sample, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    for mp in s.mask_paths:
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if mk.shape != shape:
            mk = cv2.resize(mk, shape[::-1], interpolation=cv2.INTER_NEAREST)
        m |= mk > 127
    return m




# --------------------------------------------------------------------------
# Step 3: GLCM features per block (MATLAB graycomatrix/graycoprops)
# --------------------------------------------------------------------------
def glcm_features(img: np.ndarray, block: int, levels: int):
    """(n_blocks, 4) = contrast, correlation, energy, homogeneity for every
    block x block block of a grey image; offset [0 1] (right neighbour),
    non-symmetric, normalised GLCM. Computed from the pixel pairs directly,
    which is equivalent to building each block's levels x levels matrix."""
    H, W = img.shape
    gh, gw = H // block, W // block
    q = np.minimum((img[: gh * block, : gw * block].astype(np.int64) * levels) // 256, levels - 1)
    bid = (np.arange(gh * block)[:, None] // block) * gw + np.arange(gw * block)[None] // block
    a, b = q[:, :-1], q[:, 1:]
    same = bid[:, :-1] == bid[:, 1:]                 # pairs must stay inside one block
    a, b, blk = a[same], b[same], bid[:, :-1][same]
    nb = gh * gw
    n = np.bincount(blk, minlength=nb).astype(float)

    def mean(v):
        return np.bincount(blk, weights=v, minlength=nb) / n

    d = (a - b).astype(float)
    contrast = mean(d * d)
    homogeneity = mean(1.0 / (1.0 + np.abs(d)))
    mi, mj = mean(a), mean(b)
    si = np.sqrt(np.maximum(mean(a * a) - mi * mi, 0))
    sj = np.sqrt(np.maximum(mean(b * b) - mj * mj, 0))
    cov = mean(a * b) - mi * mj
    den = si * sj
    correlation = np.where(den > 1e-12, cov / np.maximum(den, 1e-12), 1.0)
    _, inv, cnt = np.unique(blk * levels * levels + a * levels + b, return_inverse=True, return_counts=True)
    key_blk = np.zeros(len(cnt), np.int64)
    key_blk[inv] = blk
    energy = np.bincount(key_blk, weights=(cnt / n[key_blk]) ** 2, minlength=nb)
    return np.stack([contrast, correlation, energy, homogeneity], 1), (gh, gw)


# --------------------------------------------------------------------------
# Step 4: the paper's k-means
# --------------------------------------------------------------------------
def kmeans_k2(X: np.ndarray, max_iter: int = 1000):
    C = np.stack([X.min(0), X.max(0)])               # initial centres: minimum and maximum
    lab = np.zeros(len(X), int)
    for _ in range(max_iter):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        new = np.stack([X[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(2)])
        if np.array_equal(new, C):                   # centres no longer move
            break
        C = new
    return lab, C


def run_image(img: np.ndarray, block: int, levels: int):
    """Paper's method on each 256x256 tile. Returns the block label map
    (True = defective cluster), block scores, the image score and the
    per-tile scores."""
    F, (gh, gw) = glcm_features(img, block, levels)
    F = F.reshape(gh, gw, 4)
    n = TILE // block
    labels = np.zeros((gh, gw), bool)
    scores = np.zeros((gh, gw))
    tile_scores = []
    for t in range(gw // n):
        sl = slice(t * n, (t + 1) * n)
        lab, C = kmeans_k2(F[:, sl].reshape(-1, 4))
        defect_k = np.bincount(lab, minlength=2).argmin()      # ASSUMED: smaller cluster
        if (lab == lab[0]).all():                              # one cluster only: nothing flagged
            gap, is_def = 0.0, np.zeros(len(lab), bool)
        else:
            gap, is_def = float(np.linalg.norm(C[0] - C[1])), lab == defect_k
        labels[:, sl] = is_def.reshape(gh, n)
        scores[:, sl] = (is_def * gap).reshape(gh, n)
        tile_scores.append(gap)
    return labels, scores, max(tile_scores), np.array(tile_scores)


def upsample(a, block, shape):
    out = np.zeros(shape, a.dtype)
    m = np.kron(a, np.ones((block, block), a.dtype))
    out[: m.shape[0], : m.shape[1]] = m[: shape[0], : shape[1]]
    return out


def tile_truth(mask, min_pixels=4):
    """A 256x256 tile is defective if its mask has at least 4 defect pixels."""
    n = mask.shape[1] // TILE
    return np.array([mask[:, t * TILE:(t + 1) * TILE].sum() >= min_pixels for t in range(n)])


def hard_metrics(truth, pred):
    return {"accuracy": accuracy_score(truth, pred),
            "recall": recall_score(truth, pred, zero_division=0),
            "precision": precision_score(truth, pred, zero_division=0),
            "f1": f1_score(truth, pred, zero_division=0),
            "confusion_matrix[tn,fp,fn,tp]": confusion_matrix(truth, pred, labels=[0, 1]).ravel().tolist()}


def evaluate(S, y, block, levels, stride=4):
    """Run the paper's method on every image and score it. No split: the
    method fits nothing, so every image is a test image."""
    img_score, img_pred = [], []
    py, ps, by, bp, ty, ts = [], [], [], [], [], []
    for s in S:
        img = read_gray(s.path)
        labels, scores, tscore, tiles = run_image(img, block, levels)
        img_score.append(tscore)
        img_pred.append(int(labels.any()))            # paper's output: image has a defective block
        if s.label and not s.mask_paths:
            continue                                  # defective image without a ground-truth mask
        mask = read_mask(s, img.shape) if s.label else np.zeros(img.shape, bool)
        py.append(mask[::stride, ::stride].ravel())
        ps.append(upsample(scores, block, img.shape)[::stride, ::stride].ravel())
        gh, gw = labels.shape
        by.append(mask[: gh * block, : gw * block].reshape(gh, block, gw, block).any((1, 3)).ravel())
        bp.append(labels.ravel())
        ty.append(tile_truth(mask)); ts.append(tiles)
    img_score = np.array(img_score)
    py, ps, by, bp, ty, ts = map(np.concatenate, (py, ps, by, bp, ty, ts))
    rng = np.random.default_rng(SEED); boots = []
    for _ in range(2000):
        j = rng.integers(0, len(y), len(y))
        boots.append(roc_auc_score(y[j], img_score[j]))
    return {
        "pixel_roc_auc": roc_auc_score(py, ps),
        "pixel_pr_auc": average_precision_score(py, ps),
        "image_roc_auc": roc_auc_score(y, img_score),
        "image_roc_auc_95ci": np.percentile(boots, [2.5, 97.5]).tolist(),
        "image_pr_auc": average_precision_score(y, img_score),
        "tile_roc_auc": roc_auc_score(ty, ts),
        "tile_pr_auc": average_precision_score(ty, ts),
        # the paper's own decision (cluster label), no threshold involved
        "block_level": hard_metrics(by, bp),
        "image_level": hard_metrics(y, np.array(img_pred)),
        "fraction_of_blocks_flagged": float(bp.mean()),
        "fraction_of_blocks_truly_defective": float(by.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("results_ciklacandir"), type=Path)
    ap.add_argument("--block", type=int, default=32,
                    help="block side in pixels (32 = 64 blocks per 256x256 image, the paper's best layout)")
    ap.add_argument("--levels", type=int, default=256, help="GLCM grey levels")
    ap.add_argument("--sensitivity", action="store_true",
                    help="also run the other block sizes / grey levels the paper leaves open")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    S = load_index(args.data)
    y = np.array([s.label for s in S])
    print(f"{len(S)} images: {y.sum()} defective, {(1 - y).sum()} defect-free (all are tested)")
    settings = [(args.block, args.levels)]
    if args.sensitivity:
        settings += [(b, l) for b in (16, 32, 64) for l in (8, 256) if (b, l) != settings[0]]
    out = {}
    for block, levels in settings:
        r = evaluate(S, y, block, levels)
        out[f"block{block}_levels{levels}"] = r
        b, i = r["block_level"], r["image_level"]
        print(f"block {block:2d} levels {levels:3d} | pixel ROC-AUC {r['pixel_roc_auc']:.3f} | image ROC-AUC "
              f"{r['image_roc_auc']:.3f} PR-AUC {r['image_pr_auc']:.3f} | tile ROC-AUC {r['tile_roc_auc']:.3f} | "
              f"block acc {b['accuracy']:.3f} rec {b['recall']:.3f} prec {b['precision']:.3f} f1 {b['f1']:.3f} | "
              f"image acc {i['accuracy']:.3f} rec {i['recall']:.3f} prec {i['precision']:.3f} f1 {i['f1']:.3f}",
              flush=True)
    out["headline_setting"] = f"block{args.block}_levels{args.levels}"
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
