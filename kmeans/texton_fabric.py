"""
Texton-based fabric defect detection and recognition on AITEX.

Paper
-----
M. Behravan, F. Tajeripour, Z. Azimifar, R. Boostani (2011).
"Texton-Based Fabric Defect Detection and Recognition".
Iranian Journal of Electrical and Computer Engineering 10(2): 57-69.

Method in the paper (section II, III.B):
  * pass the image through the LM filter bank (48 filters, support 49);
  * training: for each training image (a 70x70 image with a 30x30 window
    at its centre) run k-means on the per-pixel filter-response vectors
    and keep 15 cluster centres ("textons"); for each texture class run
    k-means again on all textons of that class and keep 25; the union
    over classes is the texton dictionary;
  * a "model" is the histogram of nearest-texton labels of a window;
    every training window gives one model, labelled with its class
    (each defect type, non-defect, and border windows that are treated as
    non-defect);
  * test: cut the image into overlapping 30x30 detection windows, build
    each window's model and give it the class of the nearest training
    model under the chi-square distance (1-NN).

Adaptations for AITEX and for the requested metrics are marked "ADAPT".

Self-contained: needs only numpy, opencv-python-headless, scikit-learn, numba.

Usage:  python texton_fabric.py --data /path/to/aitex-dataset --out results_texton
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from numba import njit, prange
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 42
WIN, CTX, STEP = 30, 70, 15          # paper: 30x30 window inside a 70x70 image; overlapping windows
K_IMG, K_CLASS = 15, 25              # paper: 15 textons per image, 25 per class
cv2.setNumThreads(1)


# --------------------------------------------------------------------------
# AITEX loading and metrics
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


def best_f1_threshold(y, s) -> float:
    cand = np.unique(s)
    best, thr = -1, cand[0]
    for t in cand:
        f = f1_score(y, s >= t, zero_division=0)
        if f > best:
            best, thr = f, t
    return float(thr)


def all_metrics(y_img, s_img, thr, pix_y=None, pix_s=None) -> dict:
    pred = (np.asarray(s_img) >= thr).astype(int)
    out = {
        "accuracy": accuracy_score(y_img, pred),
        "precision": precision_score(y_img, pred, zero_division=0),
        "recall": recall_score(y_img, pred, zero_division=0),
        "f1": f1_score(y_img, pred, zero_division=0),
        "image_roc_auc": roc_auc_score(y_img, s_img),
        "image_pr_auc": average_precision_score(y_img, s_img),
        "threshold": thr,
        "confusion_matrix[tn,fp,fn,tp]": confusion_matrix(y_img, pred).ravel().tolist(),
    }
    if pix_y is not None:
        out["pixel_roc_auc"] = roc_auc_score(pix_y, pix_s)
    return out


# --------------------------------------------------------------------------
# Leung-Malik filter bank (48 filters, 49x49), as in Varma & Zisserman
# --------------------------------------------------------------------------
def _gauss1d(sigma, mean, x, order):
    x = x - mean
    g = np.exp(-x ** 2 / (2 * sigma ** 2)) / np.sqrt(2 * np.pi * sigma ** 2)
    if order == 1:
        g = -g * x / sigma ** 2
    elif order == 2:
        g = g * (x ** 2 - sigma ** 2) / sigma ** 4
    return g


def _norm(f):
    f = f - f.mean()
    return f / np.abs(f).sum()


def lm_bank(sup: int = 49) -> np.ndarray:
    h = (sup - 1) // 2
    xx, yy = np.meshgrid(np.arange(-h, h + 1), np.arange(h, -h - 1, -1))
    pts = np.stack([xx.ravel(), yy.ravel()])
    F = []
    for scale in np.sqrt(2) ** np.arange(1, 4):          # 3 scales
        for order in (1, 2):                              # edge, bar
            for o in range(6):                            # 6 orientations
                a = np.pi * o / 6
                rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ pts
                f = _gauss1d(3 * scale, 0, rot[0], 0) * _gauss1d(scale, 0, rot[1], order)
                F.append(_norm(f.reshape(sup, sup)))
    r2 = xx ** 2 + yy ** 2
    for s in np.sqrt(2) ** np.arange(1, 5):               # 4 Gaussians
        g = np.exp(-r2 / (2 * s ** 2))
        F.append(g / g.sum())
    for s in list(np.sqrt(2) ** np.arange(1, 5)) + list(3 * np.sqrt(2) ** np.arange(1, 5)):  # 8 LoG
        g = (r2 - 2 * s ** 2) / s ** 4 * np.exp(-r2 / (2 * s ** 2))
        F.append(_norm(g))
    return np.array(F, np.float32)


BANK = lm_bank()


def responses(img: np.ndarray) -> np.ndarray:
    """H x W x 48 filter responses. ADAPT: intensities are standardised
    per image (as Varma & Zisserman do) using on-fabric pixels only."""
    x = img.astype(np.float32)
    on = x < 250
    x = (x - x[on].mean()) / (x[on].std() + 1e-6)
    return np.stack([cv2.filter2D(x, -1, f, borderType=cv2.BORDER_REFLECT) for f in BANK], -1)


def on_fabric(img, y, x, size=WIN):
    return (img[y:y + size, x:x + size] >= 250).mean() <= 0.02


# --------------------------------------------------------------------------
# Pass 1: training windows
# --------------------------------------------------------------------------
def train_windows(args):
    """For one training image return its training windows: class label,
    15 textons (k-means on the 70x70 context) and the 30x30 responses."""
    path, code, fabric, mask_paths, seed = args
    img = read_gray(Path(path))
    H, W = img.shape
    rng = np.random.default_rng(seed)
    mask = np.zeros(img.shape, bool)
    for mp in mask_paths:
        mask |= cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
    if code != "000" and not mask.any():
        return []                                     # defective but no usable mask
    R = responses(img)
    ys = np.arange(0, H - WIN + 1, STEP)
    xs = np.arange(0, W - WIN + 1, STEP)
    cand = {"defect": [], "border": [], "normal": []}
    tot = mask.sum()
    pad = (CTX - WIN) // 2
    for y in ys:
        for x in xs:
            if not on_fabric(img, y, x):
                continue
            m = mask[y:y + WIN, x:x + WIN].sum()
            # ADAPT: window labels come from the AITEX masks. A window is a
            # defect window if the defect covers >=5% of it or it holds
            # at least half of a (small) defect; windows that only touch
            # the defect are "border" (paper: border class -> non-defect).
            if m >= 0.05 * WIN * WIN or (tot and m >= 0.5 * tot):
                cand["defect"].append((y, x))
            elif m > 0:
                cand["border"].append((y, x))
            elif not mask[max(0, y - pad):y + WIN + pad, max(0, x - pad):x + WIN + pad].any():
                cand["normal"].append((y, x))
    # ADAPT: number of windows sampled per image (the paper does not say)
    quota = {"defect": 20, "border": 6, "normal": 6 if code == "000" else 2}
    out = []
    for kind, lst in cand.items():
        if not lst:
            continue
        for j in rng.permutation(len(lst))[: quota[kind]]:
            y, x = lst[j]
            ctx = R[max(0, y - pad):y + WIN + pad, max(0, x - pad):x + WIN + pad].reshape(-1, R.shape[-1])
            tex = KMeans(K_IMG, n_init=1, max_iter=30, random_state=SEED).fit(ctx).cluster_centers_
            label = {"defect": code, "border": "border", "normal": "N" + fabric}[kind]
            out.append((label, tex.astype(np.float32),
                        R[y:y + WIN, x:x + WIN].reshape(-1, R.shape[-1]).astype(np.float16)))
    return out


def nearest(X, D):
    d = (X ** 2).sum(1, keepdims=True) - 2 * X @ D.T + (D ** 2).sum(1)[None]
    return d.argmin(1)


def build_model(windows):
    """Texton dictionary (25 per class, border windows excluded) and one
    histogram model per training window."""
    classes = sorted({w[0] for w in windows} - {"border"})
    D = []
    for c in classes:
        T = np.vstack([w[1] for w in windows if w[0] == c])
        k = min(K_CLASS, len(T))
        D.append(KMeans(k, n_init=3, random_state=SEED).fit(T).cluster_centers_)
    D = np.vstack(D).astype(np.float32)
    M = np.zeros((len(windows), len(D)), np.float32)
    for i, w in enumerate(windows):
        M[i] = np.bincount(nearest(w[2].astype(np.float32), D), minlength=len(D))
    M /= M.sum(1, keepdims=True)
    labels = [w[0] for w in windows]
    is_def = np.array([not (l == "border" or l.startswith("N")) for l in labels])
    return D, M, labels, is_def


# --------------------------------------------------------------------------
# Pass 2: score every detection window of an image
# --------------------------------------------------------------------------
@njit(parallel=True, fastmath=True, cache=True)
def chi2_nn(Hs, M, is_def):
    """For each window histogram: chi-square distance and index of the
    nearest non-defect model and of the nearest defect model."""
    n, m, b = Hs.shape[0], M.shape[0], Hs.shape[1]
    out = np.zeros((n, 4))
    for i in prange(n):
        bn, bd, jn, jd = 1e9, 1e9, -1, -1
        for j in range(m):
            s = 0.0
            for k in range(b):
                t = Hs[i, k] + M[j, k]
                if t > 0:
                    d = Hs[i, k] - M[j, k]
                    s += d * d / t
            if is_def[j]:
                if s < bd:
                    bd, jd = s, j
            elif s < bn:
                bn, jn = s, j
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = bn, bd, jn, jd
    return out


def score_image(args):
    path, D, M, is_def = args
    img = read_gray(Path(path))
    H, W = img.shape
    R = responses(img)
    lab = np.concatenate([nearest(R[y].reshape(-1, R.shape[-1]), D) for y in range(H)]).reshape(H, W)
    ch, cw = H // STEP, W // STEP                          # 15x15 cells
    cell = (np.arange(ch * STEP)[:, None] // STEP) * cw + np.arange(cw * STEP)[None] // STEP
    hist = np.bincount(cell.ravel() * len(D) + lab[:ch * STEP, :cw * STEP].ravel(),
                       minlength=ch * cw * len(D)).reshape(ch, cw, len(D)).astype(np.float32)
    wh = hist[:-1, :-1] + hist[1:, :-1] + hist[:-1, 1:] + hist[1:, 1:]   # 30x30 windows, step 15
    gh, gw = wh.shape[:2]
    wh = wh.reshape(gh * gw, -1) / (WIN * WIN)
    sat = (img[:ch * STEP, :cw * STEP] >= 250).reshape(ch, STEP, cw, STEP).sum((1, 3))
    valid = ((sat[:-1, :-1] + sat[1:, :-1] + sat[:-1, 1:] + sat[1:, 1:]) <= 0.02 * WIN * WIN).ravel()
    r = chi2_nn(wh, M, is_def)
    # ADAPT: the paper outputs only the 1-NN class. For ROC/PR curves the
    # window score is (distance to nearest non-defect model) - (distance to
    # nearest defect model); it is > 0 exactly when 1-NN says "defect".
    score = r[:, 0] - r[:, 1]
    score[~valid] = -np.inf
    return dict(score=score, nn_def=r[:, 3].astype(int), grid=(gh, gw), shape=(H, W))


def image_score(s, top):
    v = np.sort(s[np.isfinite(s)])
    return float(v[-top:].mean()) if len(v) else -1.0


def pixel_map(res):
    gh, gw = res["grid"]
    s = res["score"].reshape(gh, gw).copy()
    lo = s[np.isfinite(s)].min() if np.isfinite(s).any() else 0.0
    s[~np.isfinite(s)] = lo
    c = np.full((gh + 1, gw + 1), lo)                       # cell = max of the windows covering it
    for dy in (0, 1):
        for dx in (0, 1):
            c[dy:dy + gh, dx:dx + gw] = np.maximum(c[dy:dy + gh, dx:dx + gw], s)
    H, W = res["shape"]
    out = np.full((H, W), lo, np.float32)
    m = np.kron(c, np.ones((STEP, STEP), np.float32))
    out[:m.shape[0], :m.shape[1]] = m[:H, :W]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("results_texton"), type=Path)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    S = load_index(args.data)
    y = np.array([s.label for s in S])
    tr, te = train_test_split(np.arange(len(S)), test_size=0.2, random_state=SEED, stratify=y)
    print(f"{len(S)} images; train {len(tr)}, test {len(te)}", flush=True)

    with Pool(args.procs) as pool:
        jobs = [(str(S[i].path), S[i].defect_code, S[i].fabric, [str(p) for p in S[i].mask_paths], int(i))
                for i in tr]
        wins = dict(zip(tr, pool.map(train_windows, jobs, chunksize=4)))
        print("training windows:", Counter(w[0] for i in tr for w in wins[i]), flush=True)

        def fit_and_score(fit_idx, score_idx):
            D, M, labels, is_def = build_model([w for i in fit_idx for w in wins[i]])
            res = pool.map(score_image, [(str(S[i].path), D, M, is_def) for i in score_idx], chunksize=2)
            return dict(zip(score_idx, res)), labels, len(D)

        # out-of-fold scores of the training images: used for the image
        # score rule and the decision threshold (never the test images)
        oof = {}
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr]):
            oof.update(fit_and_score(tr[a], tr[b])[0])
            print("fold done", flush=True)
        test, labels, nD = fit_and_score(tr, te)

    cv = {t: roc_auc_score(y[tr], [image_score(oof[i]["score"], t) for i in tr]) for t in (1, 3, 5, 10)}
    top = max(cv, key=cv.get)
    print("train out-of-fold image ROC-AUC by top-k:", cv, "->", top)
    s_tr = np.array([image_score(oof[i]["score"], top) for i in tr])
    s_te = np.array([image_score(test[i]["score"], top) for i in te])

    out = {"dictionary_size": nD, "n_training_models": len(labels),
           "train_oof_image_roc_auc_by_topk": cv, "top_k": top}
    pix_y, pix_s = [], []
    for i in te:
        if S[i].label and not S[i].mask_paths:
            continue
        mk = read_mask(S[i], test[i]["shape"]) if S[i].label else np.zeros(test[i]["shape"], bool)
        pix_y.append(mk[::4, ::4].ravel()); pix_s.append(pixel_map(test[i])[::4, ::4].ravel())
    pix_y, pix_s = np.concatenate(pix_y), np.concatenate(pix_s)
    for name, thr in [("paper_rule_1nn_threshold_0", 0.0),
                      ("threshold_tuned_on_train", best_f1_threshold(y[tr], s_tr))]:
        out[name] = {"test": all_metrics(y[te], s_te, thr, pix_y, pix_s),
                     "train_out_of_fold": all_metrics(y[tr], s_tr, thr)}
        out[name]["test"]["pixel_pr_auc"] = average_precision_score(pix_y, pix_s)
    rng = np.random.default_rng(SEED); boots = []
    for _ in range(2000):
        j = rng.integers(0, len(te), len(te))
        if 0 < y[te][j].sum() < len(j):
            boots.append(roc_auc_score(y[te][j], s_te[j]))
    out["test_image_roc_auc_95ci"] = np.percentile(boots, [2.5, 97.5]).tolist()

    # defect type: class of the nearest defect model of the highest-scoring window
    def pred_type(res):
        s = res["score"]
        return labels[res["nn_def"][int(np.argmax(s))]]
    dte = [i for i in te if S[i].label]
    true = [S[i].defect_code for i in dte]
    pred = [pred_type(test[i]) for i in dte]
    tr_codes = [S[i].defect_code for i in tr if S[i].label]
    maj = Counter(tr_codes).most_common(1)[0][0]
    out["defect_type"] = {
        "n_test": len(dte), "accuracy": accuracy_score(true, pred),
        "macro_f1": f1_score(true, pred, average="macro", zero_division=0),
        "majority_baseline_accuracy": accuracy_score(true, [maj] * len(true)),
        "per_image": [{"image": S[i].path.name, "true": DEFECT_NAMES.get(t, t),
                       "pred": DEFECT_NAMES.get(p, p), "score": float(s_te[list(te).index(i)])}
                      for i, t, p in zip(dte, true, pred)]}
    per_type = {}
    for code in sorted(set(true)):
        sel = [j for j, i in enumerate(te) if S[i].defect_code in (code, "000")]
        per_type[DEFECT_NAMES.get(code, code)] = {
            "n": int(y[te][sel].sum()), "image_roc_auc": roc_auc_score(y[te][sel], s_te[sel])}
    out["test_per_defect_type"] = per_type
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    np.save(args.out / "test_image_scores.npy", s_te)
    for k in ("paper_rule_1nn_threshold_0", "threshold_tuned_on_train"):
        print(k, json.dumps({m: round(v, 4) if isinstance(v, float) else v for m, v in out[k]["test"].items()}))
    print("95% CI", out["test_image_roc_auc_95ci"])
    print("per type", json.dumps(per_type, default=float))
    print("type classification", {k: v for k, v in out["defect_type"].items() if k != "per_image"})


if __name__ == "__main__":
    main()
