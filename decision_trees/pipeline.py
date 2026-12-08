"""
Supervised fabric defect detection with decision trees on the AITEX dataset
(after Hanmandlu et al., "Detection of Fabric Defects Using Fuzzy Decision
Tree", which classifies LBP, LDP, SIFT and SURF texture features).

Images are cut into square patches (tiles), each labelled defective/clean from
the ground-truth masks and described by a 59-bin LBP histogram. A decision tree
or random forest classifies each tile, and an image is flagged defective if at
least k of its tiles are flagged. Defect vs. no defect only.

Usage (from the repository root):
    python decision_trees/pipeline.py                            # one split, single tree
    python decision_trees/pipeline.py --model forest --k 2       # best model, one split
    python decision_trees/pipeline.py --model forest --k 2 --repeats 3   # 15 runs
    python decision_trees/pipeline.py --model forest --k 2 --lofo        # leave-one-fabric-out
    python decision_trees/pipeline.py --matching --k 1           # paper's matching-score trees
Other flags: --patch, --min-px, --max-depth, --seed, --fuzzy (see --help).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from fuzzy_tree import FuzzyTree

# LBP settings (paper, Section 3.1): 8 neighbours at radius 1. 'nri_uniform'
# gives 58 uniform patterns + 1 bin for all others = 59 features.
LBP_P, LBP_R = 8, 1
LBP_BINS = LBP_P * (LBP_P - 1) + 3  # 59

# Images with known problems in AITEX.
SKIP_IMAGES = {"0100_025_08"}  # no mask, and the only image of fabric 08


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def parse_name(stem):
    """'0044_019_04' -> (defect_code '019', fabric '04'). Code '000' = no defect."""
    _, defect_code, fabric = stem.split("_")[:3]
    return defect_code, fabric


def load_mask(mask_dir, stem, shape):
    """Binary mask for one defect image: OR of all its mask files.

    Masks are anti-aliased (grey edges) and some are stored with an alpha
    channel, so read as plain greyscale and threshold at 127.
    """
    mask = np.zeros(shape, dtype=bool)
    files = sorted(mask_dir.glob(f"{stem}_mask*.png"))  # _mask, _mask1, _mask2
    if not files:
        return None
    for f in files:
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        mask |= m > 127
    return mask


def load_dataset(data_dir):
    """Return a list of dicts, one per image:
    name, fabric, defect_code, is_defect, image (uint8 greyscale), mask (bool or None).
    """
    data_dir = Path(data_dir)
    records = []

    for f in sorted((data_dir / "Defect_images").glob("*.png")):
        if f.stem in SKIP_IMAGES:
            continue
        image = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        mask = load_mask(data_dir / "Mask_images", f.stem, image.shape)
        if mask is None:
            print(f"warning: no mask for {f.name}, skipping")
            continue
        code, fabric = parse_name(f.stem)
        records.append(dict(name=f.stem, fabric=fabric, defect_code=code,
                            is_defect=True, image=image, mask=mask))

    for f in sorted((data_dir / "NODefect_images").glob("*/*.png")):
        image = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        code, fabric = parse_name(f.stem)
        records.append(dict(name=f.stem, fabric=fabric, defect_code=code,
                            is_defect=False, image=image, mask=None))
    return records


# --------------------------------------------------------------------------
# 2. Patches and labels
# --------------------------------------------------------------------------
def compute_patches(image, size=256):
    """Cut an image (or mask) into size x size squares, left to right.

    Rows: the image is 256 tall, so a 256 patch uses all rows; smaller patches
    also tile vertically. Leftover pixels that don't fill a whole patch are
    dropped (e.g. the 3796-wide image gives 14 patches at size 256).
    Returns a list of (patch_index, x0, y0, patch).
    """
    h, w = image.shape[:2]
    patches = []
    idx = 0
    for y0 in range(0, h - size + 1, size):
        for x0 in range(0, w - size + 1, size):
            patches.append((idx, x0, y0, image[y0:y0 + size, x0:x0 + size]))
            idx += 1
    return patches


def label_patches(mask, size=256, min_px=1):
    """Cut the mask into the same squares as the photo and label each one.

    Returns (labels, defect_pixel_counts): label 1 if the square holds at
    least `min_px` defect pixels, else 0.
    """
    counts = np.array([int(p.sum()) for _, _, _, p in compute_patches(mask, size)])
    return (counts >= min_px).astype(int), counts


# --------------------------------------------------------------------------
# 3. Features
# --------------------------------------------------------------------------
def lbp_features(patch):
    """Equalise the patch, compute LBP codes, return the 59-bin normalised histogram."""
    eq = cv2.equalizeHist(patch)
    codes = local_binary_pattern(eq, LBP_P, LBP_R, method="nri_uniform")
    hist, _ = np.histogram(codes, bins=LBP_BINS, range=(0, LBP_BINS))
    return hist / hist.sum()


def build_dataset(records, size=256, min_px=1, features=lbp_features):
    """Loop over all images and patches. One row per patch.

    Returns X (n_patches x n_features), y (0/1), and a list of per-patch info
    dicts (image name, fabric, defect code, patch index, defect pixel count)
    used for splitting by image and tracing results back.
    """
    X, y, info = [], [], []
    for rec in records:
        patches = compute_patches(rec["image"], size)
        if rec["is_defect"]:
            labels, counts = label_patches(rec["mask"], size, min_px)
        else:
            labels = np.zeros(len(patches), dtype=int)
            counts = np.zeros(len(patches), dtype=int)

        for (idx, x0, y0, patch), label, count in zip(patches, labels, counts):
            X.append(features(patch))
            y.append(label)
            info.append(dict(image=rec["name"], fabric=rec["fabric"],
                             defect_code=rec["defect_code"], patch=idx,
                             x0=x0, y0=y0, defect_px=int(count)))
    return np.array(X), np.array(y), info


# --------------------------------------------------------------------------
# 4. Split by image
# --------------------------------------------------------------------------
def split_by_image(y, groups, n_splits=5, seed=0):
    """Hold out ~1/n_splits of the images as a test set.

    All patches of an image land on the same side (groups = image name), and
    defective patches are spread evenly between train and test.
    Returns (train_idx, test_idx) as patch indices.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return next(sgkf.split(np.zeros(len(y)), y, groups))


# --------------------------------------------------------------------------
# 5. Train and evaluate
# --------------------------------------------------------------------------
def fuzzy_weights(X, y):
    """Per-patch weights for a "fuzzy" tree, after Hanmandlu et al. (eq. 14).

    Every training patch gets a Gaussian membership in its own class:
    exp(-0.5 * mean squared z-score of its features about the class mean), so
    typical patches count more and outliers less. Splits are then scored with
    impurity over this membership mass instead of sample counts, which is the
    same as training with these weights. Class masses are balanced, replacing
    class_weight. The paper defines the membership on one matching score; the
    extension to many features is ours.
    """
    eta = np.zeros(len(y))
    for c in (0, 1):
        m = y == c
        mu, sd = X[m].mean(0), np.maximum(X[m].std(0), 1e-6)
        eta[m] = np.exp(-0.5 * (((X[m] - mu) / sd) ** 2).mean(1))
    w = eta.copy()
    for c in (0, 1):
        w[y == c] *= eta.sum() / (2 * eta[y == c].sum())
    return w * len(y) / w.sum()


def train(X, y, max_depth=5, seed=0, model="tree", fuzzy=False):
    """Plain CART tree, or a random forest (300 trees) with model='forest'.
    Defective patches are rare, so classes are balanced: with class_weight, or
    with membership weights when fuzzy=True."""
    w = fuzzy_weights(X, y) if fuzzy else None
    if model == "forest":
        rf = RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1,
                                    class_weight=None if fuzzy else "balanced_subsample",
                                    oob_score=True, random_state=seed)
        return rf.fit(X, y, sample_weight=w)
    tree = DecisionTreeClassifier(class_weight=None if fuzzy else "balanced",
                                  max_depth=max_depth, random_state=seed)
    return tree.fit(X, y, sample_weight=w)


def kth_highest(scores, k):
    """k-th highest value (k=1 is the max); the lowest if fewer than k values."""
    s = np.sort(scores)[::-1]
    return s[min(k, len(s)) - 1]


def pick_image_threshold(forest, y, groups, k=1):
    """Patch-score cutoff for the image rule "defective if at least k patches
    score >= cutoff", chosen on TRAIN data only using out-of-bag scores (each
    patch scored by trees that never saw it)."""
    oob = np.nan_to_num(forest.oob_decision_function_[:, 1])
    images = np.unique(groups)
    t = np.array([y[groups == g].max() for g in images])
    s = np.array([kth_highest(oob[groups == g], k) for g in images])
    return max(np.unique(s), key=lambda c: ((s >= c) == t).mean())


def evaluate(tree, X, y, groups, threshold=None, k=1):
    """Print patch-level and image-level results.

    Image level: an image is predicted defective if at least k of its patches are,
    and is truly defective if any of its patches is labelled defective.
    """
    score = tree.predict_proba(X)[:, 1]
    pred = tree.predict(X) if threshold is None else (score >= threshold).astype(int)

    print("\n== Patch level ==")
    print(f"patches: {len(y)}  defective: {int(y.sum())}")
    print(classification_report(y, pred, target_names=["clean", "defect"],
                                digits=3, zero_division=0))
    print("confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y, pred))
    print(f"PR-AUC (average precision): {average_precision_score(y, score):.3f}"
          f"   (chance = defect rate = {y.mean():.3f})")
    if 0 < y.sum() < len(y):
        print(f"ROC-AUC: {roc_auc_score(y, score):.3f}   (chance = 0.500; "
              f"inflated by the many clean patches, prefer PR-AUC)")

    groups = np.asarray(groups)
    images = np.unique(groups)
    img_true = np.array([y[groups == g].max() for g in images])
    img_pred = np.array([int(pred[groups == g].sum() >= k) for g in images])

    print(f"\n== Image level (defective if at least {k} patch(es) flagged) ==")
    print(f"images: {len(images)}  defective: {int(img_true.sum())}")
    print(classification_report(img_true, img_pred, target_names=["clean", "defect"],
                                digits=3, zero_division=0))
    majority = max(img_true.mean(), 1 - img_true.mean())
    print(f"accuracy to beat (always predict the majority class): {majority:.3f}")
    img_score = np.array([kth_highest(score[groups == g], k) for g in images])
    if 0 < img_true.sum() < len(img_true):
        print(f"image PR-AUC: {average_precision_score(img_true, img_score):.3f}"
              f"   (chance = defect rate = {img_true.mean():.3f})")
        print(f"image ROC-AUC: {roc_auc_score(img_true, img_score):.3f}   (chance = 0.500)")
    print("confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(img_true, img_pred))
    return pred, score


# --------------------------------------------------------------------------
# 6. Repeated / leave-one-fabric-out evaluation
# --------------------------------------------------------------------------
def image_scores(y, score, groups):
    """Per-image truth and max patch score."""
    images = np.unique(groups)
    t = np.array([y[groups == g].max() for g in images])
    s = np.array([score[groups == g].max() for g in images])
    return t, s


def cross_evaluate(X, y, groups, splits, max_depth=5, seed=0, model="tree", k=1,
                   fuzzy=False):
    """Train/test on each (train_idx, test_idx) and print mean +- std (over
    folds) of the image-level and patch-level metrics. The forest's cutoff is
    picked on each fold's training data only.

    "clean-patch AUROC" is a roll-bias check: each image is scored using only
    its defect-free patches. A model that finds defects should score near 0.5;
    a higher value means it separates defective from clean images by something
    other than the defects themselves (e.g. a different roll of fabric)."""
    rows = []
    for tr, te in splits:
        m = train(X[tr], y[tr], max_depth, seed, model, fuzzy)
        sc = m.predict_proba(X[te])[:, 1]
        t, _ = image_scores(y[te], sc, groups[te])
        if model == "forest":
            thr = pick_image_threshold(m, y[tr], groups[tr], k)
            flagged = sc >= thr
        else:
            flagged = m.predict(X[te]).astype(bool)
        p = np.array([flagged[groups[te] == g].sum() >= k for g in np.unique(groups[te])])
        img_score = np.array([kth_highest(sc[groups[te] == g], k)
                              for g in np.unique(groups[te])])
        clean = y[te] == 0
        clean_score = np.array([kth_highest(sc[(groups[te] == g) & clean], k)
                                for g in np.unique(groups[te])])
        rows.append([(p == t).mean(), max(t.mean(), 1 - t.mean()),
                     precision_score(t, p, zero_division=0),
                     recall_score(t, p, zero_division=0),
                     f1_score(t, p, zero_division=0),
                     average_precision_score(y[te], sc) if y[te].sum() else np.nan,
                     y[te].mean(),
                     average_precision_score(t, img_score), roc_auc_score(t, img_score),
                     t.mean(), roc_auc_score(t, clean_score)])
    rows = np.array(rows)
    r, sd = np.nanmean(rows, axis=0), np.nanstd(rows, axis=0, ddof=1)
    print(f"  folds: {len(rows)}   (mean +- std over folds)")
    print(f"  image accuracy      {r[0]:.3f} +- {sd[0]:.3f}   (always-majority baseline {r[1]:.3f})")
    print(f"  image precision     {r[2]:.3f} +- {sd[2]:.3f}")
    print(f"  image recall        {r[3]:.3f} +- {sd[3]:.3f}")
    print(f"  image F1            {r[4]:.3f} +- {sd[4]:.3f}")
    print(f"  image PR-AUC        {r[7]:.3f} +- {sd[7]:.3f}   (chance = defect rate {r[9]:.3f})")
    print(f"  image ROC-AUC       {r[8]:.3f} +- {sd[8]:.3f}   (chance = 0.500)")
    print(f"  clean-patch AUROC   {r[10]:.3f} +- {sd[10]:.3f}   (roll-bias check, 0.500 = none)")
    print(f"  patch PR-AUC        {r[5]:.3f} +- {sd[5]:.3f}   (chance = defect rate {r[6]:.3f})")


# --------------------------------------------------------------------------
# 7. Matching-score fuzzy tree (the setting of Hanmandlu et al., Section 4.2)
# --------------------------------------------------------------------------
def matching_scores(X, y, groups, fabric, tr, qry):
    """Matching score of every query tile: its average Euclidean distance to the
    defect-free TRAINING tiles of the same fabric (tiles of the query's own image
    are left out). Small = looks like clean fabric ("genuine"); large = does not
    ("imposter"). Scores are min-max normalised with the training range."""
    ref = tr[y[tr] == 0]
    out = np.zeros(len(qry))
    for f in np.unique(fabric[qry]):
        qi, ri = np.where(fabric[qry] == f)[0], ref[fabric[ref] == f]
        d = cdist(X[qry[qi]], X[ri])
        d[groups[qry[qi]][:, None] == groups[ri][None, :]] = np.nan
        out[qi] = np.nanmean(d, axis=1)
    return out


def matching_variants(max_depth=5, seed=0):
    """The paper's two memberships x two splitting criteria, and a crisp tree."""
    v = {"Crisp tree": lambda: DecisionTreeClassifier(
        class_weight="balanced", max_depth=max_depth, random_state=seed)}
    for mem in ("gaussian", "trapezoid"):
        for crit in ("gini", "entropy"):
            v[f"Fuzzy {mem}/{crit}"] = (lambda m=mem, c=crit: FuzzyTree(m, c))
    return v


def cross_evaluate_matching(X, y, groups, fabric, splits, k=1, max_depth=5, seed=0):
    """Same image metrics as cross_evaluate, for trees trained on matching scores."""
    variants = matching_variants(max_depth, seed)
    rows = {name: [] for name in variants}
    for tr, te in splits:
        s_tr = matching_scores(X, y, groups, fabric, tr, tr)
        s_te = matching_scores(X, y, groups, fabric, tr, te)
        lo, hi = s_tr.min(), s_tr.max()
        s_tr, s_te = [np.clip((s - lo) / (hi - lo), 0, 1).reshape(-1, 1) for s in (s_tr, s_te)]
        images = np.unique(groups[te])
        t = np.array([y[te][groups[te] == g].max() for g in images])
        for name, make in variants.items():
            m = make().fit(s_tr, y[tr])
            prob, flagged = m.predict_proba(s_te)[:, 1], m.predict(s_te).astype(bool)
            p = np.array([flagged[groups[te] == g].sum() >= k for g in images])
            img = np.array([kth_highest(prob[groups[te] == g], k) for g in images])
            rows[name].append([(p == t).mean(), precision_score(t, p, zero_division=0),
                               recall_score(t, p, zero_division=0),
                               f1_score(t, p, zero_division=0),
                               average_precision_score(t, img), roc_auc_score(t, img)])
    print(f"  {'model':22s}  acc    prec   recall F1     PR-AUC ROC-AUC   (mean over {len(splits)} folds)")
    for name, r in rows.items():
        r = np.array(r)
        m, sd = np.nanmean(r, axis=0), np.nanstd(r, axis=0, ddof=1)
        print(f"  {name:22s}  " + "  ".join(f"{x:.3f}" for x in m))
        print(f"  {'   (std over folds)':22s}  " + "  ".join(f"{x:.3f}" for x in sd))


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def training_pipeline(data_dir, size=256, min_px=1, max_depth=5, seed=0, model="tree",
                      repeats=0, lofo=False, k=1, fuzzy=False, matching=False):
    records = load_dataset(data_dir)
    print(f"loaded {len(records)} images "
          f"({sum(r['is_defect'] for r in records)} defect, "
          f"{sum(not r['is_defect'] for r in records)} clean)")

    X, y, info = build_dataset(records, size, min_px)
    groups = np.array([i["image"] for i in info])
    print(f"built {X.shape[0]} patches x {X.shape[1]} features, "
          f"{int(y.sum())} defective (patch {size}x{size}, min {min_px} defect px)")

    if matching:
        fabric = np.array([i["fabric"] for i in info])
        print(f"\n== Matching-score trees, {repeats or 3} x 5-fold, k={k} ==")
        splits = [sp for r in range(repeats or 3) for sp in StratifiedGroupKFold(
            5, shuffle=True, random_state=seed + r).split(X, y, groups)]
        cross_evaluate_matching(X, y, groups, fabric, splits, k, max_depth, seed)
        return None

    if repeats or lofo:
        if repeats:
            print(f"\n== {repeats} x 5-fold grouped by image ({model}) ==")
            splits = [sp for r in range(repeats) for sp in StratifiedGroupKFold(
                5, shuffle=True, random_state=seed + r).split(X, y, groups)]
            cross_evaluate(X, y, groups, splits, max_depth, seed, model, k, fuzzy)
        if lofo:
            print(f"\n== Leave-one-fabric-out ({model}) ==")
            fabric = np.array([i["fabric"] for i in info])
            splits = [(np.where(fabric != f)[0], np.where(fabric == f)[0])
                      for f in np.unique(fabric) if y[fabric == f].sum() > 0]
            cross_evaluate(X, y, groups, splits, max_depth, seed, model, k, fuzzy)
        return None

    train_idx, test_idx = split_by_image(y, groups, seed=seed)
    print(f"train: {len(np.unique(groups[train_idx]))} images / {len(train_idx)} patches, "
          f"test: {len(np.unique(groups[test_idx]))} images / {len(test_idx)} patches")

    tree = train(X[train_idx], y[train_idx], max_depth, seed, model, fuzzy)
    if model == "tree":
        print(f"tree depth {tree.get_depth()}, {tree.get_n_leaves()} leaves")
    thr = None
    if model == "forest":
        thr = pick_image_threshold(tree, y[train_idx], groups[train_idx], k)
        print(f"cutoff chosen on training data (OOB): {thr:.3f}")
    evaluate(tree, X[test_idx], y[test_idx], groups[test_idx], thr, k)
    return tree


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(root / "aitex-dataset"))
    ap.add_argument("--patch", type=int, default=256, help="patch size in pixels")
    ap.add_argument("--min-px", type=int, default=1,
                    help="defect pixels needed to label a patch defective")
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=["tree", "forest"], default="tree")
    ap.add_argument("--repeats", type=int, default=0,
                    help="average over N repeats of 5-fold grouped CV instead of one split")
    ap.add_argument("--lofo", action="store_true",
                    help="leave-one-fabric-out evaluation")
    ap.add_argument("--k", type=int, default=1,
                    help="flag an image as defective only if at least k patches are "
                         "flagged (default 1 = any patch; k=2 cuts false alarms)")
    ap.add_argument("--fuzzy", action="store_true",
                    help="train with fuzzy class-membership weights (after Hanmandlu et al.)")
    ap.add_argument("--matching", action="store_true",
                    help="trees on matching scores (Hanmandlu et al.) instead of LBP features")
    args = ap.parse_args()
    training_pipeline(args.data, args.patch, args.min_px, args.max_depth, args.seed,
                      args.model, args.repeats, args.lofo, args.k, args.fuzzy, args.matching)


if __name__ == "__main__":
    main()
