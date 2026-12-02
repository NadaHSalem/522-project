"""
Unsupervised patterned-fabric defect detection
(after Hamdi et al., "Unsupervised Patterned Fabric Defect Detection using
Texture Filtering and K-Means clustering").
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from statsmodels.nonparametric.smoothers_lowess import lowess

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def equalise(gray_u8):
    """Histogram equalisation; returns float image in [0, 1]."""
    return cv2.equalizeHist(gray_u8).astype(np.float64) / 255.0

def _period_from_profile(profile, frac=0.05):
    """Period of a 1-D profile: LOWESS-smooth, find peaks, take median spacing."""
    x = np.arange(len(profile))
    smooth = lowess(profile, x, frac=frac, return_sorted=False)
    peaks, _ = find_peaks(smooth)
    if len(peaks) >= 3:
        return int(round(np.median(np.diff(peaks)))), smooth, peaks
    # fallback: first autocorrelation peak
    p = profile - profile.mean()
    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    ac_peaks, _ = find_peaks(ac)
    if len(ac_peaks) == 0:
        raise RuntimeError("Could not estimate the pattern period; pass --period H W.")
    return int(ac_peaks[0]), smooth, peaks


def estimate_period(img, frac=0.05):
    """Return (period_rows, period_cols). R(k) averages along rows -> vertical period."""
    R = img.mean(axis=1)   # eq. (1): one value per row    -> block height
    C = img.mean(axis=0)   # eq. (2): one value per column -> block width
    ph, _, _ = _period_from_profile(R, frac)
    pw, _, _ = _period_from_profile(C, frac)
    return ph, pw

def std_filter(img, win=3):
    """Local standard deviation in a win x win window (eq. 3, N-1 normalisation)."""
    n = win * win
    m = uniform_filter(img, win, mode="reflect")
    m2 = uniform_filter(img * img, win, mode="reflect")
    var = np.maximum(m2 - m * m, 0) * n / (n - 1)
    return np.sqrt(var)

def texture_filter(img, std_win=3, median_win=3):
    f = std_filter(img, std_win)
    f8 = np.clip(f / max(f.max(), 1e-12) * 255, 0, 255).astype(np.uint8)
    f8 = cv2.medianBlur(f8, median_win)
    return f8.astype(np.float64) / 255.0

def classify_blocks(filtered, ph, pw, min_diff=1e-3):
    H, W = filtered.shape
    nr, nc = H // ph, W // pw
    if nr < 2 or nc < 2:
        raise RuntimeError(f"Period {ph}x{pw} is too large for a {H}x{W} image.")
    meds = np.empty((nr, nc))
    for i in range(nr):
        for j in range(nc):
            meds[i, j] = np.median(filtered[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw])
    M = meds.mean()                       # eq. (3)
    diff = (meds - M) ** 2                # eq. (4)

    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(diff.reshape(-1, 1))
    hi = int(np.argmax(km.cluster_centers_.ravel()))
    labels = (km.labels_ == hi).reshape(nr, nc)
    defective = labels & (diff > min_diff)   # guard against flagging clean images
    return defective, meds, diff


def draw_result(gray_u8, defective, ph, pw):
    vis = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    for i, j in zip(*np.nonzero(defective)):
        cv2.rectangle(vis, (j * pw, i * ph), ((j + 1) * pw, (i + 1) * ph), (255, 0, 0), 1)
    return vis


def detect(path, period=None, std_win=3, median_win=3, min_diff=1e-3, lowess_frac=0.05):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    eq = equalise(gray)
    ph, pw = period if period else estimate_period(eq, lowess_frac)
    filt = texture_filter(eq, std_win, median_win)
    defective, meds, diff = classify_blocks(filt, ph, pw, min_diff)
    return dict(gray=gray, filtered=filt, period=(ph, pw), defective=defective,
                meds=meds, diff=diff)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--period", nargs=2, type=int, metavar=("ROWS", "COLS"),
                    help="pattern period in pixels; skips automatic estimation")
    ap.add_argument("--std-win", type=int, default=3)
    ap.add_argument("--median-win", type=int, default=3, help="odd integer")
    ap.add_argument("--min-diff", type=float, default=1e-3,
                    help="absolute Diff threshold (paper: 1e-3)")
    ap.add_argument("--lowess-frac", type=float, default=0.05,
                    help="LOWESS smoothing span; raise for noisy profiles")
    args = ap.parse_args()

    src = Path(args.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    if not files:
        sys.exit("No images found.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for f in files:
        r = detect(f, tuple(args.period) if args.period else None,
                   args.std_win, args.median_win, args.min_diff, args.lowess_frac)
        ph, pw = r["period"]
        n_def, n_tot = int(r["defective"].sum()), r["defective"].size
        print(f"{f.name}: period {ph}x{pw}, {n_def}/{n_tot} blocks defective "
              f"-> {'DEFECTIVE' if n_def else 'defect-free'}")
        vis = draw_result(r["gray"], r["defective"], ph, pw)
        cv2.imwrite(str(out / f"{f.stem}_detected.png"), vis)
        cv2.imwrite(str(out / f"{f.stem}_filtered.png"), (r["filtered"] * 255).astype(np.uint8))


if __name__ == "__main__":
    main()