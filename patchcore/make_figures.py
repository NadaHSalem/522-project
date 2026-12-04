"""Paper figures for the PatchCore results, drawn from a variants.py tile_scores.csv.

  fig_roc.pdf      tile-level ROC curves, standard vs in-domain bank, with the calibrated
                   operating point marked
  fig_scores.pdf   score distributions of three kinds of tile, one panel per bank (roll bias)
  fig_example.pdf  one defective image with its tile scores under each bank

Example (from the repo root)
  python patchcore/make_figures.py --scores patchcore/results/<run>/tile_scores.csv --out figures
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TILE = 256

# Validated categorical slots (blue, orange, aqua) plus neutral greys for reference marks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00a888"
GREY, INK, INK2, GRID = "#8c8c8c", "#191919", "#666666", "#e6e6e6"
NAMES = {"base": "Standard bank", "indomain": "In-domain bank"}
STYLE = {"base": dict(color=GREY, ls=(0, (4, 2))), "indomain": dict(color=BLUE, ls="-")}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(path):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["variant"] in NAMES:
            r["s"] = float(r["score"]) / float(r["thr"])     # 1.0 = calibrated threshold
            r["y"] = int(r["label"])
            rows.append(r)
    return rows


def fig_roc(rows, out):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
    pts = {}
    for var in ("base", "indomain"):
        sub = [r for r in rows if r["variant"] == var and r["y"] >= 0]
        aucs = [roc_auc_score([r["y"] for r in sub if r["seed"] == s], [r["s"] for r in sub if r["seed"] == s])
                for s in sorted({r["seed"] for r in sub})]
        y = np.array([r["y"] for r in sub])
        s = np.array([r["s"] for r in sub])
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=1.6, label=f"{NAMES[var]} (AUROC {np.mean(aucs):.3f})", **STYLE[var])
        p = s >= 1
        pt = (p[y == 0].mean(), p[y == 1].mean())
        ax.plot(*pt, "o", ms=5, color=STYLE[var]["color"], mec="white", mew=1.2, zorder=3)
        pts[var] = pt
    label_at = (pts["base"][0] + 0.12, pts["base"][1] - 0.24)
    ax.text(*label_at, "operating points at the\ncalibrated threshold", fontsize=7, color=INK2, va="top")
    for var in ("base", "indomain"):
        ax.annotate("", xy=pts[var], xytext=(label_at[0], label_at[1] + 0.01),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=3))
    ax.set_xlabel("False positive rate (defect-free tiles flagged)")
    ax.set_ylabel("True positive rate (defective tiles found)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out)
    plt.close(fig)


def fig_scores(rows, out):
    groups = [("Tiles of defect-free images", lambda r: r["y"] == 0 and not r["image"].startswith("D/"), GREY),
              ("Defect-free tiles of defective images", lambda r: r["y"] == 0 and r["image"].startswith("D/"), ORANGE),
              ("Defective tiles", lambda r: r["y"] == 1, AQUA)]
    bins = np.linspace(0.4, 3, 53)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True)
    for ax, var in zip(axes, ("base", "indomain")):
        sub = [r for r in rows if r["variant"] == var]
        for name, keep, col in groups:
            v = np.clip([r["s"] for r in sub if keep(r)], 0.4, 3)
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.5, color=col, label=name)
            ax.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.12, color=col)
        ax.axvline(1, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.text(0.98, 0.92, NAMES[var], transform=ax.transAxes, fontsize=8, color=INK, va="top",
                ha="right", fontweight="bold")
        ax.set_ylabel("Density")
        ax.set_yticks([])
    axes[0].set_xlim(0.4, 3)
    axes[1].text(1.04, axes[1].get_ylim()[1] * 0.62, "threshold", fontsize=7, color=INK2, va="top")
    axes[1].set_xlabel("Tile score / threshold (values above 3 shown at 3)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=7,
                   ncol=1, handlelength=1.6, borderaxespad=0)
    fig.subplots_adjust(hspace=0.12)
    fig.savefig(out)
    plt.close(fig)


def fig_example(rows, data, key, seed, out):
    stem = key.split("/", 1)[1]
    gray = cv2.imread(str(Path(data) / "Defect_images" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    mask = np.zeros(gray.shape, np.uint8)
    for mp in sorted((Path(data) / "Mask_images").glob(f"{stem}_mask*.png")):
        mask |= (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    n = gray.shape[1] // TILE
    gray, mask = gray[:, :n * TILE], mask[:, :n * TILE]
    sc = {v: np.zeros(n) for v in NAMES}
    for r in rows:
        if r["image"] == key and str(r["seed"]) == str(seed):
            sc[r["variant"]][int(r["tile"])] = r["s"]

    fig, axes = plt.subplots(3, 1, figsize=(7.1, 1.75), gridspec_kw=dict(height_ratios=[1.4, 0.55, 0.55]))
    ax = axes[0]
    ax.imshow(gray, cmap="gray", aspect="auto", extent=(0, n, 1, 0), vmin=0, vmax=255)
    ax.contour(np.linspace(0, n, mask.shape[1]), np.linspace(0, 1, mask.shape[0]), mask, levels=[0.5],
               colors=[ORANGE], linewidths=1.2)
    for t in range(1, n):
        ax.axvline(t, color="white", lw=0.4, alpha=0.6)
    ax.set_ylabel("Image", rotation=0, ha="right", va="center")
    cmap = plt.get_cmap("Blues")
    for ax, var in zip(axes[1:], ("base", "indomain")):
        for t in range(n):
            v = sc[var][t]
            ax.add_patch(Rectangle((t, 0), 1, 1, facecolor=cmap(min(v, 2) / 2 * 0.85 + 0.05),
                                   edgecolor=INK if v >= 1 else "white", lw=1.6 if v >= 1 else 0.6))
            ax.text(t + 0.5, 0.5, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v >= 1.15 else INK)
        ax.set_xlim(0, n)
        ax.set_ylim(0, 1)
        ax.set_ylabel(NAMES[var], rotation=0, ha="right", va="center")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(hspace=0.08)
    fig.savefig(out)
    plt.close(fig)


def fig_maps(npz, data, out):
    """The example image, then for each bank its anomaly map (patch distance divided by that
    bank's threshold, one shared colour scale) with the tile scores printed underneath."""
    z = np.load(npz)
    stem = str(z["image"]).split("/", 1)[1]
    gray = cv2.imread(str(Path(data) / "Defect_images" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    mask = np.zeros(gray.shape, np.uint8)
    for mp in sorted((Path(data) / "Mask_images").glob(f"{stem}_mask*.png")):
        mask |= (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    n = len(z["base_scores"])
    gray, mask = gray[:, :n * TILE], mask[:, :n * TILE]
    mx = np.linspace(0, n, mask.shape[1])
    my = np.linspace(0, 1, mask.shape[0])
    maps = {v: np.concatenate(list(z[f"{v}_maps"] / z[f"{v}_thr"]), axis=1) for v in NAMES}
    tiles = {v: z[f"{v}_scores"] / z[f"{v}_thr"] for v in NAMES}
    vmax = max(float(m.max()) for m in maps.values())

    fig, axes = plt.subplots(5, 1, figsize=(7.1, 2.75),
                             gridspec_kw=dict(height_ratios=[1.3, 1.3, 0.32, 1.3, 0.32]))
    axes[0].imshow(gray, cmap="gray", aspect="auto", extent=(0, n, 1, 0), vmin=0, vmax=255)
    axes[0].set_ylabel("Image", rotation=0, ha="right", va="center")
    im = None
    for (ax_map, ax_num), var in zip(((axes[1], axes[2]), (axes[3], axes[4])), ("base", "indomain")):
        im = ax_map.imshow(maps[var], cmap="Blues", vmin=0, vmax=vmax, aspect="auto",
                           extent=(0, n, 1, 0), interpolation="bilinear")
        ax_map.set_ylabel(NAMES[var], rotation=0, ha="right", va="center")
        for t in range(n):
            flagged = tiles[var][t] >= 1
            if flagged:
                ax_map.add_patch(Rectangle((t + 0.03, 0.03), 0.94, 0.94, fill=False, edgecolor=INK, lw=1.3))
            ax_num.text(t + 0.5, 0.45, f"{tiles[var][t]:.2f}", ha="center", va="center", fontsize=6.5,
                        color=INK, fontweight="bold" if flagged else "normal")
        ax_num.set_xlim(0, n)
        ax_num.set_ylim(0, 1)
    axes[0].contour(mx, my, mask, levels=[0.5], colors=[ORANGE], linewidths=1.0)
    cols = np.where(mask.any(0))[0]
    xc = (cols.min() + cols.max() + 1) / 2 / TILE                   # defect centre, in tile units
    for ax in (axes[1], axes[3]):     # mark the defect above each map instead of covering the map
        ax.plot([xc], [0.0], marker="v", ms=5, color=ORANGE, mec="white", mew=0.6, clip_on=False, zorder=5)
    for ax in (axes[0], axes[1], axes[3]):
        for t in range(1, n):
            ax.axvline(t, color="white", lw=0.4, alpha=0.7)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(hspace=0.06, right=0.9)
    cax = fig.add_axes([0.915, 0.14, 0.012, 0.52])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label("Patch distance / threshold", fontsize=7)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, help="tile_scores.csv written by variants.py")
    ap.add_argument("--data", default=str(REPO / "aitex-dataset"))
    ap.add_argument("--out", default="figures")
    ap.add_argument("--example", default="D/0069_023_02", help="defective image for fig_example")
    ap.add_argument("--example-seed", default="0")
    ap.add_argument("--maps", help="npz from export_maps.py; if given, fig_example shows the anomaly maps")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(args.scores)
    fig_roc(rows, out / "fig_roc.pdf")
    fig_scores(rows, out / "fig_scores.pdf")
    if args.maps:
        fig_maps(args.maps, args.data, out / "fig_example.pdf")
    else:
        fig_example(rows, args.data, args.example, args.example_seed, out / "fig_example.pdf")
    for f in ("fig_roc", "fig_scores", "fig_example"):
        print(out / f"{f}.pdf")


if __name__ == "__main__":
    main()
