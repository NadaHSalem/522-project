"""Compare memory-bank variants for binary detection (defect vs no defect), all scored on the same
test sets. Standard protocol, one PatchCore model per fabric.

Per seed and fabric, the defective images and the defect-free test images are split into 2 folds
by image. Each fold is tested by a model built without that fold's images.

Variants (--variants)
  base       bank = defect-free bank images (the run.py pipeline), coreset 1%
  base10     same, coreset 10%
  indomain   bank = defect-free bank images + defect-free tiles from the OTHER fold's defective
             images (tiles with or next to a defect pixel are excluded); 1/5 of those donor images
             go to calibration instead of the bank. Coreset 1%.

Why indomain: the 20 defect-free images of each fabric come from one roll, while many defective
images were captured from fabric that looks different, so their defect-free tiles get flagged.

Output, in a new folder results/<timestamp>_variants[_<tag>]/:
  tile_scores.csv  one row per test tile and variant: seed, variant, fabric, image, tile, label, score, thr
  summary.csv      metrics per variant, mean ± std over seeds
  per_fabric.csv   tile AUROC per fabric and variant
  config.json, run.log

Example (from the repo root)
  python patchcore/variants.py --seeds 0 1 2
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from aitex import clean_tiles, index_aitex, load_tiles, make_units  # noqa: E402
from model import PatchCore  # noqa: E402
from runlog import make_run_dir  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
VARIANTS = ["base", "base10", "indomain"]


def score_variants(images, seeds, variants, calib_quantile, device, batch_size=16):
    rows = []
    t_start = time.time()
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(1000 + seed)
        for unit in make_units(images, "standard", "per-fabric", seed):
            fab = unit["name"][-2:]
            bank_n = np.concatenate([im.tiles for ims in unit["bank"].values() for im in ims])
            cal_n = np.concatenate([im.tiles for im in unit["calib"]])
            defs = [im for im in unit["test"] if im.defective]
            norms = [im for im in unit["test"] if not im.defective]
            rng.shuffle(defs)
            rng.shuffle(norms)
            folds = [(defs[i::2], norms[i::2]) for i in range(2)]

            for var in variants:
                fixed = None                                  # base/base10: one model for both folds
                for fi, (tdef, tnorm) in enumerate(folds):
                    test = tdef + tnorm
                    if not test:
                        continue
                    if var in ("base", "base10"):
                        if fixed is None:
                            m = PatchCore(0.10 if var == "base10" else 0.01, batch_size=batch_size,
                                          device=device, seed=seed).fit([bank_n])
                            cs, _ = m.predict(cal_n)
                            fixed = (m, float(np.quantile(cs, calib_quantile)))
                        m, thr = fixed
                    elif var == "indomain":
                        donors = list(folds[1 - fi][0])
                        n_cal = len(donors) // 5
                        d_cal, d_bank = donors[:n_cal], donors[n_cal:]
                        groups = [bank_n] + ([np.concatenate([clean_tiles(im) for im in d_bank])] if d_bank else [])
                        m = PatchCore(0.01, batch_size=batch_size, device=device, seed=seed).fit(groups)
                        cs, _ = m.predict(np.concatenate([cal_n] + [clean_tiles(im) for im in d_cal]))
                        thr = float(np.quantile(cs, calib_quantile))
                    else:
                        raise ValueError(var)
                    s, _ = m.predict(np.concatenate([im.tiles for im in test]))
                    i = 0
                    for im in test:
                        for t in range(len(im.tiles)):
                            rows.append(dict(seed=seed, variant=var, fabric=fab, image=im.key, tile=t,
                                             label=int(im.labels[t]), score=float(s[i + t]), thr=thr))
                        i += len(im.tiles)
                del fixed
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                print(f"seed {seed} fabric {fab} {var} done  ({time.time() - t_start:.0f}s)", flush=True)
    return rows


def summarize(rows):
    """Metrics per variant and seed. Scores are divided by each model's threshold, so 1.0 is the
    decision boundary and fabrics can be pooled."""
    for r in rows:
        r["s"] = float(r["score"]) / float(r["thr"])
        r["y"] = int(r["label"])
        r["D"] = str(r["image"]).startswith("D/")
    res = defaultdict(lambda: defaultdict(list))
    perfab = defaultdict(lambda: defaultdict(list))
    for var in dict.fromkeys(r["variant"] for r in rows):
        for seed in sorted({r["seed"] for r in rows}):
            allr = [r for r in rows if r["variant"] == var and r["seed"] == seed]
            sub = [r for r in allr if r["y"] >= 0]
            y = np.array([r["y"] for r in sub])
            s = np.array([r["s"] for r in sub])
            d = np.array([r["D"] for r in sub])
            p = s >= 1
            R = res[var]
            R["tile AUROC (pooled)"].append(roc_auc_score(y, s))
            R["tile AP (pooled)"].append(average_precision_score(y, s))
            fa = []
            for fab in sorted({r["fabric"] for r in sub}):
                m = np.array([r["fabric"] == fab for r in sub])
                if 0 < y[m].sum() < m.sum():
                    a = roc_auc_score(y[m], s[m])
                    fa.append(a)
                    perfab[var][fab].append(a)
            R["tile AUROC (mean of fabrics)"].append(np.mean(fa))
            R["tile AUROC, defective images only"].append(roc_auc_score(y[d], s[d]))
            R["tile precision @thr"].append(precision_score(y, p, zero_division=0))
            R["tile recall @thr"].append(recall_score(y, p))
            R["tile F1 @thr"].append(f1_score(y, p))
            R["false alarms, clean tiles of defective images"].append(p[(y == 0) & d].mean())
            R["false alarms, defect-free images"].append(p[(y == 0) & ~d].mean())
            img, imgc = {}, {}
            for r in allr:
                img[r["image"]] = max(img.get(r["image"], -1e9), r["s"])
                if r["y"] == 0:
                    imgc[r["image"]] = max(imgc.get(r["image"], -1e9), r["s"])
            keys = list(img)
            yi = np.array([int(k.startswith("D/")) for k in keys])
            R["image AUROC"].append(roc_auc_score(yi, [img[k] for k in keys]))
            R["image AUROC, defect tiles removed (shortcut check)"].append(
                roc_auc_score(yi, [imgc.get(k, -1e9) for k in keys]))
            R["image F1 @thr"].append(f1_score(yi, np.array([img[k] >= 1 for k in keys])))
    return res, perfab


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(REPO / "aitex-dataset"))
    ap.add_argument("--out", default=str(REPO / "patchcore" / "results"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    ap.add_argument("--calib-quantile", type=float, default=0.99)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="tiles per forward pass; 16 fits a 4 GB GPU, 64 suits a 16 GB Colab GPU")
    ap.add_argument("--tag", default="", help="optional label added to the run folder name")
    ap.add_argument("--from-scores", help="skip scoring: summarise an existing tile_scores.csv")
    args = ap.parse_args()
    out = make_run_dir(args.out, "variants" + (f"_{args.tag}" if args.tag else ""), args, REPO)

    if args.from_scores:
        rows = list(csv.DictReader(open(args.from_scores, encoding="utf-8")))
        for r in rows:                        # older files call the column "cond"
            r.setdefault("variant", r.get("cond"))
            r.pop("cond", None)
    else:
        images, _ = index_aitex(args.data)
        images, _ = load_tiles(images)
        rows = score_variants(images, args.seeds, args.variants, args.calib_quantile, args.device,
                              args.batch_size)
    write_csv(out / "tile_scores.csv",
              [{k: r[k] for k in ("seed", "variant", "fabric", "image", "tile", "label", "score", "thr")} for r in rows])

    res, perfab = summarize(rows)
    variants = list(res)
    metrics = list(res[variants[0]])
    write_csv(out / "summary.csv", [dict(metric=k, **{v: f"{np.mean(res[v][k]):.3f} ± {np.std(res[v][k]):.3f}"
                                                      for v in variants}) for k in metrics])
    write_csv(out / "per_fabric.csv", [dict(fabric=f, **{v: f"{np.mean(perfab[v][f]):.3f}" for v in variants})
                                       for f in sorted(perfab[variants[0]])])
    print(f"\n{'metric':52}" + "".join(f"{v:>15}" for v in variants))
    for k in metrics:
        print(f"{k:52}" + "".join(f"{np.mean(res[v][k]):9.3f} ±{np.std(res[v][k]):.2f}" for v in variants))
    print("\ntile AUROC per fabric")
    for f in sorted(perfab[variants[0]]):
        print(f"  fabric {f}" + "".join(f"{np.mean(perfab[v][f]):15.3f}" for v in variants))
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
