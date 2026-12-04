"""Run PatchCore on AITEX and evaluate Task A (defect-free vs defective) on 256x256 tiles.

Protocols
  standard  per fabric, defect-free images split by image into bank / calibration / test
            (default 60/15/25 %); every defective image of that fabric goes to test.
  lofo      leave-one-fabric-out: bank and calibration from six fabrics, test on all images
            of the seventh (RQ2).
Banks
  per-fabric  one PatchCore model per fabric (standard protocol only)
  shared      one model whose memory bank is the union of per-fabric coresets

Extra bank data (--bank-extra, standard protocol only)
  none        memory bank = defect-free bank images only (default)
  indomain    the test images of each model are split into 2 folds by image. Each fold is scored
              by a model whose bank also holds defect-free tiles (no defect pixel, not next to one)
              from the OTHER fold's defective images; 1/5 of those donor images go to calibration
              instead. The defect-free AITEX images of a fabric all come from one roll, while many
              defective images were captured from fabric that looks different; this gives the
              bank examples of those conditions. No test image's own tiles are ever in its bank.

Threshold: the --calib-quantile of tile scores on the held-out defect-free calibration images,
so no test labels are used. "oracle_*" columns use the best-F1 threshold on the test set and are
an upper bound only. Pooled ("all") metrics use score / threshold so scores from different
per-fabric models are on one scale.

Examples (from the repo root)
  python patchcore/run.py --seeds 0 --fabrics 00            # quick smoke test
  python patchcore/run.py                                   # standard, per-fabric, 5 seeds
  python patchcore/run.py --bank shared
  python patchcore/run.py --protocol lofo

Each run writes to its own folder, results/<timestamp>_<protocol>_<bank>[_<tag>]/, with
config.json (all settings, git commit, GPU) and run.log next to the CSVs. Nothing is overwritten.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from aitex import clean_tiles, index_aitex, load_tiles, make_units  # noqa: E402
from model import PatchCore  # noqa: E402
from runlog import make_run_dir  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def binary_metrics(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    out = dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()), auroc=np.nan, threshold=thr,
               precision=np.nan, recall=np.nan, f1=np.nan, oracle_f1=np.nan, oracle_recall=np.nan)
    if out["n_pos"] == 0 or out["n_neg"] == 0:
        return out
    pred = (s >= thr).astype(int)
    out.update(auroc=roc_auc_score(y, s), precision=precision_score(y, pred, zero_division=0),
               recall=recall_score(y, pred), f1=f1_score(y, pred))
    p, r, _ = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.argmax(f))
    out.update(oracle_f1=f[i], oracle_recall=r[i])
    return out


def unit_folds(unit, bank_extra, rng):
    """Yield (fold, bank tile groups, calibration tiles, test images) for one unit.

    none:     one fold with the unit's own bank, calibration and test images.
    indomain: two folds; see --bank-extra in the module docstring. Donor tiles form their own
              coreset group per fabric, next to the defect-free bank groups."""
    bank = [np.concatenate([im.tiles for im in ims]) for ims in unit["bank"].values()]
    calib = [im.tiles for im in unit["calib"]]
    if bank_extra == "none":
        yield "all", bank, np.concatenate(calib), unit["test"]
        return
    defs = [im for im in unit["test"] if im.defective]
    norms = [im for im in unit["test"] if not im.defective]
    rng.shuffle(defs)
    rng.shuffle(norms)
    folds = [(defs[i::2], norms[i::2]) for i in range(2)]
    for fi, (tdef, tnorm) in enumerate(folds):
        test = tdef + tnorm
        if not test:
            continue
        donors = list(folds[1 - fi][0])
        n_cal = len(donors) // 5
        d_cal, d_bank = donors[:n_cal], donors[n_cal:]
        extra = {}
        for im in d_bank:
            extra.setdefault(im.fabric, []).append(clean_tiles(im))
        groups = bank + [np.concatenate(extra[f]) for f in sorted(extra)]
        yield str(fi), groups, np.concatenate(calib + [clean_tiles(im) for im in d_cal]), test


def save_map(path, im, maps, thr):
    """Strip image: fabric (mask outline in red) on top, anomaly heatmap below (scaled so the
    calibration threshold sits at mid-colour)."""
    h, w = im.tiles.shape[1:]
    n = len(im.tiles)
    gray = np.concatenate(list(im.tiles), 1)
    up = np.concatenate([cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) for m in maps], 1)
    up = cv2.GaussianBlur(up, (0, 0), 4)
    heat = cv2.applyColorMap(np.clip(up / (2 * thr) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    top = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if im.masks is not None:
        mask = np.concatenate(list(im.masks), 1).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(top, contours, -1, (0, 0, 255), 2)
    overlay = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.5, heat, 0.5, 0)
    for t in range(1, n):
        cv2.line(overlay, (t * w, 0), (t * w, h - 1), (255, 255, 255), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate([top, overlay], 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(REPO / "aitex-dataset"))
    ap.add_argument("--out", default=str(REPO / "patchcore" / "results"))
    ap.add_argument("--protocol", choices=["standard", "lofo"], default="standard")
    ap.add_argument("--bank", choices=["per-fabric", "shared"], default="per-fabric")
    ap.add_argument("--bank-extra", choices=["none", "indomain"], default="none",
                    help="indomain: add defect-free tiles of other defective images to the bank (standard only)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fabrics", nargs="+", help="restrict to these fabric codes, e.g. 00 03")
    ap.add_argument("--coreset-ratio", type=float, default=0.01,
                    help="fraction of patch features kept in the memory bank (paper: 0.01 or 0.1)")
    ap.add_argument("--k", type=int, default=1, help="nearest neighbours averaged per patch score")
    ap.add_argument("--no-reweight", action="store_true", help="tile score = plain max patch score")
    ap.add_argument("--min-defect-px", type=int, default=4,
                    help="defect pixels for a tile to count as defective; 1..N-1 = ambiguous, excluded")
    ap.add_argument("--calib-quantile", type=float, default=0.99)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--calib-frac", type=float, default=0.15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-maps", action="store_true", help="save heatmaps of defective test images (first seed)")
    ap.add_argument("--tag", default="", help="optional label added to the run folder name")
    args = ap.parse_args()
    if args.protocol == "lofo":
        args.bank = "shared"
        if args.bank_extra != "none":
            # the held-out fabric must stay unseen; its own defective images cannot feed the bank
            ap.error("--bank-extra indomain needs --protocol standard")

    # every run gets its own folder: results/<timestamp>_<protocol>_<bank>[_indomain][_<tag>]/
    name = (f"{args.protocol}_{args.bank}" + ("_indomain" if args.bank_extra == "indomain" else "")
            + (f"_{args.tag}" if args.tag else ""))
    out = make_run_dir(args.out, name, args, REPO)

    images, skipped = index_aitex(args.data)
    if args.fabrics:
        images = [im for im in images if im.fabric in args.fabrics]
    images, skipped2 = load_tiles(images, args.min_defect_px)
    for p, why in skipped + skipped2:
        print(f"skip {Path(p).name}: {why}")
    labels = np.concatenate([im.labels for im in images])
    print(f"{len(images)} images ({sum(im.defective for im in images)} defective), {len(labels)} tiles: "
          f"{(labels == 1).sum()} defective, {(labels == 0).sum()} normal, {(labels == -1).sum()} ambiguous. "
          f"device={args.device}")

    tile_rows, metric_rows, time_rows = [], [], []

    for seed in args.seeds:
        torch.manual_seed(seed)
        seed_tiles = []
        fold_rng = np.random.default_rng(1000 + seed)          # same fold split as variants.py
        for unit in make_units(images, args.protocol, args.bank, seed, args.test_frac, args.calib_frac):
            for fold, bank_groups, calib_tiles, test_ims in unit_folds(unit, args.bank_extra, fold_rng):
                model = PatchCore(args.coreset_ratio, args.k, not args.no_reweight, batch_size=args.batch_size,
                                  device=args.device, seed=seed)
                model.fit(bank_groups)

                cal_scores, _ = model.predict(calib_tiles)
                thr = float(np.quantile(cal_scores, args.calib_quantile))

                test_tiles = np.concatenate([im.tiles for im in test_ims])
                t0 = time.perf_counter()
                scores, maps = model.predict(test_tiles)
                infer = time.perf_counter() - t0

                n_bank = sum(len(g) for g in bank_groups)
                time_rows.append(dict(seed=seed, unit=unit["name"], fold=fold, bank_tiles=n_bank,
                                      memory_size=len(model.memory), fit_s=round(model.fit_seconds, 2),
                                      infer_ms_per_tile=round(1000 * infer / len(test_tiles), 2)))
                print(f"seed {seed} {unit['name']} fold {fold}: bank {n_bank} tiles -> {len(model.memory)} "
                      f"features, fit {model.fit_seconds:.1f}s, {1000 * infer / len(test_tiles):.0f} ms/tile, "
                      f"thr {thr:.3f}")

                i = 0
                for im in test_ims:
                    n = len(im.tiles)
                    for t in range(n):
                        seed_tiles.append(dict(seed=seed, unit=unit["name"], fold=fold, image=im.key,
                                               fabric=im.fabric, defect_code=im.defect_code, tile=t,
                                               defect_px=int(im.defect_px[t]), label=int(im.labels[t]),
                                               score=float(scores[i + t]), norm_score=float(scores[i + t] / thr)))
                    if args.save_maps and im.defective and seed == args.seeds[0]:
                        save_map(out / "maps" / f"{im.key.split('/')[-1]}.png", im, maps[i:i + n], thr)
                    i += n

        # ---- metrics for this seed: per fabric and pooled, tile- and image-level
        rows = seed_tiles
        tile_rows += rows
        fabrics = sorted({r["fabric"] for r in rows})
        for scope in fabrics + ["all"]:
            sub = [r for r in rows if scope == "all" or r["fabric"] == scope]
            lab = [r for r in sub if r["label"] >= 0]
            metric_rows.append(dict(seed=seed, scope=scope, level="tile",
                                    **binary_metrics([r["label"] for r in lab], [r["norm_score"] for r in lab], 1.0)))
            per_img = {}
            for r in sub:
                y = int(r["image"].startswith("D/"))
                per_img[r["image"]] = (y, max(per_img.get(r["image"], (y, -np.inf))[1], r["norm_score"]))
            ys, ss = zip(*per_img.values())
            metric_rows.append(dict(seed=seed, scope=scope, level="image", **binary_metrics(ys, ss, 1.0)))
        m = next(r for r in metric_rows if r["seed"] == seed and r["scope"] == "all" and r["level"] == "tile")
        print(f"seed {seed} pooled tile-level: AUROC {m['auroc']:.3f}  F1 {m['f1']:.3f}  "
              f"recall {m['recall']:.3f}  (oracle F1 {m['oracle_f1']:.3f})")

    write_csv(out / "tile_scores.csv", tile_rows)
    write_csv(out / "metrics.csv", metric_rows)
    write_csv(out / "timing.csv", time_rows)

    # ---- mean +- std over seeds
    keys = ["auroc", "f1", "recall", "precision", "oracle_f1", "oracle_recall"]
    summary = []
    for level in ["tile", "image"]:
        for scope in dict.fromkeys(r["scope"] for r in metric_rows):
            rs = [r for r in metric_rows if r["level"] == level and r["scope"] == scope]
            row = dict(level=level, scope=scope, n_pos=rs[0]["n_pos"], n_neg=rs[0]["n_neg"], seeds=len(rs))
            for k in keys:
                v = np.array([r[k] for r in rs], float)
                row[k] = f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}" if not np.all(np.isnan(v)) else "n/a"
            summary.append(row)
    write_csv(out / "summary.csv", summary)
    print(f"\n{'level':6} {'scope':5} {'pos':>5} {'neg':>5}  " + "  ".join(f"{k:>15}" for k in keys))
    for r in summary:
        print(f"{r['level']:6} {r['scope']:5} {r['n_pos']:>5} {r['n_neg']:>5}  "
              + "  ".join(f"{r[k]:>15}" for k in keys))
    print(f"\nResults in {out}")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
