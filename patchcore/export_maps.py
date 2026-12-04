"""Rebuild the standard and in-domain PatchCore models that variants.py used for one image, and
save that image's anomaly maps (one 32x32 patch-distance grid per tile) for plotting.

The splits, folds and model seeds are rebuilt exactly as in variants.py, so the tile scores
should match the run's tile_scores.csv; the script prints both to check.

Example (from the repo root)
  python patchcore/export_maps.py --image D/0069_023_02 --seed 0 --out figures/maps_0069.npz \
      --scores patchcore/results/<run>/tile_scores.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from aitex import clean_tiles, index_aitex, load_tiles, make_units  # noqa: E402
from model import PatchCore  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="D/0069_023_02")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(REPO / "aitex-dataset"))
    ap.add_argument("--calib-quantile", type=float, default=0.99)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--scores", help="tile_scores.csv of the run, to check the rebuilt scores")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    images, _ = index_aitex(args.data)
    images, _ = load_tiles(images)
    target = next(im for im in images if im.key == args.image)
    seed = args.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    out = {}
    for unit in make_units(images, "standard", "per-fabric", seed):
        defs = [im for im in unit["test"] if im.defective]
        norms = [im for im in unit["test"] if not im.defective]
        rng.shuffle(defs)              # advance the fold RNG exactly as variants.py does
        rng.shuffle(norms)
        if unit["name"][-2:] != target.fabric:
            continue
        folds = [(defs[i::2], norms[i::2]) for i in range(2)]
        fi = next(i for i, (d, n) in enumerate(folds) if target in d or target in n)
        bank_n = np.concatenate([im.tiles for ims in unit["bank"].values() for im in ims])
        cal_n = np.concatenate([im.tiles for im in unit["calib"]])

        m = PatchCore(0.01, batch_size=args.batch_size, device=args.device, seed=seed).fit([bank_n])
        cs, _ = m.predict(cal_n)
        thr = float(np.quantile(cs, args.calib_quantile))
        s, maps = m.predict(target.tiles)
        out["base"] = (s, maps, thr)

        donors = list(folds[1 - fi][0])
        n_cal = len(donors) // 5
        d_cal, d_bank = donors[:n_cal], donors[n_cal:]
        groups = [bank_n] + ([np.concatenate([clean_tiles(im) for im in d_bank])] if d_bank else [])
        m = PatchCore(0.01, batch_size=args.batch_size, device=args.device, seed=seed).fit(groups)
        cs, _ = m.predict(np.concatenate([cal_n] + [clean_tiles(im) for im in d_cal]))
        thr = float(np.quantile(cs, args.calib_quantile))
        s, maps = m.predict(target.tiles)
        out["indomain"] = (s, maps, thr)
        break

    if args.scores:
        ref = {(r["variant"], int(r["tile"])): float(r["score"]) / float(r["thr"])
               for r in csv.DictReader(open(args.scores, encoding="utf-8"))
               if r["image"] == args.image and int(r["seed"]) == seed and r["variant"] in out}
        for var, (s, _, thr) in out.items():
            new = s / thr
            old = np.array([ref[(var, t)] for t in range(len(s))])
            print(f"{var:9s} max |rebuilt - saved| tile score = {np.abs(new - old).max():.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, image=args.image, seed=seed,
                        **{f"{v}_{k}": x for v, (s, maps, thr) in out.items()
                           for k, x in (("scores", s), ("maps", maps), ("thr", thr))})
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
