"""AITEX loading, 256x256 tiling, tile labels from masks, and grouped splits.

Filenames are NNNN_DDD_FF.png: image id, defect code (000 = defect-free) and fabric code.
Data quirks handled here (checked against the copy in this repo):
  * some images and masks are RGBA -> read as grayscale;
  * masks are anti-aliased (not just 0/255) -> defect pixel = value > 127;
  * 0044 and 0097 have two masks (_mask1, _mask2) -> union;
  * 0100_025_08 has no mask (and is the only fabric-08 image) -> skipped;
  * 0106_010_03 has an all-empty mask -> skipped;
  * 0094 is 3796 px wide -> the partial last tile is dropped;
  * NODefect .../0018_00_01.png is a stray duplicate with a non-standard name -> skipped.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TILE = 256
NAME_RE = re.compile(r"^(\d{4})_(\d{3})_(\d{2})$")


@dataclass
class AitexImage:
    key: str                 # unique id, e.g. "D/0044_019_04" or "N/2306881-210020u/0001_000_05"
    path: Path
    fabric: str              # "00".."06"
    defect_code: str         # "000" for defect-free
    mask_paths: list = field(default_factory=list)
    # filled by load_tiles()
    tiles: np.ndarray = None       # (n, 256, 256) uint8
    masks: np.ndarray = None       # (n, 256, 256) bool, defective images only
    defect_px: np.ndarray = None   # (n,) defect pixels per tile
    labels: np.ndarray = None      # (n,) 1 defective, 0 normal, -1 ambiguous (excluded)

    @property
    def defective(self):
        return self.defect_code != "000"


def index_aitex(root):
    """Return (images, skipped) where skipped is a list of (path, reason)."""
    root = Path(root)
    images, skipped = [], []
    for p in sorted((root / "NODefect_images").rglob("*.png")):
        m = NAME_RE.match(p.stem)
        if not m:
            skipped.append((p, "non-standard filename"))
            continue
        images.append(AitexImage(f"N/{p.parent.name}/{p.stem}", p, m[3], m[2]))
    normal_fabrics = {im.fabric for im in images}

    for p in sorted((root / "Defect_images").glob("*.png")):
        m = NAME_RE.match(p.stem)
        if not m:
            skipped.append((p, "non-standard filename"))
            continue
        masks = sorted((root / "Mask_images").glob(f"{p.stem}_mask*.png"))
        if not masks:
            skipped.append((p, "no mask"))
            continue
        if m[3] not in normal_fabrics:
            skipped.append((p, f"fabric {m[3]} has no defect-free images"))
            continue
        images.append(AitexImage(f"D/{p.stem}", p, m[3], m[2], masks))
    return images, skipped


def _grid(a):
    """Cut a 2-D array into non-overlapping TILE x TILE tiles (row-major), dropping partial edges."""
    r, c = a.shape[0] // TILE, a.shape[1] // TILE
    a = a[:r * TILE, :c * TILE]
    return a.reshape(r, TILE, c, TILE).swapaxes(1, 2).reshape(r * c, TILE, TILE)


def load_tiles(images, min_defect_px=4):
    """Load every image, tile it, and label tiles from the mask. Returns (kept, skipped);
    defective images whose mask is empty are skipped.

    A tile is defective if it has >= min_defect_px defect pixels, normal if it has none, and
    ambiguous (label -1, left out of tile-level metrics) in between.
    """
    kept, skipped = [], []
    for im in images:
        gray = cv2.imread(str(im.path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(im.path)
        im.tiles = _grid(gray)
        if im.defective:
            mask = np.zeros(gray.shape, bool)
            for mp in im.mask_paths:
                mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if mk.shape != gray.shape:
                    raise ValueError(f"mask {mp.name} is {mk.shape}, image is {gray.shape}")
                mask |= mk > 127
            im.masks = _grid(mask)
            im.defect_px = im.masks.reshape(len(im.masks), -1).sum(1)
        else:
            im.defect_px = np.zeros(len(im.tiles), int)
        im.labels = np.where(im.defect_px >= min_defect_px, 1, np.where(im.defect_px == 0, 0, -1))
        if im.defective and im.defect_px.sum() == 0:
            skipped.append((im.path, "empty mask"))
        else:
            kept.append(im)
    return kept, skipped


def clean_tiles(im):
    """Tiles of a defective image that have no defect pixel and are not next to a tile that has
    one (masks can miss the edges of a defect). Used as extra in-domain defect-free examples."""
    bad = im.defect_px > 0
    near = bad | np.r_[bad[1:], False] | np.r_[False, bad[:-1]]
    return im.tiles[~near]


# --------------------------------------------------------------------------- splits
# A "unit" is one PatchCore model: the images whose tiles build its memory bank (grouped by
# fabric, one coreset per group), held-out defect-free images used to calibrate the threshold,
# and the test images. Splits are by whole source image, so no tile leaks across sets.

def _split_normals(normals, rng, test_frac, calib_frac):
    normals = list(normals)
    rng.shuffle(normals)
    n_test = int(round(len(normals) * test_frac))
    n_cal = max(1, int(round(len(normals) * calib_frac)))
    return normals[n_test + n_cal:], normals[n_test:n_test + n_cal], normals[:n_test]


def make_units(images, protocol, bank, seed, test_frac=0.25, calib_frac=0.15):
    """protocol: 'standard' or 'lofo'; bank: 'per-fabric' or 'shared' (lofo is always shared)."""
    rng = np.random.default_rng(seed)
    fabrics = sorted({im.fabric for im in images})
    normals = {f: sorted((im for im in images if im.fabric == f and not im.defective), key=lambda i: i.key)
               for f in fabrics}
    defects = {f: [im for im in images if im.fabric == f and im.defective] for f in fabrics}

    if protocol == "standard":
        parts = {f: _split_normals(normals[f], rng, test_frac, calib_frac) for f in fabrics}
        if bank == "per-fabric":
            return [dict(name=f"fabric{f}", bank={f: parts[f][0]}, calib=parts[f][1],
                         test=parts[f][2] + defects[f]) for f in fabrics]
        return [dict(name="shared", bank={f: parts[f][0] for f in fabrics},
                     calib=sum((parts[f][1] for f in fabrics), []),
                     test=sum((parts[f][2] + defects[f] for f in fabrics), []))]

    if protocol == "lofo":
        units = []
        for held in fabrics:
            # the held-out fabric is entirely test; the others split into bank / calibration only
            parts = {f: _split_normals(normals[f], rng, 0.0, calib_frac) for f in fabrics if f != held}
            units.append(dict(name=f"heldout{held}", bank={f: p[0] for f, p in parts.items()},
                              calib=sum((p[1] for p in parts.values()), []),
                              test=normals[held] + defects[held]))
        return units
    raise ValueError(protocol)
