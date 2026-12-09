"""
AITEX loading, 256x256 tiling, tile labels from masks, and grouped splits.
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
    key: str
    path: Path
    fabric: str
    defect_code: str
    mask_paths: list = field(default_factory=list)
    # filled by load_tiles()
    tiles: np.ndarray = None
    masks: np.ndarray = None
    defect_px: np.ndarray = None
    labels: np.ndarray = None

    @property
    def defective(self):
        return self.defect_code != "000"


def index_aitex(root):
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
    r, c = a.shape[0] // TILE, a.shape[1] // TILE
    a = a[:r * TILE, :c * TILE]
    return a.reshape(r, TILE, c, TILE).swapaxes(1, 2).reshape(r * c, TILE, TILE)


def load_tiles(images, min_defect_px=4):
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
    bad = im.defect_px > 0
    near = bad | np.r_[bad[1:], False] | np.r_[False, bad[:-1]]
    return im.tiles[~near]

def _split_normals(normals, rng, test_frac, calib_frac):
    normals = list(normals)
    rng.shuffle(normals)
    n_test = int(round(len(normals) * test_frac))
    n_cal = max(1, int(round(len(normals) * calib_frac)))
    return normals[n_test + n_cal:], normals[n_test:n_test + n_cal], normals[:n_test]


def make_units(images, protocol, bank, seed, test_frac=0.25, calib_frac=0.15):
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
            parts = {f: _split_normals(normals[f], rng, 0.0, calib_frac) for f in fabrics if f != held}
            units.append(dict(name=f"heldout{held}", bank={f: p[0] for f, p in parts.items()},
                              calib=sum((p[1] for p in parts.values()), []),
                              test=normals[held] + defects[held]))
        return units
    raise ValueError(protocol)
