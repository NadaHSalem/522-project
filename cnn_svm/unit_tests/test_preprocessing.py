import numpy as np
from preprocessing import (
    extract_tiles,
    label_tiles,
    mpf_preprocess_tile,
    tile_positions,
)


def test_nominal_image_has_sixteen_nonoverlapping_tiles():
    image = np.zeros((256, 4096), dtype=np.uint8)
    assert len(extract_tiles(image)) == 16


def test_partial_trailing_tile_is_dropped_without_overlap():
    image = np.zeros((256, 3796), dtype=np.uint8)
    tiles = extract_tiles(image)
    assert len(tiles) == 14
    assert [x for x, _, _ in tiles] == list(range(0, 14 * 256, 256))


def test_mask_labels_have_clean_ambiguous_and_positive_classes():
    mask = np.zeros((256, 768), dtype=bool)
    mask[0, 256] = True
    mask[0, 512:516] = True
    labels, counts = label_tiles(mask, [0, 256, 512])
    assert labels.tolist() == [0, -1, 1]
    assert counts.tolist() == [0, 1, 4]


def test_mpf_outputs_keep_tile_dimensions():
    tile = np.arange(256 * 256, dtype=np.uint32).reshape(256, 256).astype(np.uint8)
    mean, maximum = mpf_preprocess_tile(tile)
    assert mean.shape == (256, 256, 3) and maximum.shape == (256, 256, 3)
    assert mean.dtype == np.uint8 and maximum.dtype == np.uint8
