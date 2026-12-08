# Decision trees on AITEX (random forest on LBP features)

Image-level fabric defect detection: each 4096x256 image is cut into 256x256
tiles, each tile is described by a 59-bin LBP histogram, and a decision tree or
random forest classifies the tiles. An image is flagged defective if at least
`k` of its tiles are flagged. Our best model is the random forest with `k = 2`.

## Setup

Python 3 with `numpy`, `scipy`, `opencv-python`, `scikit-image` and
`scikit-learn`. Put the AITEX dataset in `aitex-dataset/` at the repository
root, or pass its location with `--data PATH`.

## Run (from the repository root)

```
# Best model: random forest, k = 2
python decision_trees/pipeline.py --model forest --k 2 --repeats 3   # 3 x 5-fold CV = 15 runs (paper's main result)
python decision_trees/pipeline.py --model forest --k 2               # a single 80/20 split
python decision_trees/pipeline.py --model forest --k 2 --lofo        # leave-one-fabric-out

# Baselines and variants
python decision_trees/pipeline.py                                    # single tree (depth 5)
python decision_trees/pipeline.py --model forest --k 2 --fuzzy       # fuzzy-weighted forest
python decision_trees/pipeline.py --matching --k 1                   # paper's matching-score trees
```

Other flags: `--patch`, `--min-px`, `--max-depth`, `--seed` (see `--help`).

## Files

- `pipeline.py`: loading, LBP features, training, evaluation.
- `fuzzy_tree.py`: the fuzzy decision tree used by `--matching`.
