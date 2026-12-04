"""PatchCore (Roth et al., CVPR 2022, "Towards Total Recall in Industrial Anomaly Detection").

Follows the official code (github.com/amazon-research/patchcore-inspection) and Anomalib:
  1. ImageNet WideResNet50; take layer2 and layer3 feature maps.
  2. Locally aware patch features: 3x3 average pooling on each map, upsample layer3 to the
     layer2 grid, concatenate -> one 1536-d feature per location (32x32 locations per 256 tile).
  3. Memory bank = greedy k-center coreset of all defect-free patch features (distances computed
     on a random 128-d projection, as in the paper).
  4. Patch anomaly score = distance to the nearest memory-bank feature (mean of k nearest if k > 1).
     Tile score = max patch score, reweighted by how isolated its nearest neighbour is (eq. 7).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class FeatureExtractor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1")
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3   # layer4 and the head are not needed
        self.pool = torch.nn.AvgPool2d(3, stride=1, padding=1)
        self.eval()

    @torch.no_grad()
    def forward(self, tiles_u8):
        """tiles_u8: (B, H, W) uint8 grayscale -> (B, h*w, 1536) features and the (h, w) grid."""
        x = tiles_u8.float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)    # gray -> 3 channels
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2, f3 = self.pool(f2), self.pool(f3)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1)
        b, c, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(b, h * w, c), (h, w)


def greedy_coreset(z, n, generator=None):
    """Indices of an n-point greedy k-center coreset (iterative farthest-point selection) of the
    rows of z, which are the randomly projected patch features."""
    if n >= len(z):
        return torch.arange(len(z))
    start = int(torch.randint(len(z), (1,), generator=generator))
    # The loop never copies a value back to the CPU (no int()/.item()), so the GPU can queue the
    # steps instead of waiting after each one. Squared distances come from
    # ||z - c||^2 = ||z||^2 - 2 z.c + ||c||^2 (one matrix-vector product per step); the farthest
    # point is the same as with plain distances.
    sq = (z * z).sum(1)
    idx = torch.empty(n, dtype=torch.long, device=z.device)
    idx[0] = start
    min_d = (sq - 2 * (z @ z[start]) + sq[start]).clamp_(min=0)
    for i in range(1, n):
        j = torch.argmax(min_d)
        idx[i] = j
        c = z.index_select(0, j.view(1))[0]
        torch.minimum(min_d, (sq - 2 * (z @ c) + c @ c).clamp_(min=0), out=min_d)
    return idx.cpu()


class PatchCore:
    def __init__(self, coreset_ratio=0.01, k=1, reweight=True, reweight_b=9, proj_dim=128,
                 batch_size=16, device="cpu", seed=0):
        self.coreset_ratio, self.k, self.reweight, self.b = coreset_ratio, k, reweight, reweight_b
        self.proj_dim, self.batch_size, self.device = proj_dim, batch_size, torch.device(device)
        self.gen = torch.Generator().manual_seed(seed)
        self.extractor = FeatureExtractor().to(self.device)
        self.memory = None

    def _batches(self, tiles):
        for s in range(0, len(tiles), self.batch_size):
            f, _ = self.extractor(torch.from_numpy(tiles[s:s + self.batch_size]).to(self.device))
            yield s, f

    def fit(self, tile_groups):
        """tile_groups: list of (N_i, H, W) uint8 arrays of defect-free tiles. A coreset is taken
        per group (e.g. per fabric) and the results are concatenated.

        Two passes keep memory low: pass 1 stores only the 128-d random projections and runs the
        coreset on them; pass 2 re-extracts features and keeps only the selected rows. The full
        (N*1024 x 1536) feature matrix is never held in memory."""
        t0 = time.perf_counter()
        banks = []
        for tiles in tile_groups:
            proj, zs = None, []
            for _, f in self._batches(tiles):
                f = f.reshape(-1, f.shape[-1])
                if proj is None:
                    proj = (torch.randn(f.shape[1], self.proj_dim, generator=self.gen)
                            / math.sqrt(self.proj_dim)).to(self.device)
                zs.append(f @ proj)
            z = torch.cat(zs)
            del zs
            n = max(1, int(round(len(z) * self.coreset_ratio)))
            idx = torch.sort(greedy_coreset(z, n, self.gen)).values.to(self.device)
            del z
            P = None
            for s, f in self._batches(tiles):
                P = f.shape[1]
                lo, hi = s * P, (s + len(f)) * P
                sel = idx[(idx >= lo) & (idx < hi)] - lo
                banks.append(f.reshape(-1, f.shape[-1])[sel].clone())
        self.memory = torch.cat(banks)
        self.fit_seconds = time.perf_counter() - t0
        return self

    @torch.no_grad()
    def _knn(self, q, k, chunk=2048):
        """k nearest memory features for each row of q, in row chunks to bound memory."""
        ds, ids = [], []
        for s in range(0, len(q), chunk):
            d = torch.cdist(q[s:s + chunk], self.memory, compute_mode="use_mm_for_euclid_dist")
            d, i = d.topk(k, dim=1, largest=False)
            ds.append(d)
            ids.append(i)
        return torch.cat(ds), torch.cat(ids)

    @torch.no_grad()
    def predict(self, tiles):
        """Returns (tile_scores (N,), patch_maps (N, h, w)) as numpy arrays."""
        scores, maps = [], []
        for s in range(0, len(tiles), self.batch_size):
            f, (h, w) = self.extractor(torch.from_numpy(tiles[s:s + self.batch_size]).to(self.device))
            B, P, D = f.shape
            dist, nn_idx = self._knn(f.reshape(-1, D), max(self.k, 1))
            patch = dist[:, :self.k].mean(1).reshape(B, P)
            best = patch.argmax(1)
            s_star = patch[torch.arange(B), best]
            if self.reweight and len(self.memory) > 1:
                # eq. 7: down-weight if the matched memory feature sits in a dense region
                m_test = f[torch.arange(B), best]                       # (B, D)
                m_star = nn_idx.reshape(B, P, -1)[torch.arange(B), best, 0]
                b = min(self.b, len(self.memory))
                _, support = self._knn(self.memory[m_star], b)          # includes m_star itself
                d_sup = torch.linalg.vector_norm(m_test[:, None] - self.memory[support], dim=2)
                weight = 1 - torch.softmax(d_sup, dim=1)[:, 0]
                s_star = weight * s_star
            scores.append(s_star.cpu())
            maps.append(patch.reshape(B, h, w).cpu())
        return torch.cat(scores).numpy(), torch.cat(maps).numpy()
