"""Training-free test: can local class colour models, built from the network's own prediction, correct the speckle
pixels?  (speckle_pairs.py: at most of the network's speckle errors, the pixel's colour is nearest to the local
mean colour of the *true* class - with means taken from the ground truth.  Here no ground truth is used.)

For every class c and pixel x, from the soft prediction q of the network inside a k x k window (pixel left out):
    mu_c  = sum(q_c * colour) / sum(q_c)                  local mean colour of class c
    var_c = sum(q_c * |colour - mu_c|^2) / sum(q_c) / 3   local colour variance of class c (floored)
    ll_c  = -|colour(x) - mu_c|^2 / (2 var_c) - 1.5 log var_c
New logits = log q + beta * ll, softmax, optionally iterated (the refined q gives better colour models).

Parameters are chosen on half of the validation blocks and reported on the other half.

    python code/analysis/colour_refine.py --prob runs/vitl_pl1_ms_f4/val_prob
"""
import argparse
import glob
import itertools
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detail_regions import regions  # noqa: E402
from metric import per_image_iou  # noqa: E402

NAMES = ["speckle", "edge", "interior"]


def box(t, k):
    return F.avg_pool2d(t, k, stride=1, padding=k // 2, count_include_pad=False) * (k * k)


def refine(q, x, k, beta, iters, vfloor, space="rgb"):
    """q: (C, H, W) probabilities, x: (3, H, W) colour in [0, 1] -> refined probabilities."""
    logp = torch.log(q + 1e-4)
    x2 = (x * x).sum(0, keepdim=True)
    for _ in range(iters):
        n = box(q[None], k)[0] - q                                             # (C, H, W), pixel left out
        s = box((q[:, None] * x[None]).flatten(0, 1)[None], k)[0].view(q.shape[0], 3, *q.shape[1:]) - q[:, None] * x[None]
        s2 = box((q * x2)[None], k)[0] - q * x2
        nn = n.clamp(min=1e-3)
        mu = s / nn[:, None]
        var = ((s2 / nn - (mu * mu).sum(1)) / 3).clamp(min=vfloor)
        d2 = ((x[None] - mu) ** 2).sum(1)
        ll = -d2 / (2 * var) - 1.5 * torch.log(var)
        ll = torch.where(n > 0.5, ll, ll.new_full((), -50.0))                  # no colour model for an absent class
        q = torch.softmax(logp + beta * ll, 0)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True)
    ap.add_argument("--n", type=int, default=0, help="use only the first N images (quick run)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    ids = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{args.prob}/*.npy"))
    if args.n:
        ids = ids[:: max(1, len(ids) // args.n)]
    grid = [dict(k=k, beta=b, iters=it, vfloor=vf) for k, b, it, vf in itertools.product([5, 9, 15], [0.1, 0.25, 0.5], [1, 3], [1e-3, 4e-3])]
    err = np.zeros((len(grid) + 1, len(ids), 3))
    cnt = np.zeros((len(ids), 3))
    score = np.zeros((len(grid) + 1, len(ids)))
    for j, i in enumerate(ids):
        g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
        x = torch.from_numpy(cv2.cvtColor(cv2.imread(f"UAV_dataset/train/imgs/{i}.png"), cv2.COLOR_BGR2RGB)).to(dev).permute(2, 0, 1).float() / 255
        q0 = torch.from_numpy(np.load(f"{args.prob}/{i}.npy")).to(dev).float() / 255
        q0 = q0 / q0.sum(0, keepdim=True).clamp(min=1e-6)
        regs = regions(g)[0]
        cnt[j] = [r.sum() for r in regs]
        preds = [q0.argmax(0)] + [refine(q0, x, **p).argmax(0) for p in grid]
        for m, pr in enumerate(preds):
            pr = pr.cpu().numpy().astype(np.uint8)
            err[m, j] = [(pr[r] != g[r]).sum() for r in regs]
            score[m, j] = np.mean(per_image_iou(pr, g))
        if (j + 1) % 100 == 0:
            print(f"{j + 1}/{len(ids)} images", flush=True)
    blocks = np.array(ids) // 20
    a, b = blocks % 2 == 0, blocks % 2 == 1                                    # choose on a, report on b
    rate = lambda m, sel: err[m, sel].sum(0) / cnt[sel].sum(0)
    print(f"{args.prob}: {len(ids)} validation images; parameters chosen on {a.sum()} images, reported on the other {b.sum()}")
    print(f"{'setting':44s} | chosen-on half: speckle  score | reported half: " + " ".join(f"{n:>8s}" for n in NAMES) + "    score")
    order = np.argsort(-score[1:, a].mean(1))
    for m in [0] + [o + 1 for o in order[:8]] + [order[-1] + 1]:
        name = "network (argmax)" if m == 0 else str(grid[m - 1])
        ra, rb = rate(m, a), rate(m, b)
        print(f"{name:44s} |                 {ra[0]:.4f}  {score[m, a].mean():.4f} |                " + " ".join(f"{v:8.4f}" for v in rb) + f"   {score[m, b].mean():.4f}")


if __name__ == "__main__":
    main()
