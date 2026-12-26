"""Validation score as a function of the distance (in frames) to the nearest training frame.

The images form a continuous flight: the class-area histogram of two frames drifts apart smoothly with their
distance (L1 0.51 at 1 frame, 0.92 at 20 frames, 0.98 for random pairs).  The validation fold consists of 20-frame
blocks with training blocks on both sides, so a validation frame is 1-10 frames away from a training frame.
Test images are (probably) much further from any training frame.

    python code/analysis/val_distance.py --pred runs/vitl_pl1_ms_f4/val_pred
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metric import competition_miou, confusion, per_image_iou  # noqa: E402


def one(path):
    cv2.setNumThreads(1)
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    return i, float(np.mean(per_image_iou(p, g))), confusion(p, g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    with Pool(12) as pool:
        res = pool.map(one, sorted(glob.glob(f"{args.pred}/*.png")), chunksize=8)
    ids = np.array([r[0] for r in res]); s = np.array([r[1] for r in res]); cms = np.stack([r[2] for r in res])
    pos = ids % 20
    dist = np.minimum(pos, 19 - pos) + 1                           # frames to the nearest training frame
    print(f"{len(ids)} images, score {s.mean():.4f}")
    print("distance  n   score   (competition score of the group)")
    for d in range(1, 11):
        m = dist == d
        print(f"{d:8d} {m.sum():3d}  {s[m].mean():.4f}  {competition_miou(cms[m]):.4f}")
    for name, m in [("distance 1-2", dist <= 2), ("distance 3-5", (dist >= 3) & (dist <= 5)), ("distance 6-10", dist >= 6)]:
        print(f"{name:14s} n={m.sum():3d} score {s[m].mean():.4f} +- {s[m].std() / np.sqrt(m.sum()):.4f}")
    # paired trend inside each block: slope of the score against the distance, block effects removed
    blk = ids // 20
    r = s - np.array([s[blk == b].mean() for b in blk])
    x = dist - dist.mean()
    slope = (x * r).sum() / (x * x).sum()
    boot = []
    rng = np.random.RandomState(0)
    ub = np.unique(blk)
    for _ in range(2000):
        pick = rng.choice(ub, len(ub))
        idx = np.concatenate([np.nonzero(blk == b)[0] for b in pick])
        boot.append((x[idx] * r[idx]).sum() / (x[idx] * x[idx]).sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"slope of the score per frame of distance (block means removed): {slope:+.5f}  (95% interval {lo:+.5f} .. {hi:+.5f})")
    print(f"score at distance 1: {s[dist == 1].mean():.4f}; at distance 10: {s[dist == 10].mean():.4f}")


if __name__ == "__main__":
    main()
