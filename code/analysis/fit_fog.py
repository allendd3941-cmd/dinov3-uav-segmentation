"""Fit the synthetic dust / fog parameter ranges to the unlabeled test images.

For a sample of training images, haze is synthesised with candidate (beta, gain) ranges and
the global image statistics are compared with those of the real test blocks
(4800-4899 dust, 4900-4999 fog).  The candidate with the smallest quantile mismatch wins.
Only image statistics of the test set are used - no labels.
"""
import itertools
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import fog_aug  # noqa: E402
from eda_stats import FEATURE_NAMES, image_stats_arr  # noqa: E402

cv2.setNumThreads(2)
FEATS = ["gray_mean", "gray_std", "sat_mean", "dark_mean", "dark_p10", "lap_abs", "gray_p1", "gray_p99", "r", "g", "b", "top_mean", "bot_mean", "top_std", "bot_std"]


def mismatch(syn, real):
    """Mean absolute difference of the 10/50/90% quantiles, in units of the real spread."""
    idx = [FEATURE_NAMES.index(f) for f in FEATS]
    q = [10, 50, 90]
    a, b = np.percentile(syn[:, idx], q, axis=0), np.percentile(real[:, idx], q, axis=0)
    return float(np.mean(np.abs(a - b) / (real[:, idx].std(0) + 1e-6)))


def main():
    rng = np.random.RandomState(0)
    st = np.load("runs/eda/stats.npz", allow_pickle=True)
    te = st["te_feat"]
    real = {"dust": te[800:900], "fog": te[900:1000]}
    disp = np.load("runs/cache/disp_train.npy", mmap_mode="r")
    ids = rng.choice(4000, 160, replace=False)
    imgs = {int(i): cv2.resize(cv2.imread(f"UAV_dataset/train/imgs/{i}.png"), (400, 300), interpolation=cv2.INTER_AREA) for i in ids}
    grid = {
        "dust": list(itertools.product([0.005, 0.01, 0.02, 0.04], [0.06, 0.12, 0.25], [(0.7, 1.0), (0.85, 1.1), (1.0, 1.25)])),
        "fog": list(itertools.product([0.02, 0.04, 0.08, 0.15], [0.3, 0.6, 1.2, 2.5], [(0.7, 0.95), (0.85, 1.05), (1.0, 1.2)])),
    }
    for kind in ("dust", "fog"):
        res = []
        for lo, hi, gain in grid[kind]:
            if lo >= hi:
                continue
            fog_aug.BETA[kind], fog_aug.GAIN[kind] = (lo, hi), gain
            r = np.random.RandomState(1)
            syn = np.stack([image_stats_arr(fog_aug.apply_haze(imgs[i], np.asarray(disp[i], dtype=np.float32), fog_aug.sample_params(kind, r))) for i in imgs])
            res.append((mismatch(syn, real[kind]), lo, hi, gain))
        res.sort()
        clean = np.stack([image_stats_arr(imgs[i]) for i in imgs])
        print(f"{kind}: mismatch of clean train images = {mismatch(clean, real[kind]):.3f}")
        for m, lo, hi, gain in res[:4]:
            print(f"   beta [{lo}, {hi}] gain {gain}: mismatch {m:.3f}")
        print(f"   worst candidate: {res[-1][0]:.3f}")


if __name__ == "__main__":
    main()
