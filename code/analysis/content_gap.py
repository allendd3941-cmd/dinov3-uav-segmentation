"""Is the validation -> leaderboard gap explained by image content (how much foliage speckle / how many small
classes an image has) rather than by a domain shift?

Label-free on the test set: every feature is computed from the predicted masks.  A linear model is fitted on the
validation fold (per-image competition score ~ content features of the prediction, cross-validated over 20-frame
blocks) and then applied to the test predictions of the same model.

    python code/analysis/content_gap.py --val runs/vitl_pl1_ms_f4/val_pred --test runs/sub05_vitl_pl1/masks
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from detail_regions import regions  # noqa: E402
from metric import per_image_iou  # noqa: E402

FEATS = ["speckle fraction", "edge-band fraction", "classes predicted", "classes < 200 px", "classes 200-1000 px"]


def feats(p):
    (sp, band, _), _ = regions(p)
    area = np.bincount(p.ravel(), minlength=16)
    return [sp.mean(), band.mean(), (area > 0).sum(), ((area > 0) & (area < 200)).sum(), ((area >= 200) & (area < 1000)).sum()]


def one(path):
    cv2.setNumThreads(1)
    i = int(os.path.basename(path)[:-4])
    p = cv2.imread(path, 0)
    gt = f"UAV_dataset/train/masks/{i}.png"
    score, gsp = np.nan, np.nan
    if os.path.exists(gt):
        g = cv2.imread(gt, 0)
        score = float(np.mean(per_image_iou(p, g)))
        gsp = regions(g)[0][0].mean()
    return i, feats(p), score, gsp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    args = ap.parse_args()
    with Pool(12) as pool:
        v = pool.map(one, sorted(glob.glob(f"{args.val}/*.png")), chunksize=8)
        t = pool.map(one, sorted(glob.glob(f"{args.test}/*.png")), chunksize=8)
    vi, vx, vy, vg = np.array([r[0] for r in v]), np.array([r[1] for r in v], float), np.array([r[2] for r in v]), np.array([r[3] for r in v])
    ti, tx = np.array([r[0] for r in t]), np.array([r[1] for r in t], float)
    print(f"validation: {len(vi)} images, score {vy.mean():.4f}; speckle fraction of prediction vs ground truth: "
          f"{vx[:, 0].mean():.4f} vs {vg.mean():.4f}, r = {np.corrcoef(vx[:, 0], vg)[0, 1]:.3f}")

    def fit(x, y):
        return np.linalg.lstsq(np.c_[np.ones(len(x)), x], y, rcond=None)[0]

    def pred(w, x):
        return np.c_[np.ones(len(x)), x] @ w

    blocks = vi // 20                                                # cross-validation over 20-frame blocks
    ub = np.unique(blocks)
    cv = np.zeros(len(vy))
    for k in range(5):
        te = np.isin(blocks, ub[k::5])
        cv[te] = pred(fit(vx[~te], vy[~te]), vx[te])
    print(f"per-image score ~ content features: cross-validated R^2 = {1 - ((vy - cv) ** 2).sum() / ((vy - vy.mean()) ** 2).sum():.3f}")
    w = fit(vx, vy)
    print("coefficients: intercept %.4f, " % w[0] + ", ".join(f"{n} {c:+.4f}" for n, c in zip(FEATS, w[1:])))
    print(f"{'group':28s} {'n':>5s} " + " ".join(f"{n[:18]:>18s}" for n in FEATS) + f" {'predicted score':>16s}")
    print(f"{'validation (fold 4)':28s} {len(vi):5d} " + " ".join(f"{m:18.4f}" for m in vx.mean(0)) + f" {pred(w, vx).mean():16.4f}  (actual {vy.mean():.4f})")
    tp = pred(w, tx)
    groups = [("test 4000-4199", 4000, 4200), ("test 4200-4399", 4200, 4400), ("test 4400-4599", 4400, 4600), ("test 4600-4799", 4600, 4800),
              ("test 4800-4899 (dust)", 4800, 4900), ("test 4900-4999 (fog)", 4900, 5000), ("test, all", 4000, 5000)]
    for name, a, b in groups:
        m = (ti >= a) & (ti < b)
        print(f"{name:28s} {m.sum():5d} " + " ".join(f"{x:18.4f}" for x in tx[m].mean(0)) + f" {tp[m].mean():16.4f}")
    for lo in range(0, 4000, 800):                                   # validation images by id range, for reference
        m = (vi >= lo) & (vi < lo + 800)
        if m.any():
            print(f"{'validation ids %d-%d' % (lo, lo + 799):28s} {m.sum():5d} " + " ".join(f"{x:18.4f}" for x in vx[m].mean(0)) + f" {pred(w, vx[m]).mean():16.4f}  (actual {vy[m].mean():.4f})")


if __name__ == "__main__":
    main()
