"""Re-express probe results at the scene composition of the whole training set.

The validation split happens to contain fewer classes per image (share of present cells
0.689) than the training set as a whole (0.736), because the scene content changes between
flight segments.  The competition metric depends on that share, so every anchor used in
the Monte-Carlo model is re-weighted here: per-class IoU-when-present and per-class
false-alarm rate are measured on the validation predictions (after 2-fold cross-validated
minimum-area decoding) and combined with the per-class presence rate of all 4000 images.

    python code/analysis/reweight_study.py --pred runs/refine_hard8_long/val_pred [--no-decode]
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metric import cell_breakdown, competition_miou, confusion  # noqa: E402
from postproc_study import C, load, remove_small, tune  # noqa: E402


def presence(i):
    return np.bincount(cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0).ravel(), minlength=C) > 0


def reweighted(cms, p_all):
    """Score, X and FA at the class-presence rates `p_all` (per-class rates measured on `cms`)."""
    gt_n, pr_n = cms.sum(2), cms.sum(1)
    inter = np.diagonal(cms, axis1=1, axis2=2)
    iou = inter / np.maximum(gt_n + pr_n - inter, 1)
    present = gt_n > 0
    x_c = np.array([iou[present[:, c], c].mean() if present[:, c].any() else np.nan for c in range(C)])
    fa_c = np.array([(pr_n[~present[:, c], c] > 0).mean() if (~present[:, c]).any() else 0.0 for c in range(C)])
    score = np.nanmean((1 - p_all) * (1 - fa_c) + p_all * x_c)
    x = np.nansum(p_all * x_c) / p_all.sum()
    fa = ((1 - p_all) * fa_c).sum() / (1 - p_all).sum()
    return score, x, fa, x_c, fa_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--no-decode", action="store_true")
    args = ap.parse_args()
    ids = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{args.pred}/*.png"))
    with Pool(12) as pool:
        pairs = pool.map(load, [(args.pred, i) for i in ids])
        p_all = np.stack(pool.map(presence, range(4000))).mean(0)
    raw = np.stack([confusion(p, g) for p, g in pairs])
    half = len(pairs) // 2
    dec = []
    for tr, te in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
        t = np.zeros(C, dtype=np.int64) if args.no_decode else tune(pairs[tr])
        dec.append((te.start or 0, np.stack([confusion(remove_small(p, t), g) for p, g in pairs[te]])))
    dec = np.concatenate([c for _, c in sorted(dec, key=lambda z: z[0])])
    for name, cms in (("argmax", raw), ("min-area decoded (2-fold CV)", dec)):
        b = cell_breakdown(cms)
        s, x, fa, x_c, fa_c = reweighted(cms, p_all)
        print(f"{name}:")
        print("   validation composition (p %.3f): score %.4f  X %.4f  FA %.4f" % (b["p_present"], competition_miou(cms), b["iou_when_present"], b["false_alarm_rate"]))
        print("   training-set composition (p %.3f): score %.4f  X %.4f  FA %.4f" % (p_all.mean(), s, x, fa))
        print("   per-class X :", np.round(x_c, 2).tolist())
        print("   per-class FA:", np.round(fa_c, 2).tolist())
    print("per-class presence, all training images:", np.round(p_all, 2).tolist())


if __name__ == "__main__":
    main()
