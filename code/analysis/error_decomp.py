"""Where does a model lose score?  Splits the validation error into semantic and detail parts.

For every 8x8 cell compare the majority class of the prediction and of the ground truth.
  * "detail fixed": inside cells whose majority class is correct, replace the prediction by the ground truth
  * "semantics fixed": inside cells whose majority class is wrong, replace the prediction by the ground truth
Also reports IoU-when-present by object size.

    python code/analysis/error_decomp.py --pred runs/vitb_f4/val_pred
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metric import cell_breakdown, competition_miou, confusion  # noqa: E402

C = 16


def majority(lab, s=8):
    h, w = lab.shape
    onehot = (lab[..., None] == np.arange(C)).reshape(h // s, s, w // s, s, C).sum(axis=(1, 3))
    return onehot.argmax(-1)


def one(path):
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    ok = np.repeat(np.repeat(majority(p) == majority(g), 8, 0), 8, 1)
    return confusion(p, g), confusion(np.where(ok, g, p), g), confusion(np.where(ok, p, g), g), ok.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    with Pool(12) as pool:
        r = pool.map(one, sorted(glob.glob(f"{args.pred}/*.png")), chunksize=8)
    for name, k in (("prediction", 0), ("detail fixed (errors left: wrong cells)", 1), ("semantics fixed (errors left: inside correct cells)", 2)):
        cms = np.stack([x[k] for x in r])
        b = cell_breakdown(cms)
        print("%-52s comp %.4f  X %.4f  FA %.4f  miss %.4f" % (name, competition_miou(cms), b["iou_when_present"], b["false_alarm_rate"], b["miss_rate"]))
    print("share of cells with correct majority class: %.4f" % np.mean([x[3] for x in r]))
    cms = np.stack([x[0] for x in r])
    gt_n, pr_n = cms.sum(2), cms.sum(1)
    inter = np.diagonal(cms, axis1=1, axis2=2)
    iou = inter / np.maximum(gt_n + pr_n - inter, 1)
    print("IoU when present by ground-truth area (share of present cells, mean IoU, lost score per cell of the whole metric):")
    edges = [1, 50, 200, 1000, 5000, 20000, 100000, 480001]
    n_cells = cms.shape[0] * C
    for a, b_ in zip(edges[:-1], edges[1:]):
        m = (gt_n >= a) & (gt_n < b_)
        print("   %6d-%6d px: %.3f  IoU %.3f  loss %.4f" % (a, b_, m.sum() / (gt_n > 0).sum(), iou[m].mean(), (1 - iou[m]).sum() / n_cells))
    fa = (gt_n == 0) & (pr_n > 0)
    print("   false alarms: loss %.4f" % (fa.sum() / n_cells))


if __name__ == "__main__":
    main()
