"""Where is the score lost?  IoU of the present (image, class) cells by ground-truth area.

    python code/analysis/size_study.py --pred runs/refine_hard8_long/val_pred runs/refine_oracle/val_pred
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metric import confusion  # noqa: E402
from postproc_study import load  # noqa: E402

BINS = [1, 50, 200, 1000, 5000, 20000, 10 ** 9]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True)
    args = ap.parse_args()
    for d in args.pred:
        ids = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{d}/*.png"))
        with Pool(12) as pool:
            pairs = pool.map(load, [(d, i) for i in ids])
        cms = np.stack([confusion(p, g) for p, g in pairs])
        gt_n, pr_n = cms.sum(2), cms.sum(1)
        inter = np.diagonal(cms, axis1=1, axis2=2)
        iou = inter / np.maximum(gt_n + pr_n - inter, 1)
        present = gt_n > 0
        print(d, "| present cells:", int(present.sum()), "| mean IoU %.4f" % iou[present].mean())
        print("   GT area (px)      share of present cells   mean IoU   share of the total IoU deficit")
        deficit = (1 - iou[present]).sum()
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = present & (gt_n >= lo) & (gt_n < hi)
            print("   %6d - %-9s %8.3f %20.3f %14.3f" % (lo, "inf" if hi > 10 ** 8 else hi, m.sum() / present.sum(), iou[m].mean(), (1 - iou[m]).sum() / deficit))


if __name__ == "__main__":
    main()
