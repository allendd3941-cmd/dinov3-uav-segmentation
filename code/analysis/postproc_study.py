"""How much does metric-aware decoding recover?  (CPU study on saved validation predictions)

The competition metric gives 1.0 to an (image, class) cell when the class is absent in both
ground truth and prediction, and 0.0 when the prediction contains even one stray pixel of an
absent class.  This script tunes, per class, a minimum predicted area below which the class is
removed from the image (its pixels take the nearest remaining label), using 2-fold
cross-validation over the validation images so the reported gain is not tuned on itself.

    python code/analysis/postproc_study.py --pred runs/refine_hard8/val_pred
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metric import breakdown, competition_miou, confusion, iou_from_confusion  # noqa: E402

cv2.setNumThreads(1)
C = 16
THRESHOLDS = [0, 3, 6, 12, 25, 50, 100, 200, 400, 800, 1600]


def remove_small(pred, min_area):
    """Drop every class whose predicted area is below its threshold; fill with the nearest kept label."""
    areas = np.bincount(pred.ravel(), minlength=C)
    drop = [c for c in range(C) if 0 < areas[c] < min_area[c]]
    if not drop:
        return pred
    bad = np.isin(pred, drop)
    _, lab = cv2.distanceTransformWithLabels(bad.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    # label image indexes the nearest zero (= kept) pixel; map label ids back to pixel classes
    ids = np.zeros(lab.max() + 1, dtype=np.uint8)
    ids[lab[~bad]] = pred[~bad]
    out = pred.copy()
    out[bad] = ids[lab[bad]]
    return out


def load(args):
    pred_dir, i = args
    return cv2.imread(f"{pred_dir}/{i}.png", 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)


def score(pairs, min_area):
    return np.stack([confusion(remove_small(p, min_area), g) for p, g in pairs])


def tune(pairs):
    """Greedy per-class threshold search using the per-cell approximation, then exact scoring."""
    pred_area = np.stack([np.bincount(p.ravel(), minlength=C) for p, _ in pairs])
    gt_area = np.stack([np.bincount(g.ravel(), minlength=C) for _, g in pairs])
    iou = np.stack([iou_from_confusion(confusion(p, g)) for p, g in pairs])
    best = np.zeros(C, dtype=np.int64)
    for c in range(C):
        gains = []
        for t in THRESHOLDS:
            sel = (pred_area[:, c] > 0) & (pred_area[:, c] < t)
            # removing class c: an absent class goes 0 -> 1, a present class loses its IoU
            gains.append(np.where(gt_area[sel, c] == 0, 1.0, -iou[sel, c]).sum())
        best[c] = THRESHOLDS[int(np.argmax(gains))]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    ids = sorted(int(os.path.basename(p)[:-4]) for p in glob.glob(f"{args.pred}/*.png"))
    with Pool(6) as pool:
        pairs = pool.map(load, [(args.pred, i) for i in ids], chunksize=8)
    base = np.stack([confusion(p, g) for p, g in pairs])
    b = breakdown(base)
    print("baseline comp %.4f | mean false-alarm rate %.3f | mean miss rate %.3f | IoU when present %.3f" % (
        competition_miou(base), np.nanmean(b["false_alarm_rate"]), np.nanmean(b["miss_rate"]), np.nanmean(b["iou_when_present"])))
    # what the score would be with no false alarms at all (upper bound of this kind of decoding)
    cells = np.stack([iou_from_confusion(c) for c in base])
    gt_px, pr_px = base.sum(2), base.sum(1)
    no_fa = cells.copy()
    no_fa[(gt_px == 0) & (pr_px > 0)] = 1.0
    print("score if every false alarm were removed (upper bound): %.4f" % no_fa.mean())
    half = len(pairs) // 2
    folds = [(pairs[:half], pairs[half:]), (pairs[half:], pairs[:half])]
    cv = []
    for tr, te in folds:
        t = tune(tr)
        cv.append((competition_miou(score(te, np.zeros(C))), competition_miou(score(te, t)), t))
    for b0, b1, t in cv:
        print("fold: %.4f -> %.4f  thresholds %s" % (b0, b1, t.tolist()))
    print("cross-validated gain from min-area decoding: %+.4f" % np.mean([b1 - b0 for b0, b1, _ in cv]))


if __name__ == "__main__":
    main()
