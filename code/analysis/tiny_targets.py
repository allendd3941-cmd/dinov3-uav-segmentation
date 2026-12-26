"""What are the tiny targets?  (image, class) pairs whose ground-truth area is below 200 px lose ~0.07 of the score.

For every such pair on the validation predictions of a run: class, number of connected components,
size of the largest component, whether it touches the image border, which class surrounds it, and how
the model responded (predicted area of that class, IoU).

    python code/analysis/tiny_targets.py --pred runs/vitl_f4/val_pred
"""
import argparse
import glob
import os
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np

C = 16
BINS = [(1, 50), (50, 200), (200, 1000)]


def one(path):
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    h, w = g.shape
    rows = []
    for c in range(C):
        m = g == c
        a = int(m.sum())
        if a == 0 or a >= BINS[-1][1]:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        ys, xs = np.nonzero(m)
        border = bool((ys.min() <= 1) or (xs.min() <= 1) or (ys.max() >= h - 2) or (xs.max() >= w - 2))
        ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
        nb = int(np.bincount(g[ring], minlength=C).argmax()) if ring.any() else -1
        pm = p == c
        inter, pa = int((pm & m).sum()), int(pm.sum())
        rows.append((i, c, a, n - 1, int(areas.max()), border, nb, pa, inter / (a + pa - inter),
                     int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    files = sorted(glob.glob(f"{args.pred}/*.png"))
    with Pool(16) as pool:
        rows = [r for rs in pool.map(one, files, chunksize=8) for r in rs]
    r = np.array([x[:6] + x[6:8] + x[9:] for x in rows], dtype=np.int64)
    iou = np.array([x[8] for x in rows])
    n_cells = len(files) * C
    print(f"{len(files)} images; {len(rows)} (image, class) pairs below {BINS[-1][1]} px")
    for lo, hi in BINS:
        k = (r[:, 2] >= lo) & (r[:, 2] < hi)
        s = r[k]
        print(f"\n== ground-truth area {lo}-{hi} px: {k.sum()} pairs ({k.sum() / n_cells:.3f} of all cells), mean IoU {iou[k].mean():.3f}, "
              f"score lost {(1 - iou[k]).sum() / n_cells:.4f}")
        print(f"   components: median {np.median(s[:, 3]):.0f}, one component {np.mean(s[:, 3] == 1):.2f}; largest component holds "
              f"{np.mean(s[:, 4] / s[:, 2]):.2f} of the area; bbox median {np.median(s[:, 8]):.0f} x {np.median(s[:, 9]):.0f} px (h x w)")
        print(f"   touches the image border: {np.mean(s[:, 5]):.2f} | IoU border {iou[k][s[:, 5] == 1].mean():.3f} vs interior "
              f"{iou[k][s[:, 5] == 0].mean():.3f}")
        print(f"   model predicts the class somewhere: {np.mean(s[:, 7] > 0):.2f}; hit (IoU > 0): {np.mean(iou[k] > 0):.2f}; "
              f"IoU > 0.3: {np.mean(iou[k] > 0.3):.2f}; median predicted area when predicted {np.median(s[s[:, 7] > 0, 7]) if (s[:, 7] > 0).any() else 0:.0f}")
        print("   by class (n, mean IoU, share touching border, most common surrounding class):")
        for c in range(C):
            kc = s[:, 1] == c
            if kc.sum() >= 5:
                nb = Counter(s[kc, 6].tolist()).most_common(2)
                print(f"     class {c:2d}: n {kc.sum():4d}  IoU {iou[k][kc].mean():.3f}  border {np.mean(s[kc, 5]):.2f}  "
                      f"one-comp {np.mean(s[kc, 3] == 1):.2f}  around {nb}")


if __name__ == "__main__":
    main()
