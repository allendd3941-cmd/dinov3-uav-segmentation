"""Where does the gap between training images and validation images come from?

The same model is run on images it was trained on (infer.py --train-view) and on the validation images.  For both
sets the score loss (1 - score) is split per class into three parts that add up exactly:

  false alarm   the class is absent in the ground truth but predicted somewhere        (cell score 0 instead of 1)
  miss          the class is present but no predicted pixel of it hits the ground truth (cell IoU 0)
  overlap       the class is present and found, but the IoU is below 1                  (1 - IoU)

and, for the cells that are present, by the size of the ground-truth region.

    python code/analysis/class_gap.py --train runs/vitb_b2_e80_f4/trainview_pred --val runs/vitb_b2_e80_f4/val_pred
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2
import numpy as np

SIZES = [0, 50, 200, 1000, 5000, 20000, 1e9]


def one(path):
    cv2.setNumThreads(1)
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    k = np.bincount(g.ravel().astype(np.int64) * 16 + p.ravel(), minlength=256).reshape(16, 16)
    inter, gt, pr = np.diag(k), k.sum(1), k.sum(0)
    return inter, gt, pr


def parts(pred_dir):
    with Pool(10) as pool:
        r = np.array(pool.map(one, sorted(glob.glob(f"{pred_dir}/*.png")), chunksize=8), float)   # (N, 3, 16)
    inter, gt, pr = r[:, 0], r[:, 1], r[:, 2]
    union = gt + pr - inter
    present = gt > 0
    fa = (~present) & (pr > 0)
    miss = present & (inter == 0)
    found = present & (inter > 0)
    iou = np.where(found, inter / np.maximum(union, 1), 0.0)
    n = present.size
    loss = {"false alarm": fa.sum(0) / n, "miss": miss.sum(0) / n, "overlap": (found * (1 - iou)).sum(0) / n}
    size = np.digitize(gt, SIZES) - 1
    by_size = [((miss | found) & (size == b), ((miss + found * (1 - iou)) * (size == b)).sum() / n) for b in range(len(SIZES) - 1)]
    stats = {"present": present.mean(0), "iou_present": (iou * present).sum(0) / np.maximum(present.sum(0), 1),
             "miss_rate": miss.sum(0) / np.maximum(present.sum(0), 1), "fa_rate": fa.sum(0) / np.maximum((~present).sum(0), 1)}
    return loss, [(m.sum() / n, l) for m, l in by_size], stats, len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="predictions for training images (infer.py --train-view)")
    ap.add_argument("--val", required=True, help="predictions for validation images")
    args = ap.parse_args()
    (lt, st, tt, nt), (lv, sv, tv, nv) = parts(args.train), parts(args.val)
    tot = lambda l: sum(v.sum() for v in l.values())
    print(f"training images: {nt}, score {1 - tot(lt):.4f} | validation images: {nv}, score {1 - tot(lv):.4f} | gap {tot(lv) - tot(lt):.4f}")
    print("\nscore loss by kind of error (training images / validation images / gap):")
    for k in lt:
        print(f"  {k:12s} {lt[k].sum():.4f} / {lv[k].sum():.4f} / {lv[k].sum() - lt[k].sum():+.4f}")
    print("\nscore loss of the present classes by size of the ground-truth region (share of all cells: training / validation; loss: training / validation / gap):")
    for b in range(len(SIZES) - 1):
        name = f"{SIZES[b]:.0f}-{SIZES[b + 1]:.0f} px" if SIZES[b + 1] < 1e8 else f">{SIZES[b]:.0f} px"
        print(f"  {name:>16s}  cells {st[b][0]:.3f} / {sv[b][0]:.3f}   loss {st[b][1]:.4f} / {sv[b][1]:.4f} / {sv[b][1] - st[b][1]:+.4f}")
    print("\nper class (validation unless noted):")
    print(f"{'class':>5s} {'present':>8s} {'IoU present (train)':>20s} {'IoU present':>12s} {'miss rate (train)':>18s} {'miss rate':>10s} {'FA rate':>8s} | loss: {'FA':>7s} {'miss':>7s} {'overlap':>8s} | {'gap FA':>7s} {'gap miss':>9s} {'gap overlap':>12s}")
    for c in range(16):
        print(f"{c:5d} {tv['present'][c]:8.3f} {tt['iou_present'][c]:20.3f} {tv['iou_present'][c]:12.3f} {tt['miss_rate'][c]:18.3f} {tv['miss_rate'][c]:10.3f} {tv['fa_rate'][c]:8.3f} |"
              f"       {lv['false alarm'][c]:7.4f} {lv['miss'][c]:7.4f} {lv['overlap'][c]:8.4f} | {lv['false alarm'][c] - lt['false alarm'][c]:+7.4f} {lv['miss'][c] - lt['miss'][c]:+9.4f} {lv['overlap'][c] - lt['overlap'][c]:+12.4f}")


if __name__ == "__main__":
    main()
