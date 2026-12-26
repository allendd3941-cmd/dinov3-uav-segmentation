"""Where is the detail error?  Splits every validation image into three regions from the ground truth alone:

  speckle   : neighbourhoods where the label changes at almost every pixel (foliage seen against another class)
  edge band : within 2 px of a class boundary, outside speckle
  interior  : everything else

and reports the competition score when the prediction is replaced by the ground truth in one region
("fixed") or everywhere except one region ("only errors left").

    python code/analysis/detail_regions.py --pred runs/vitl_e80_s15ft_ms_f4/val_pred
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metric import competition_miou, confusion  # noqa: E402

NAMES = ["speckle", "edge band", "interior"]


def regions(g):
    b = np.zeros(g.shape, bool)                                  # pixel has a 4-neighbour of another class
    b[:, 1:] |= g[:, 1:] != g[:, :-1]
    b[:, :-1] |= g[:, 1:] != g[:, :-1]
    b[1:] |= g[1:] != g[:-1]
    b[:-1] |= g[1:] != g[:-1]
    dens = cv2.boxFilter(b.astype(np.float32), -1, (7, 7), normalize=True)
    speckle = dens > 0.4
    band = cv2.dilate(b.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~speckle
    return [speckle, band, ~speckle & ~band], b


def one(path):
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    regs, b = regions(g)
    err = p != g
    out = [confusion(p, g)]
    for r in regs:
        out.append(confusion(np.where(r, g, p), g))               # this region fixed
        out.append(confusion(np.where(r, p, g), g))               # only this region's errors left
    stats = [(r.mean(), err[r].mean() if r.any() else 0.0, (err & r).sum() / max(1, err.sum())) for r in regs]
    return out, stats, b.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    files = sorted(glob.glob(f"{args.pred}/*.png"))
    with Pool(16) as pool:
        res = pool.map(one, files, chunksize=8)
    cms = [np.stack([r[0][k] for r in res]) for k in range(7)]
    st = np.array([r[1] for r in res]).mean(0)
    print(f"{len(files)} images | prediction {competition_miou(cms[0]):.4f} | boundary pixels {np.mean([r[2] for r in res]):.3f}")
    for k, n in enumerate(NAMES):
        print(f"{n:10s}: share of pixels {st[k, 0]:.3f}  pixel error rate {st[k, 1]:.3f}  share of all wrong pixels {st[k, 2]:.3f} | "
              f"fixed -> {competition_miou(cms[1 + 2 * k]):.4f} | only its errors left -> {competition_miou(cms[2 + 2 * k]):.4f}")


if __name__ == "__main__":
    main()
