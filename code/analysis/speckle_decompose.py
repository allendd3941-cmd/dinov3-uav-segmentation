"""Split the errors inside the speckle regions into two kinds (validation predictions vs ground truth):

  wrong class set  : the predicted class does not occur in the 7x7 ground-truth neighbourhood of the pixel
                     (a semantic mistake: the model thinks something else is there)
  wrong arrangement: the predicted class does occur in the neighbourhood, but not at this pixel
                     (the model knows which classes are interleaved, not which pixel is which)

and compare with two references that know the local class mix but not the arrangement: the majority class of the
7x7 neighbourhood, and the label 4 px to the left.

    python code/analysis/speckle_decompose.py --pred runs/vitb_f4/val_pred runs/vitl_s20ft_f4/val_pred
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detail_regions import regions  # noqa: E402


def one(path):
    cv2.setNumThreads(1)
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    sp = regions(g)[0][0]
    cnt = np.stack([cv2.boxFilter((g == c).astype(np.float32), -1, (7, 7), normalize=False) for c in range(16)])
    present = np.take_along_axis(cnt, p[None].astype(np.int64), 0)[0] > 0.5       # predicted class occurs in the GT window
    cnt -= np.arange(16)[:, None, None] == g[None]
    maj = cnt.argmax(0)
    err = (p != g) & sp
    n = sp.sum()
    return n, (err & ~present).sum(), (err & present).sum(), ((maj != g) & sp).sum(), ((np.roll(g, 4, 1) != g) & sp).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True)
    args = ap.parse_args()
    print(f"{'prediction':42s} {'speckle error':>13s} {'wrong class set':>16s} {'wrong arrangement':>18s}")
    for d in args.pred:
        with Pool(10) as pool:
            r = np.array(pool.map(one, sorted(glob.glob(f"{d}/*.png")), chunksize=8), float).sum(0)
        print(f"{d:42s} {(r[1] + r[2]) / r[0]:13.4f} {r[1] / r[0]:16.4f} {r[2] / r[0]:18.4f}")
    print(f"{'reference: 7x7 majority class':42s} {r[3] / r[0]:13.4f}\n{'reference: label 4 px to the left':42s} {r[4] / r[0]:13.4f}")


if __name__ == "__main__":
    main()
