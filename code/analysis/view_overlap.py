"""Does the dataset reuse camera views?  (labels of the training set only)

For every training mask, find the most similar *other* training mask (pixel agreement at
1/8 resolution), overall and restricted to other weather blocks.  If views repeat, a model
that has seen one weather version of a view has effectively seen the labels of the others.

    python code/analysis/view_overlap.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cascade_probe import C, CACHE  # noqa: E402


def main():
    f4 = np.load(f"{CACHE}/frac4.npy")
    maj = f4.reshape(4000, 75, 2, 100, 2, C).sum(axis=(2, 4), dtype=np.uint16).argmax(-1).astype(np.uint8)   # [4000, 75, 100]
    flat = maj.reshape(4000, -1)
    n = flat.shape[1]
    best_any, arg_any = np.zeros(4000), np.zeros(4000, dtype=int)
    best_other, arg_other = np.zeros(4000), np.zeros(4000, dtype=int)
    best_far = np.zeros(4000)
    block = np.arange(4000) // 1000
    for i in range(4000):
        agree = (flat == flat[i]).sum(1) / n
        agree[i] = -1
        arg_any[i], best_any[i] = agree.argmax(), agree.max()
        far = agree.copy()
        far[max(0, i - 20):i + 21] = -1                       # exclude the neighbouring frames of the same flight
        best_far[i] = far.max()
        other = np.where(block != block[i], agree, -1)
        arg_other[i], best_other[i] = other.argmax(), other.max()
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    print("best agreement with any other training mask      : quantiles", np.round(np.quantile(best_any, q), 3).tolist())
    print("  ... excluding the 20 neighbouring frames         : quantiles", np.round(np.quantile(best_far, q), 3).tolist())
    print("best agreement with a mask from another weather  : quantiles", np.round(np.quantile(best_other, q), 3).tolist())
    print("share with a >=0.98 match: any %.3f | non-neighbour %.3f | other weather %.3f" % (
        (best_any >= 0.98).mean(), (best_far >= 0.98).mean(), (best_other >= 0.98).mean()))
    print("share with a >=0.90 match: any %.3f | non-neighbour %.3f | other weather %.3f" % (
        (best_any >= 0.90).mean(), (best_far >= 0.90).mean(), (best_other >= 0.90).mean()))
    off = (arg_other - np.arange(4000)) % 1000
    print("index offset (mod 1000) of the best other-weather match, most common:", np.bincount(off).argsort()[::-1][:5].tolist(),
          "share at offset 0: %.3f" % (off == 0).mean())
    np.savez("runs/eda/view_overlap.npz", best_any=best_any, best_far=best_far, best_other=best_other, arg_any=arg_any, arg_other=arg_other)


if __name__ == "__main__":
    main()
