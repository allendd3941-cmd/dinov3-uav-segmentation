"""How far from a ground-truth class boundary are the wrongly labelled pixels?

    python code/analysis/boundary_errors.py --pred runs/vitl_f4/val_pred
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

EDGES = [0, 1, 2, 3, 5, 9, 17, 1000]


def one(path):
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    # distance of every pixel to the nearest pixel of a different ground-truth class (1 = touches a boundary)
    b = np.zeros(g.shape, bool)
    b[:, 1:] |= g[:, 1:] != g[:, :-1]
    b[:, :-1] |= g[:, 1:] != g[:, :-1]
    b[1:] |= g[1:] != g[:-1]
    b[:-1] |= g[1:] != g[:-1]
    dist = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3) + 1
    dist[b] = 1
    err = p != g
    h_all = np.histogram(dist, bins=EDGES[1:] + [1e9])[0]
    h_err = np.histogram(dist[err], bins=EDGES[1:] + [1e9])[0]
    # score if only the errors farther than k pixels from a boundary remained / only the near ones remained
    cms = [confusion(p, g)] + [confusion(np.where(dist <= k, g, p), g) for k in (1, 2, 4)] + [confusion(np.where(dist > 2, g, p), g)]
    return h_all, h_err, cms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    with Pool(12) as pool:
        r = pool.map(one, sorted(glob.glob(f"{args.pred}/*.png")), chunksize=8)
    h_all, h_err = sum(x[0] for x in r), sum(x[1] for x in r)
    print("distance to boundary (px) | share of all pixels | error rate inside | share of all errors")
    for k in range(len(h_all)):
        print("   %4s-%-4s  %.3f  %.3f  %.3f" % (EDGES[k + 1], EDGES[k + 2] - 1 if k + 2 < len(EDGES) else "", h_all[k] / h_all.sum(), h_err[k] / max(h_all[k], 1), h_err[k] / h_err.sum()))
    for name, k in (("prediction", 0), ("pixels touching a boundary corrected (d<=1)", 1), ("d<=2 corrected", 2), ("d<=4 corrected", 3), ("only d<=2 errors kept (interior corrected)", 4)):
        print("%-48s comp %.4f" % (name, competition_miou(np.stack([x[2][k] for x in r]))))


if __name__ == "__main__":
    main()
