"""Which classes are confused inside the speckle regions, and does the local colour tell them apart?

For every speckle pixel of the validation images (ground truth t, model prediction p):

  competitor   the most frequent *other* class in the 7x7 ground-truth window around the pixel
  contrast     Euclidean RGB distance between the mean colour of class t and of the competitor in that window
               (means from the ground truth, the pixel itself left out)
  colour rule  an oracle, not a method: assign the pixel to the class of the window whose mean colour (from the
               ground truth, pixel left out) is nearest to the pixel's own colour.  If this rule is right where the
               network is wrong, the missing information is in the local colours; if it is at chance, it is not.

Printed: the class pairs that carry the errors, and error rates of the network and of the colour rule by contrast.

    python code/analysis/speckle_pairs.py --pred runs/vitl_s20ft_f4/val_pred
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

BINS = [0, 5, 10, 20, 40, 80, 1e9]
K = 7


def one(path):
    cv2.setNumThreads(1)
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    img = cv2.imread(f"UAV_dataset/train/imgs/{i}.png").astype(np.float32)
    sp = regions(g)[0][0]
    h, w = g.shape
    cnt = np.zeros((16, h, w), np.float32)
    mean = np.zeros((16, h, w, 3), np.float32)
    dist = np.full((16, h, w), np.inf, np.float32)
    for c in np.unique(g):
        m = (g == c).astype(np.float32)
        n = cv2.boxFilter(m, -1, (K, K), normalize=False) - m                      # the pixel itself is left out
        s = cv2.boxFilter(img * m[..., None], -1, (K, K), normalize=False) - img * m[..., None]
        cnt[c] = n
        ok = n > 0.5
        mean[c][ok] = s[ok] / n[ok][:, None]
        d = np.linalg.norm(img - mean[c], axis=2)
        dist[c][ok] = d[ok]
    rule = dist.argmin(0).astype(np.uint8)
    other = cnt.copy()
    np.put_along_axis(other, g[None].astype(np.int64), -1, 0)
    comp = other.argmax(0)
    yy, xx = np.nonzero(sp)
    t, q, cp, rl = g[yy, xx].astype(int), p[yy, xx].astype(int), comp[yy, xx], rule[yy, xx].astype(int)
    has_own = cnt[t, yy, xx] > 0.5                                                 # another pixel of the true class in the window
    con = np.linalg.norm(mean[t, yy, xx] - mean[cp, yy, xx], axis=1)
    b = np.digitize(con, BINS) - 1
    b[~has_own] = len(BINS) - 1                                                    # last bin: no reference colour for the true class
    pair = np.zeros((16, 16, 3))                                                   # [t, competitor]: pixels, network errors, rule errors
    np.add.at(pair, (t, cp, 0), 1)
    np.add.at(pair, (t, cp, 1), q != t)
    np.add.at(pair, (t, cp, 2), rl != t)
    hist = np.zeros((len(BINS), 4))                                                # pixels, network errors, rule errors, both wrong
    np.add.at(hist, (b, 0), 1)
    np.add.at(hist, (b, 1), q != t)
    np.add.at(hist, (b, 2), rl != t)
    np.add.at(hist, (b, 3), (q != t) & (rl != t))
    conf = np.zeros((16, 16))                                                      # [t, predicted] over the network's errors
    np.add.at(conf, (t[q != t], q[q != t]), 1)
    return pair, hist, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    with Pool(10) as pool:
        res = pool.map(one, sorted(glob.glob(f"{args.pred}/*.png")), chunksize=8)
    pair, hist, conf = (sum(r[k] for r in res) for k in range(3))
    n, e = pair[..., 0].sum(), pair[..., 1].sum()
    print(f"{args.pred}: speckle pixels {n:.0f}, network error {e / n:.4f}, colour rule (oracle) error {pair[..., 2].sum() / n:.4f}")
    print("\nunordered class pairs (true class / most frequent other class in the window), by share of the network's speckle errors:")
    print(f"{'pair':>8s} {'share of speckle px':>20s} {'share of errors':>16s} {'network error':>14s} {'colour-rule error':>18s}")
    und = pair + pair.transpose(1, 0, 2)
    rows = sorted(((und[a, b, 1], a, b) for a in range(16) for b in range(a + 1, 16)), reverse=True)
    for err, a, b in rows[:12]:
        v = und[a, b]
        print(f"{a:>4d}/{b:<3d} {v[0] / n:20.3f} {v[1] / e:16.3f} {v[1] / max(v[0], 1):14.3f} {v[2] / max(v[0], 1):18.3f}")
    print("\nnetwork errors by (true -> predicted) class, share of all speckle errors:")
    rows = sorted(((conf[a, b], a, b) for a in range(16) for b in range(16) if a != b), reverse=True)
    print("  " + "  ".join(f"{a}->{b} {c / conf.sum():.3f}" for c, a, b in rows[:14]))
    print("\nby colour contrast between the true class and its competitor in the 7x7 window (RGB distance, 0-255 scale):")
    print(f"{'contrast':>12s} {'share of speckle px':>20s} {'network error':>14s} {'colour-rule error':>18s} {'both wrong':>11s} {'share of network errors':>24s}")
    for k in range(len(BINS)):
        v = hist[k]
        name = "no reference" if k == len(BINS) - 1 else f"{BINS[k]:.0f}-{BINS[k + 1]:.0f}" if BINS[k + 1] < 1e8 else f">{BINS[k]:.0f}"
        print(f"{name:>12s} {v[0] / n:20.3f} {v[1] / max(v[0], 1):14.3f} {v[2] / max(v[0], 1):18.3f} {v[3] / max(v[0], 1):11.3f} {v[1] / e:24.3f}")


if __name__ == "__main__":
    main()
