"""Is the label of a "speckle" pixel (foliage interleaved pixel by pixel with another class) determined by the
local image appearance at all?

For every sampled validation image a classifier is fitted on half of that image's own speckle pixels and scored
on the other half.  It is given the true local class mix (which classes are interleaved around the pixel and in
what proportion) and, in addition, the RGB values of a window around the pixel.  It sees ground-truth labels of
the same image, so it is an oracle, not a method: if the window adds little to the class mix, the image does not
tell which pixel belongs to which class.  The halves are the two colours of a 16 px checkerboard, so that test
pixels are not direct neighbours of training pixels.  The network's accuracy on the same test pixels is printed
for comparison.

    python code/analysis/speckle_oracle.py --pred runs/vitl_pl1_ms_f4/val_pred --prob runs/vitl_pl1_ms_f4/val_prob
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(__file__))
from detail_regions import regions  # noqa: E402

ARGS = None


def windows(img, k):
    """[H, W, k*k*3] features: the k x k RGB neighbourhood of every pixel."""
    r = k // 2
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REPLICATE).astype(np.float32)
    h, w = img.shape[:2]
    return np.concatenate([pad[dy:dy + h, dx:dx + w] for dy in range(k) for dx in range(k)], 2)


def one(path):
    i = int(os.path.basename(path)[:-4])
    p, g = cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    img = cv2.imread(f"UAV_dataset/train/imgs/{i}.png")
    sp = regions(g)[0][0]
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]
    board = ((yy // 16) + (xx // 16)) % 2 == 0
    tr, te = sp & board, sp & ~board
    if tr.sum() < 2000 or te.sum() < 2000:
        return None
    rng = np.random.default_rng(i)
    tr_idx = rng.permutation(np.flatnonzero(tr))[:30000]            # subsample: enough for a window classifier
    te_idx = rng.permutation(np.flatnonzero(te))[:30000]
    gf, pf = g.ravel(), p.ravel()
    out = [len(te_idx), (pf[te_idx] == gf[te_idx]).mean(), np.bincount(gf[te_idx]).max() / len(te_idx)]
    # oracle semantics: share of every class among the other pixels of the 15 x 15 window (which classes are mixed
    # here and in what proportion - but not which pixel is which)
    onehot = (np.arange(16)[None, None] == g[..., None]).astype(np.float32)
    frac = ((cv2.boxFilter(onehot, -1, (15, 15), normalize=False, borderType=cv2.BORDER_REFLECT) - onehot) / 224.0).reshape(-1, 16)
    prob = np.load(f"{ARGS.prob}/{i}.npy").reshape(16, -1).T.astype(np.float32) / 255.0
    rgb = {k: windows(img, k).reshape(-1, k * k * 3) for k in (1, 7)}
    for feats in ([frac], [frac, rgb[1]], [frac, rgb[7]], [prob], [prob, rgb[7]]):
        f_tr = np.concatenate([f[tr_idx] for f in feats], 1)
        f_te = np.concatenate([f[te_idx] for f in feats], 1)
        clf = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=50,
                                             l2_regularization=1.0, early_stopping=False)   # larger trees diverge on the rare classes
        clf.fit(f_tr, gf[tr_idx])
        out.append((clf.predict(f_te) == gf[te_idx]).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="validation predictions of the network (<id>.png)")
    ap.add_argument("--prob", required=True, help="probabilities of the same model (infer.py --save-prob)")
    ap.add_argument("--step", type=int, default=10, help="use every step-th validation image")
    global ARGS
    ARGS = args = ap.parse_args()
    files = sorted(glob.glob(f"{args.pred}/*.png"))[::args.step]
    with Pool(8) as pool:
        res = [r for r in pool.map(one, files) if r is not None]
    r = np.array(res, dtype=np.float64)
    w = r[:, 0] / r[:, 0].sum()
    print(f"{len(res)} images, {int(r[:, 0].sum())} speckle test pixels (pixel-weighted accuracy)")
    print(f"most frequent class in the image's speckle : {(r[:, 2] * w).sum():.4f}")
    print(f"network ({args.pred})                      : {(r[:, 1] * w).sum():.4f}")
    names = ["local class mix (ground truth, 15x15) only", "local class mix + pixel RGB", "local class mix + 7x7 RGB window",
             "network probabilities, refitted in-image", "network probabilities + 7x7 RGB window"]
    for j, n in enumerate(names):
        print(f"in-image oracle: {n:42s}: {(r[:, 3 + j] * w).sum():.4f}")


if __name__ == "__main__":
    main()
