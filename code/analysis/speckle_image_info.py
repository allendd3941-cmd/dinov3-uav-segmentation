"""Does the RGB image carry the information that decides the speckle labels?  Three label / image checks on
training images (no model involved).

  1. alignment: correlation between horizontal / vertical image gradients and label changes when the image is
     shifted by -3..3 px against the mask (a mis-registered mask would peak away from 0, or be lopsided).
  2. resolution: error of the image after down- and up-scaling by 1.25 / 1.5 / 2 (bicubic).  An image that was
     rendered at a lower resolution and up-scaled is reproduced almost exactly; a natively sharp one is not.
  3. local signal: inside the speckle regions, how well does the colour difference between two neighbouring
     pixels tell whether their labels differ (AUC; 0.5 = no information, 1 = decides it)?  The same for the edge band.

    python code/analysis/speckle_image_info.py
"""
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detail_regions import regions  # noqa: E402

SH = list(range(-3, 4))


def auc(score, pos):
    """Area under the ROC curve from a histogram (scores are small integers)."""
    hp = np.bincount(score[pos], minlength=766).astype(float)
    hn = np.bincount(score[~pos], minlength=766).astype(float)
    if hp.sum() == 0 or hn.sum() == 0:
        return np.nan
    cn = np.cumsum(hn) - hn
    return float(((cn + 0.5 * hn) * hp).sum() / (hp.sum() * hn.sum()))


def one(i):
    cv2.setNumThreads(1)
    img = cv2.imread(f"UAV_dataset/train/imgs/{i}.png").astype(np.int32)
    g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    (sp, band, _), _ = regions(g)
    dx = np.abs(img[:, 1:] - img[:, :-1]).sum(2)                      # colour difference between x and x + 1
    mx = g[:, 1:] != g[:, :-1]
    dy = np.abs(img[1:] - img[:-1]).sum(2)
    my = g[1:] != g[:-1]
    corr = []
    for s in SH:                                                      # shift the image gradient by s px along its own axis
        a, b = np.roll(dx, s, 1)[:, 4:-4].ravel(), mx[:, 4:-4].ravel()
        c, d = np.roll(dy, s, 0)[4:-4].ravel(), my[4:-4].ravel()
        corr.append((np.corrcoef(a, b)[0, 1], np.corrcoef(c, d)[0, 1]))
    rec = []
    f = img.astype(np.uint8)
    h, w = g.shape
    for k in (1.25, 1.5, 2.0):
        small = cv2.resize(f, (round(w / k), round(h / k)), interpolation=cv2.INTER_AREA)
        back = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        e = np.abs(back - f).mean(2)
        rec.append((e.mean(), e[sp].mean() if sp.any() else np.nan))
    out = []
    for r in (sp, band):
        rx, ry = r[:, 1:] & r[:, :-1], r[1:] & r[:-1]
        sc = np.concatenate([dx[rx], dy[ry]])
        ps = np.concatenate([mx[rx], my[ry]])
        out.append((auc(sc, ps), ps.mean(), sc[ps].mean() if ps.any() else np.nan, sc[~ps].mean() if (~ps).any() else np.nan))
    return corr, rec, out, sp.mean()


def main():
    ids = list(range(5, 4000, 20))
    with Pool(10) as pool:
        res = pool.map(one, ids, chunksize=4)
    corr = np.array([r[0] for r in res]).mean(0)
    print(f"{len(ids)} training images")
    print("1. alignment: correlation(image gradient shifted by s, label change)")
    print("   shift s (px):   " + " ".join(f"{s:+6d}" for s in SH))
    print("   horizontal:     " + " ".join(f"{c:6.3f}" for c in corr[:, 0]))
    print("   vertical:       " + " ".join(f"{c:6.3f}" for c in corr[:, 1]))
    rec = np.nanmean(np.array([r[1] for r in res]), 0)
    print("2. resolution: mean absolute error (grey levels) after down- and up-scaling")
    for k, (a, b) in zip((1.25, 1.5, 2.0), rec):
        print(f"   x{k}: whole image {a:.2f}, speckle regions {b:.2f}")
    o = np.nanmean(np.array([r[2] for r in res]), 0)
    print("3. local signal: does |colour difference| of two neighbouring pixels tell that their labels differ?")
    for n, (a, p, dp, dn) in zip(("speckle", "edge band"), o):
        print(f"   {n:10s}: AUC {a:.3f} | pairs with different labels {p:.3f} | colour difference (sum of 3 channels): different labels {dp:.1f}, same label {dn:.1f}")


if __name__ == "__main__":
    main()
