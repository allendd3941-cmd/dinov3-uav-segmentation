"""Does every mask have its own sub-pixel offset relative to its image?

A renderer with temporal anti-aliasing jitters the camera by a fraction of a pixel in every frame; if the label
pass of a frame keeps that jitter while the colour image is the anti-aliased result, each mask is shifted by an
unknown fraction of a pixel.  One-pixel structures (the speckle regions) would then look partly random from the image,
although the labels are a deterministic function of the scene.

Per image and per axis: cross-correlation between "the label changes between pixel x and x + 1" and the colour
difference between pixel x + s and x + s + 1, for s = -2 .. 2; the peak is located to a fraction of a pixel with a
parabola through the three values around the maximum.  Only clean edges are used (outside the speckle regions).
The estimate is made separately on two halves of the image (16 px checkerboard tiles): if the offset is a real
property of the image, the two halves agree with each other across images; if it is estimation noise, they do not.

    python code/analysis/subpixel_offset.py --n 400
"""
import argparse
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detail_regions import regions  # noqa: E402

S = 2


def peak(c):
    k = int(np.argmax(c))
    if k == 0 or k == len(c) - 1:
        return np.nan
    a, b, d = c[k - 1], c[k], c[k + 1]
    den = a - 2 * b + d
    return (k - S) + (0.5 * (a - d) / den if den < 0 else 0.0)


def one(i):
    cv2.setNumThreads(1)
    img = cv2.imread(f"UAV_dataset/train/imgs/{i}.png").astype(np.float32)
    g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    sp = regions(g)[0][0]
    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    tile = ((yy // 16 + xx // 16) % 2).astype(bool)
    out = []
    for axis in (1, 0):                                             # 1: horizontal offset (dx), 0: vertical offset (dy)
        gm = np.moveaxis(g, axis, 1)
        im = np.moveaxis(img, axis, 1)
        spm, tm = np.moveaxis(sp, axis, 1), np.moveaxis(tile, axis, 1)
        e_m = (gm[:, 1:] != gm[:, :-1]) & ~spm[:, 1:] & ~spm[:, :-1]
        e_i = np.linalg.norm(im[:, 1:] - im[:, :-1], axis=2)
        n = e_m.shape[1]
        for half in (tm[:, 1:], ~tm[:, 1:], np.ones_like(e_m)):
            m = (e_m & half)[:, S:n - S]
            c = [e_i[:, S + s:n - S + s][m].sum() for s in range(-S, S + 1)]
            out.append(peak(np.array(c)) if m.sum() > 500 else np.nan)
    return out                                                      # dx: half a, half b, all; dy: half a, half b, all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    ids = np.linspace(0, 3999, args.n).round().astype(int)
    with Pool(10) as pool:
        r = np.array(pool.map(one, ids.tolist(), chunksize=4), float)
    for name, k in (("horizontal", 0), ("vertical", 3)):
        a, b, full = r[:, k], r[:, k + 1], r[:, k + 2]
        ok = ~np.isnan(a) & ~np.isnan(b)
        print(f"{name}: {ok.sum()} images | offset of the mask edges relative to the image edges (px): mean {np.nanmean(full):+.3f}, "
              f"std across images {np.nanstd(full):.3f}, 5% / 95% quantiles {np.nanquantile(full, 0.05):+.3f} / {np.nanquantile(full, 0.95):+.3f}")
        print(f"    two halves of the same image: correlation {np.corrcoef(a[ok], b[ok])[0, 1]:.3f}, "
              f"std of the difference {np.std(a[ok] - b[ok]):.3f} (std of one half {np.std(a[ok]):.3f})")
    ok = ~np.isnan(r[:, 2]) & ~np.isnan(r[:, 5])
    print(f"consecutive sampled frames (10 apart): correlation of the horizontal offset {np.corrcoef(r[ok, 2][:-1], r[ok, 2][1:])[0, 1]:.3f}")


if __name__ == "__main__":
    main()
