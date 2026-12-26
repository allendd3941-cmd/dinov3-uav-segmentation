"""Per-image statistics for the UAV dataset (CPU only).

Produces one .npz with, for every train/test image:
  - size, global colour / contrast statistics (used to separate weather types)
and for every train mask:
  - per-class pixel counts (-> class frequency, per-image presence)

Usage:
    python code/analysis/eda_stats.py --root UAV_dataset --out runs/eda/stats.npz
"""
import argparse
import os
from multiprocessing import Pool

import cv2
import numpy as np

NUM_CLASSES = 16


def image_stats(path):
    """Cheap global descriptors that respond to fog / dust / snow / rain."""
    return image_stats_arr(cv2.imread(path, cv2.IMREAD_COLOR))


def image_stats_arr(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    f = small.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # dark channel (min over colour and a 15x15 neighbourhood): high in haze
    dark = cv2.erode(f.min(axis=2), np.ones((15, 15), np.uint8))
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    b, g, r = f[..., 0].mean(), f[..., 1].mean(), f[..., 2].mean()
    feats = [
        h, w,
        r, g, b,
        f[..., 2].std(), f[..., 1].std(), f[..., 0].std(),
        gray.mean(), gray.std(),
        hsv[..., 1].mean() / 255.0, hsv[..., 1].std() / 255.0,
        hsv[..., 2].mean() / 255.0,
        dark.mean(), np.percentile(dark, 10), np.percentile(dark, 90),
        lap.var(), np.abs(lap).mean(),
        np.percentile(gray, 1), np.percentile(gray, 99),
        gray[:80].mean(), gray[160:].mean(),          # top / bottom brightness
        gray[:80].std(), gray[160:].std(),
    ]
    return np.array(feats, dtype=np.float32)


def mask_stats(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        # report it loudly: masks are expected to be single channel
        m = m[..., 0]
    counts = np.bincount(m.ravel(), minlength=256)
    return counts, m.shape, m.dtype.str


FEATURE_NAMES = [
    "h", "w", "r", "g", "b", "r_std", "g_std", "b_std", "gray_mean", "gray_std",
    "sat_mean", "sat_std", "val_mean", "dark_mean", "dark_p10", "dark_p90",
    "lap_var", "lap_abs", "gray_p1", "gray_p99", "top_mean", "bot_mean",
    "top_std", "bot_std",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="UAV_dataset")
    ap.add_argument("--out", default="runs/eda/stats.npz")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    tr_img_dir = os.path.join(args.root, "train", "imgs")
    tr_msk_dir = os.path.join(args.root, "train", "masks")
    te_img_dir = os.path.join(args.root, "test", "imgs")
    key = lambda n: int(os.path.splitext(n)[0])
    tr_names = sorted(os.listdir(tr_img_dir), key=key)
    msk_names = sorted(os.listdir(tr_msk_dir), key=key)
    te_names = sorted(os.listdir(te_img_dir), key=key)
    assert tr_names == msk_names, "image / mask filenames differ"
    print(f"train {len(tr_names)} test {len(te_names)}")

    with Pool(args.workers) as pool:
        tr_feat = np.stack(pool.map(image_stats, [os.path.join(tr_img_dir, n) for n in tr_names], chunksize=16))
        te_feat = np.stack(pool.map(image_stats, [os.path.join(te_img_dir, n) for n in te_names], chunksize=16))
        ms = pool.map(mask_stats, [os.path.join(tr_msk_dir, n) for n in msk_names], chunksize=16)

    counts = np.stack([c for c, _, _ in ms])
    shapes = sorted({s for _, s, _ in ms})
    dtypes = sorted({d for _, _, d in ms})
    print("mask shapes:", shapes, "dtypes:", dtypes)
    print("mask values present:", np.nonzero(counts.sum(0))[0].tolist())
    print("train image sizes:", sorted({(int(a), int(b)) for a, b in tr_feat[:, :2]}))
    print("test  image sizes:", sorted({(int(a), int(b)) for a, b in te_feat[:, :2]}))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out, tr_names=tr_names, te_names=te_names, tr_feat=tr_feat, te_feat=te_feat,
        counts=counts[:, :NUM_CLASSES], counts_full=counts, feature_names=FEATURE_NAMES,
    )
    print("saved", args.out)


if __name__ == "__main__":
    main()
