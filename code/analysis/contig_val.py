"""Is the validation score inflated because validation frames sit next to training frames?

Default split: 20-frame validation blocks between training blocks (a validation frame is 1-10 frames away from a
training frame).  `train.py --val-chunk 200` holds out the last 200 frames of every 1000-frame weather segment
instead, so a validation frame is up to 200 frames away from the nearest training frame.  160 images belong to both
validation sets; on those the two models can be compared directly.

    python code/analysis/contig_val.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from multiprocessing import Pool  # noqa: E402

from metric import per_image_iou  # noqa: E402


def one(a):
    d, i = a
    cv2.setNumThreads(1)
    p = cv2.imread(f"{d}/{i}.png", 0); g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    return float(np.mean(per_image_iou(p, g)))
def scores(d):
    ids = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{d}/*.png"))
    with Pool(10) as pool:
        s = pool.map(one, [(d, i) for i in ids], chunksize=8)
    return dict(zip(ids, s))
c = scores('runs/vitb_contig_f4/val_pred'); b = scores('runs/vitb_f4/val_pred')
print(f"contiguous split: {len(c)} images, score {np.mean(list(c.values())):.4f} | interleaved split (B1): {len(b)} images, score {np.mean(list(b.values())):.4f}")
ids = np.array(sorted(c)); s = np.array([c[i] for i in ids])
print("score by position inside the 200-frame validation run (frames since the last training frame):")
for k in range(10):
    m = (ids % 200) // 20 == k
    sh = [i for i in ids[m] if i in b]
    extra = f" | same images, model trained with interleaved blocks (B1): {np.mean([b[i] for i in sh]):.4f} vs {np.mean([c[i] for i in sh]):.4f} (n={len(sh)})" if sh else ""
    print(f"  {k*20+1:3d}-{k*20+20:3d}: {s[m].mean():.4f} (n={m.sum()})" + extra)
sh = [i for i in ids if i in b]
d = np.array([c[i] - b[i] for i in sh])
print(f"shared images: {len(sh)}; B1 {np.mean([b[i] for i in sh]):.4f}, contiguous-split model {np.mean([c[i] for i in sh]):.4f}, difference {d.mean():+.4f} (s.e. {d.std() / np.sqrt(len(d)):.4f})")
for seg in range(4):
    m = ids // 1000 == seg
    shs = [i for i in sh if i // 1000 == seg]
    print(f"  weather segment {seg}: contiguous-split score {s[m].mean():.4f}; shared images B1 {np.mean([b[i] for i in shs]):.4f} vs contiguous {np.mean([c[i] for i in shs]):.4f}")
