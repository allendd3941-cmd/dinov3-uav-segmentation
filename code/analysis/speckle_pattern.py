"""Is there a periodic screen-space (dither) pattern in the speckle labels?  Label-only test on 200 training masks.

Unreal Engine masked materials can use a screen-space dither for soft edges; if the label pass had such a pattern,
the label of a speckle pixel would depend on its pixel coordinates, which a convolutional / ViT model with flip
augmentation cannot use.  Two tests inside the speckle regions (detail_regions.regions):
  - label agreement between two pixels as a function of their offset (a periodic pattern gives peaks at its period)
  - rate of the dominant class at each phase (y mod k, x mod k) for k = 2, 4, 8

    python code/analysis/speckle_pattern.py
"""
import sys, os
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from detail_regions import regions
cv2.setNumThreads(2)
ids = list(range(0, 4000, 20))            # 200 images, one per 20-frame block
L = 6
agree = np.zeros((2 * L + 1, 2 * L + 1)); cnt = np.zeros_like(agree)
ph = {2: [], 4: [], 8: []}
glob = {k: np.zeros((k, k)) for k in ph}; globn = {k: np.zeros((k, k)) for k in ph}
for i in ids:
    g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    (sp, _, _), _ = regions(g)
    if sp.sum() < 5000:
        continue
    H, W = g.shape
    for dy in range(-L, L + 1):
        for dx in range(-L, L + 1):
            a = g[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            b = g[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            sa = sp[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            sb = sp[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            m = sa & sb
            agree[dy + L, dx + L] += (a[m] == b[m]).sum(); cnt[dy + L, dx + L] += m.sum()
    c = np.bincount(g[sp], minlength=16).argmax()
    ind = (g == c)
    yy, xx = np.nonzero(sp)
    v = ind[yy, xx]
    for k in ph:
        s = np.zeros((k, k)); n = np.zeros((k, k))
        np.add.at(s, (yy % k, xx % k), v); np.add.at(n, (yy % k, xx % k), 1)
        r = s / n
        ph[k].append(r.max() - r.min())
        glob[k] += s; globn[k] += n
A = agree / cnt
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("images used:", len(ph[2]))
print("label agreement vs lag inside speckle, row dy=0, dx=0..6:", A[L, L:])
print("label agreement vs lag, column dx=0, dy=0..6:", A[L:, L])
print("diagonal dx=dy=0..6:", np.array([A[L + d, L + d] for d in range(L + 1)]))
print("full table (dy rows -6..6, dx cols -6..6):"); print(A)
for k in ph:
    print(f"period {k}: per-image (max-min) of dominant-class rate over phases: mean {np.mean(ph[k]):.4f} median {np.median(ph[k]):.4f} max {np.max(ph[k]):.4f}")
    print(f"   pooled rate by phase: min {(glob[k]/globn[k]).min():.4f} max {(glob[k]/globn[k]).max():.4f}")
