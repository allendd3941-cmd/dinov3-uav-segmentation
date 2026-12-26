"""Do neighbouring frames contain the same classes?  (ground truth of the training set; label-only)

For every (image, class): area in this frame and in the frames at distance 1 and 2 (same 1000-image segment).
  - how often is a class of frame i also present in frame i +- 1
  - small targets (< 200 px): how often is the same class large (> 1000 px) in a neighbouring frame
  - presence prior: P(class present in i | its area in the neighbours), compared with the base rate

    python code/analysis/temporal_presence.py
"""
import numpy as np

m = np.load("runs/cache/train_mask.npy", mmap_mode="r")
N = m.shape[0]
area = np.stack([np.bincount(np.asarray(m[i]).ravel(), minlength=16) for i in range(N)])
pres = area > 0
idx = np.arange(N)


def nb(lag):
    """max area of each class over the frames i - lag and i + lag (inside the same 1000-image segment)."""
    out = np.zeros_like(area)
    for s in (-lag, lag):
        j = idx + s
        ok = (j >= 0) & (j < N) & (j // 1000 == idx // 1000)
        out[ok] = np.maximum(out[ok], area[j[ok]])
    return out


n1 = nb(1)
n12 = np.maximum(n1, nb(2))
print(f"base rate of a class being present: {pres.mean():.3f}")
print(f"class present in frame i -> also present in a frame at distance 1: {(n1 > 0)[pres].mean():.3f}; at distance <= 2: {(n12 > 0)[pres].mean():.3f}")
print(f"class absent in both neighbours at distance 1 -> present in frame i: {pres[n1 == 0].mean():.3f}")
for lo, hi in [(1, 50), (50, 200), (200, 1000), (1000, 10 ** 9)]:
    c = (area >= lo) & (area < hi)
    print(f"targets of {lo}-{hi if hi < 10 ** 9 else 'inf'} px ({c.mean():.3f} of all cells): present in a neighbour (distance 1) {(n1 > 0)[c].mean():.3f}, "
          f"> 1000 px in a neighbour {(n1 > 1000)[c].mean():.3f}, > 1000 px within distance 2 {(n12 > 1000)[c].mean():.3f}")
print("presence of a class in frame i given its largest area in the two neighbours at distance 1:")
for lo, hi in [(0, 1), (1, 50), (50, 200), (200, 1000), (1000, 10000), (10000, 10 ** 9)]:
    c = (n1 >= lo) & (n1 < hi)
    print(f"   neighbour area {lo}-{hi if hi < 10 ** 9 else 'inf'}: n = {c.sum():6d}, P(present) = {pres[c].mean():.3f}, P(area >= 200) = {(area >= 200)[c].mean():.3f}")
