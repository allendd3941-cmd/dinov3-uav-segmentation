"""Are the training images a continuous flight?  L1 distance between the class-area histograms of two frames as a
function of their distance in the file order (label-only).

    python code/analysis/frame_continuity.py
"""
import numpy as np
m = np.load("runs/cache/train_mask.npy", mmap_mode="r")
N = m.shape[0]
h = np.stack([np.bincount(np.asarray(m[i][::4, ::4]).ravel(), minlength=16) for i in range(N)]).astype(float)
h /= h.sum(1, keepdims=True)
def d(a, b): return np.abs(h[a] - h[b]).sum(1).mean()
idx = np.arange(N)
for lag in [1, 2, 5, 10, 19, 20, 21, 40, 60, 100, 200, 500]:
    a = idx[:-lag]; b = a + lag
    same = (a // 1000) == (b // 1000)
    inb = (a // 20) == (b // 20)
    print(f"lag {lag:4d}: L1 distance of class-area histograms {d(a[same], b[same]):.3f}" + (f"  (same 20-block {d(a[inb], b[inb]):.3f}, across block boundary {d(a[same & ~inb], b[same & ~inb]):.3f})" if inb.any() and (same & ~inb).any() else ""))
rng = np.random.RandomState(0)
a = rng.randint(0, N, 20000); b = (a // 1000) * 1000 + rng.randint(0, 1000, 20000)
print(f"random pair within the same 1000-image segment: {d(a, b):.3f}")
b = rng.randint(0, N, 20000); print(f"random pair anywhere: {d(a, b):.3f}")
# frame-to-frame distance at each position inside a 20-block (is there a jump at block boundaries?)
a = idx[:-1]; dd = np.abs(h[a] - h[a + 1]).sum(1)
print("mean distance to next frame by position in 20-block:", np.round([dd[(a % 20) == k].mean() for k in range(20)], 3))
for k in [100, 200, 400, 500, 1000]:
    print(f"position in {k}-chunk == last: {dd[(a % k) == k - 1].mean():.3f}  vs other: {dd[(a % k) != k - 1].mean():.3f}")
