"""Do neighbouring frames show the same objects, and would temporal information help in the speckle regions?

For pairs of frames (i, i + lag):
  1. SIFT matches + RANSAC homography  -> are the two frames views of the same place (inliers, overlap)?
  2. dense optical flow (DIS) on top of the homography -> pixel-level registration of frame i + lag onto frame i
  3. with the ground truth of the training set (an oracle: at test time the neighbour's labels are unknown):
     how often does the registered neighbour label equal the label of frame i, in the interior / edge band / speckle
     regions?  If even the *true* labels of the neighbour do not agree with this frame in the speckle regions, a second
     view cannot tell the network which speckle pixel is which.
     Reference values: agreement of a label with the label 4 px away in the same frame (no information about the
     exact pixel), and the accuracy of "most frequent class of the 7x7 neighbourhood".

    python code/analysis/temporal_overlap.py --split train --lags 1 2 5
    python code/analysis/temporal_overlap.py --split test --lags 1          # registration only (no labels)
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

NAMES = ["speckle", "edge band", "interior"]


def read(split, i, mask=False):
    return cv2.imread(f"UAV_dataset/{split}/{'masks' if mask else 'imgs'}/{i}.png", 0 if mask else 1)


def one(job):
    split, i, lag = job
    cv2.setNumThreads(1)
    a, b = read(split, i), read(split, i + lag)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    h, w = ga.shape
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    out = {"i": i, "lag": lag, "inliers": 0, "overlap": 0.0}
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return out
    m = [p[0] for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    out["matches"] = len(m)
    if len(m) < 12:
        return out
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    Hm, inl = cv2.findHomography(pb, pa, cv2.RANSAC, 3.0)                # maps frame b onto frame a
    if Hm is None:
        return out
    out["inliers"] = int(inl.sum())
    out["shift"] = float(np.median(np.linalg.norm(pa - pb, axis=1)[inl.ravel() > 0]))
    if out["inliers"] < 12:
        return out
    valid = cv2.warpPerspective(np.ones((h, w), np.uint8), Hm, (w, h), flags=cv2.INTER_NEAREST) > 0
    out["overlap"] = float(valid.mean())
    bw = cv2.warpPerspective(gb, Hm, (w, h))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(ga, bw, None)                                         # a(x) ~ bw(x + flow)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + flow[..., 0], gy + flow[..., 1]
    bw2 = cv2.remap(bw, mx, my, cv2.INTER_LINEAR)
    valid2 = valid & (cv2.remap(valid.astype(np.uint8), mx, my, cv2.INTER_NEAREST) > 0)
    out["photo_h"] = float(np.abs(ga.astype(np.float32) - bw)[valid].mean())            # homography only
    out["photo_f"] = float(np.abs(ga.astype(np.float32) - bw2)[valid2].mean())          # homography + flow
    out["photo_self"] = float(np.abs(ga[:, 1:].astype(np.float32) - ga[:, :-1]).mean())  # same frame, 1 px shift
    if split != "train":
        return out
    ma, mb = read(split, i, True), read(split, i + lag, True)
    regs, _ = regions(ma)
    mbh = cv2.warpPerspective(mb, Hm, (w, h), flags=cv2.INTER_NEAREST)
    mbf = cv2.remap(mbh, mx, my, cv2.INTER_NEAREST)
    # reference: majority class of the 7x7 neighbourhood of frame a itself (knows the local mix, not the exact pixel)
    cnt = np.stack([cv2.boxFilter((ma == c).astype(np.float32), -1, (7, 7), normalize=False) - (ma == c) for c in range(16)])
    maj = cnt.argmax(0)
    sh = np.roll(ma, 4, axis=1)
    for k, r in enumerate(regs):
        rr, rf = r & valid, r & valid2
        out[f"n{k}"] = int(rf.sum())
        out[f"agree_h{k}"] = float((mbh[rr] == ma[rr]).mean()) if rr.any() else np.nan
        out[f"agree_f{k}"] = float((mbf[rf] == ma[rf]).mean()) if rf.any() else np.nan
        out[f"maj{k}"] = float((maj[rf] == ma[rf]).mean()) if rf.any() else np.nan
        out[f"lag4{k}"] = float((sh[rf] == ma[rf]).mean()) if rf.any() else np.nan
    # is the neighbour's speckle region the same place?  (overlap of the two speckle regions after registration)
    spb = cv2.remap(cv2.warpPerspective(regions(mb)[0][0].astype(np.uint8), Hm, (w, h), flags=cv2.INTER_NEAREST), mx, my, cv2.INTER_NEAREST) > 0
    inter, union = (spb & regs[0] & valid2).sum(), ((spb | regs[0]) & valid2).sum()
    out["speckle_region_iou"] = float(inter / max(1, union))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--lags", type=int, nargs="+", default=[1, 2, 5])
    ap.add_argument("--n", type=int, default=120, help="pairs per lag")
    args = ap.parse_args()
    lo, hi = (0, 4000) if args.split == "train" else (4000, 5000)
    seg = 1000 if args.split == "train" else 200
    jobs = []
    for lag in args.lags:
        starts = np.linspace(lo, hi - 1 - lag, args.n).round().astype(int)
        jobs += [(args.split, int(i), lag) for i in starts if (i - lo) // seg == (i + lag - lo) // seg]
    with Pool(10) as pool:
        res = pool.map(one, jobs, chunksize=2)
    for lag in args.lags:
        r = [x for x in res if x["lag"] == lag]
        ok = [x for x in r if x["overlap"] > 0.2 and x["inliers"] >= 30]
        g = lambda key, rows=ok: np.nanmean([x.get(key, np.nan) for x in rows]) if rows else float("nan")
        print(f"--- {args.split}, lag {lag}: {len(r)} pairs; registered (>= 30 inliers, overlap > 0.2): {len(ok)} ({len(ok) / len(r):.0%}); "
              f"median inliers {np.median([x['inliers'] for x in r]):.0f}, median overlap {np.median([x['overlap'] for x in r]):.2f}, "
              f"median displacement {np.nanmedian([x.get('shift', np.nan) for x in r]):.0f} px")
        if not ok:
            continue
        print(f"    photometric error (grey levels): homography {g('photo_h'):.1f}, + flow {g('photo_f'):.1f}; same frame shifted 1 px {g('photo_self'):.1f}")
        if args.split == "train":
            print(f"    speckle regions of the two frames after registration: IoU {g('speckle_region_iou'):.3f}")
            print(f"    {'region':10s} {'neighbour label = this label':>30s} {'(homography only)':>18s} {'7x7 majority':>13s} {'label 4 px away':>16s}")
            for k, n in enumerate(NAMES):
                print(f"    {n:10s} {g(f'agree_f{k}'):30.3f} {g(f'agree_h{k}'):18.3f} {g(f'maj{k}'):13.3f} {g(f'lag4{k}'):16.3f}")


if __name__ == "__main__":
    main()
