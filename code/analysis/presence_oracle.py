"""How much is knowing which classes are present in an image worth?  (upper bound for any presence prior, e.g. from
the neighbouring frames, which contain the same classes 98.8% of the time)

Expected-IoU decoding of saved validation probabilities with three kinds of class gate:
  tuned gate           the per-class argmax-area gate used for the submissions
  presence oracle      exactly the classes of the ground truth are allowed
  neighbour presence   a class is allowed if the *predictions* of the neighbouring frames (i - 1, i + 1; no labels)
                       contain it with at least --nb-area pixels, or if its own argmax area passes a strict gate

    python code/analysis/presence_oracle.py --prob runs/vitl_pl1_ms_f4/val_prob --gate runs/vitl_pl1_ms_f4/eiou_gate.json
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metric import cell_breakdown, competition_miou, confusion  # noqa: E402

C = 16


def decode(P, allowed, iters=3):
    off = np.where(allowed, 0.0, -np.inf).astype(np.float32)[:, None]
    lab = (P + off).argmax(0)
    for _ in range(iters):
        S = np.arange(C)[:, None] == lab[None]
        inter = (P * S).sum(1)
        union = P.sum(1) + S.sum(1) - inter
        J = (inter / np.maximum(union, 1e-6))[:, None]
        lab = ((P * (1 + J) - J) / np.maximum(union, 1.0)[:, None] + off).argmax(0)
    return lab.astype(np.uint8)


def one(job):
    path, mode, extra = job
    cv2.setNumThreads(1)
    i = int(os.path.basename(path)[:-4])
    P = np.load(path).reshape(C, -1).astype(np.float32) / 255.0
    g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    arg = np.bincount(P.argmax(0), minlength=C)
    if mode == "gate":
        allowed = arg >= np.asarray(extra)
    elif mode == "oracle":
        allowed = np.bincount(g.ravel(), minlength=C) > 0
    else:                                                             # neighbour presence: extra = (seen in neighbours, loose gate, strict gate)
        nb, loose, strict = extra
        allowed = np.where(nb, arg >= np.asarray(loose), arg >= np.asarray(strict))
    lab = decode(P, allowed)
    return i, confusion(lab.reshape(g.shape), g), np.bincount(lab, minlength=C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--nb-area", type=int, nargs="+", default=[1, 50, 200])
    args = ap.parse_args()
    paths = sorted(glob.glob(f"{args.prob}/*.npy"), key=lambda p: int(os.path.basename(p)[:-4]))
    gate = json.load(open(args.gate))["eiou_gate"]
    fmt = lambda cms: "comp %.4f  X %.4f  FA %.4f  miss %.4f" % ((competition_miou(cms),) + tuple(
        cell_breakdown(cms)[k] for k in ("iou_when_present", "false_alarm_rate", "miss_rate")))
    with Pool(12) as pool:
        base = pool.map(one, [(p, "gate", gate) for p in paths], chunksize=4)
        ids = np.array([r[0] for r in base])
        print(f"n = {len(ids)}\ntuned gate (as submitted):        {fmt(np.stack([r[1] for r in base]))}", flush=True)
        orc = pool.map(one, [(p, "oracle", None) for p in paths], chunksize=4)
        print(f"presence oracle (ground truth):   {fmt(np.stack([r[1] for r in orc]))}", flush=True)
        area = {int(r[0]): r[2] for r in base}                        # predicted area per class with the tuned gate
        for t in args.nb_area:
            for loose, strict, name in [([1] * C, gate, "loose gate 1 px if seen in a neighbour, tuned gate otherwise"),
                                        ([1] * C, [4 * x for x in gate], "loose 1 px if seen, 4x tuned gate otherwise"),
                                        (gate, [10 ** 9] * C, "tuned gate if seen, never otherwise")]:
                jobs = []
                for p, i in zip(paths, ids):
                    nb = np.zeros(C, bool)
                    for j in (i - 1, i + 1):
                        if j in area and j // 20 == i // 20:          # neighbours inside the same validation block
                            nb |= area[j] >= t
                    jobs.append((p, "nb", (nb, loose, strict)))
                res = pool.map(one, jobs, chunksize=4)
                print(f"neighbour presence >= {t:3d} px, {name}: {fmt(np.stack([r[1] for r in res]))}", flush=True)


if __name__ == "__main__":
    main()
