"""Decoding for the competition metric: maximise the expected per-(image, class) IoU instead of taking the argmax.

For one class with pixel probabilities p_i and predicted set S, the expected IoU is approximately
    J = sum_{i in S} p_i / (sum_i p_i + sum_{i in S} (1 - p_i)).
Adding pixel i to S raises J when p_i > J / (1 + J); the marginal gain is (p_i (1 + J) - J) / U with U the denominator.

  exclusive : every pixel gets one label, argmax_c of the marginal gain (iterated from the argmax labelling)
  overlap   : every class is thresholded on its own at J_c / (1 + J_c) (masks may overlap; study only - the
              reference submission script builds the CSV from a single-label mask)

Needs probabilities saved by `infer.py --save-prob`.  Scores are on the validation fold; the min-area rule is
tuned with the same 2-fold split as postprocess.py (approximation: a removed class is simply left empty).

    python code/analysis/expected_iou_decode.py --prob runs/vitl_e80_s15ft_ms_f4/val_prob
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2
import numpy as np

C = 16
AREAS = [0, 3, 6, 12, 25, 50, 100, 200, 400, 800, 1600]
ARGS = None


def expected_j(P, S_onehot):
    inter = (P * S_onehot).sum(1)
    union = P.sum(1) + S_onehot.sum(1) - inter
    return inter / np.maximum(union, 1e-6), np.maximum(union, 1.0)


def decode_exclusive(P, iters, power):
    lab = P.argmax(0)
    for _ in range(iters):
        J, U = expected_j(P, np.eye(C, dtype=np.float32)[lab].T)
        gain = (P * (1 + J[:, None]) - J[:, None]) / (U[:, None] ** power)
        lab = gain.argmax(0)
    return lab


def decode_overlap(P, iters):
    S = np.eye(C, dtype=np.float32)[P.argmax(0)].T
    for _ in range(iters):
        J, _ = expected_j(P, S)
        S = (P > (J / (1 + J))[:, None]).astype(np.float32)
    return S > 0


def cell_scores(S, G):
    """S, G: boolean [C, N].  Returns predicted area and IoU (0 when both empty; handled by the caller)."""
    inter = (S & G).sum(1)
    union = (S | G).sum(1)
    return S.sum(1), inter / np.maximum(union, 1)


def one(path):
    i = int(os.path.basename(path)[:-4])
    P = np.load(path).reshape(C, -1).astype(np.float32) / 255.0
    if ARGS.temp != 1.0:
        P = P ** (1.0 / ARGS.temp)
        P /= P.sum(0, keepdims=True)
    g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0).ravel()
    G = np.arange(C)[:, None] == g[None]
    out = {"argmax": cell_scores(np.arange(C)[:, None] == P.argmax(0)[None], G)}
    for power in ARGS.powers:
        lab = decode_exclusive(P, ARGS.iters, power)
        out[f"exclusive U^{power}"] = cell_scores(np.arange(C)[:, None] == lab[None], G)
    out["overlap"] = cell_scores(decode_overlap(P, ARGS.iters), G)
    gates = {"own area": None, "expected area": P.sum(1), "argmax area": np.bincount(P.argmax(0), minlength=C).astype(np.float32)}
    return i, G.sum(1), out, gates


def score(area, iou, gt_area, thr, gate=None):
    """Competition score per image when class c is kept only if gate >= thr[c] (gate: predicted area by default)."""
    keep = ((area if gate is None else gate) >= thr[None]) & (area > 0)
    s = np.where(keep, iou, 0.0)
    s = np.where((gt_area == 0) & ~keep, 1.0, s)
    return s


def tune(area, iou, gt_area, gate=None):
    thr = np.zeros(C)
    for c in range(C):
        best = -1
        for a in AREAS:
            t = thr.copy()
            t[c] = a
            v = score(area, iou, gt_area, t, gate)[:, c].mean()
            if v > best + 1e-9:
                best, thr[c] = v, a
    return thr


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--powers", type=float, nargs="*", default=[1.0, 0.5, 0.0])
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images (quick test)")
    ARGS = ap.parse_args()
    files = sorted(glob.glob(f"{ARGS.prob}/*.npy"))
    files = files[:ARGS.limit] if ARGS.limit else files
    with Pool(12) as pool:
        res = pool.map(one, files, chunksize=4)
    ids = np.array([r[0] for r in res])
    gt_area = np.stack([r[1] for r in res])
    half = (ids // 20) % 2 == 0
    print(f"{len(files)} images, temperature {ARGS.temp}, {ARGS.iters} iterations")
    for name in res[0][2]:
        area = np.stack([r[2][name][0] for r in res])
        iou = np.stack([r[2][name][1] for r in res])
        raw = score(area, iou, gt_area, np.zeros(C))
        present = gt_area > 0
        line = f"{name:16s}: raw {raw.mean():.4f} (X {raw[present].mean():.4f}, FA {(area[~present] > 0).mean():.4f})"
        for gname in res[0][3]:
            gate = None if res[0][3][gname] is None else np.stack([r[3][gname] for r in res])
            cv = np.zeros_like(raw)
            for a, b in ((half, ~half), (~half, half)):
                thr = tune(area[a], iou[a], gt_area[a], None if gate is None else gate[a])
                cv[b] = score(area[b], iou[b], gt_area[b], thr, None if gate is None else gate[b])
            line += f" | gate on {gname}: {cv.mean():.4f} (X {cv[present].mean():.4f})"
        print(line)

if __name__ == "__main__":
    main()
