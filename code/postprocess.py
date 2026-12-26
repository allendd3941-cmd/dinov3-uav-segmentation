"""Metric-aware decoding: per-class minimum predicted area.

Under the competition metric a class that is absent from an image scores 1.0 only if the
prediction contains *no* pixel of it, so a few stray pixels cost a whole (image, class) cell.
For every class a minimum area is tuned on out-of-fold validation predictions; a class whose
predicted area in an image is below its threshold is removed and its pixels take the nearest
remaining label.

    python code/postprocess.py --pred runs/vitb_f4/val_pred --out runs/vitb_f4/min_area.json

Second decoding (decode_expected_iou): choose the labels that maximise the expected IoU of every class instead of
the argmax, with a per-class gate on the argmax area in place of the min-area rule.

    python code/postprocess.py --prob runs/vitl_pl1_ms_f4/val_prob --out runs/vitl_pl1_ms_f4/eiou_gate.json
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metric import cell_breakdown, competition_miou, confusion, iou_from_confusion  # noqa: E402

C = 16
THRESHOLDS = [0, 3, 6, 12, 25, 50, 100, 200, 400, 800, 1600, 3200]


def remove_small(pred, min_area):
    """Drop every class whose predicted area is below its threshold; fill with the nearest kept label."""
    areas = np.bincount(pred.ravel(), minlength=C)
    drop = [c for c in range(C) if 0 < areas[c] < min_area[c]]
    if not drop:
        return pred
    bad = np.isin(pred, drop)
    _, lab = cv2.distanceTransformWithLabels(bad.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ids = np.zeros(lab.max() + 1, dtype=np.uint8)          # label id of the nearest kept pixel -> its class
    ids[lab[~bad]] = pred[~bad]
    out = pred.copy()
    out[bad] = ids[lab[bad]]
    return out


def decode_expected_iou(P, gate=None, iters=3):
    """Single-label decoding that maximises the expected per-(image, class) IoU instead of taking the argmax.

    P: float32 [C, N] class probabilities of one image.  For class c with predicted set S the expected IoU is about
    J = sum_{i in S} p_i / (sum_i p_i + sum_{i in S} (1 - p_i)); giving pixel i to class c changes it by
    (p_i (1 + J) - J) / U (U: the denominator).  Every pixel takes the class with the largest gain, iterated from
    the argmax labelling.  gate[c]: class c may only be predicted if its argmax area is at least gate[c] (this
    replaces the min-area rule - without it the decoding predicts many classes that are not in the image).
    """
    lab = P.argmax(0)
    if gate is not None:
        ok = np.bincount(lab, minlength=C) >= np.asarray(gate)
        off = np.where(ok, 0.0, -np.inf).astype(np.float32)[:, None]
        lab = (P + off).argmax(0)
    for _ in range(iters):
        S = np.arange(C)[:, None] == lab[None]
        inter = (P * S).sum(1)
        union = P.sum(1) + S.sum(1) - inter
        J = (inter / np.maximum(union, 1e-6))[:, None]
        gain = (P * (1 + J) - J) / np.maximum(union, 1.0)[:, None]
        lab = (gain if gate is None else gain + off).argmax(0)
    return lab.astype(np.uint8)


def _eiou_one(job):
    """One validation image: argmax area, area and IoU of the ungated decoding (for tuning), ground-truth area."""
    path, gate = job
    i = int(os.path.basename(path)[:-4])
    P = np.load(path).reshape(C, -1).astype(np.float32) / 255.0
    g = cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)
    lab = decode_expected_iou(P, gate)
    return i, np.bincount(P.argmax(0), minlength=C), np.bincount(lab, minlength=C), confusion(lab.reshape(g.shape), g)


def tune_gate(arg_area, area, iou, gt_area):
    """Per-class gate on the argmax area (approximation: a gated class is simply absent from the prediction)."""
    best = np.zeros(C, dtype=np.int64)
    for c in range(C):
        vals = []
        for t in THRESHOLDS:
            keep = (arg_area[:, c] >= t) & (area[:, c] > 0)
            vals.append(np.where(keep, iou[:, c], np.where(gt_area[:, c] == 0, 1.0, 0.0)).sum())
        best[c] = THRESHOLDS[int(np.argmax(vals))]
    return best


def main_eiou(args):
    """Tune and cross-validate the gate of the expected-IoU decoding on saved validation probabilities."""
    paths = sorted(glob.glob(f"{args.prob}/*.npy"))
    with Pool(12) as pool:
        res = sorted(pool.map(_eiou_one, [(p, None) for p in paths], chunksize=4))
        ids = np.array([r[0] for r in res])
        arg_area, area = np.stack([r[1] for r in res]), np.stack([r[2] for r in res])
        cms = np.stack([r[3] for r in res])
        iou, gt_area = np.stack([iou_from_confusion(c) for c in cms]), cms.sum(2)
        fmt = lambda cms: "comp %.4f  X %.4f  FA %.4f  miss %.4f" % ((competition_miou(cms),) + tuple(
            cell_breakdown(cms)[k] for k in ("iou_when_present", "false_alarm_rate", "miss_rate")))
        print("n = %d | expected-IoU decoding, no gate: %s" % (len(ids), fmt(cms)))
        half = (ids // 20) % 2 == 0
        cv = np.zeros_like(cms)
        for a, b in ((half, ~half), (~half, half)):                # gate tuned on one half, real decoding scored on the other
            t = tune_gate(arg_area[a], area[a], iou[a], gt_area[a]).tolist()
            out = pool.map(_eiou_one, [(paths[k], t) for k in np.where(b)[0]], chunksize=4)
            cv[b] = np.stack([r[3] for r in out])
        print("expected-IoU decoding + gate, 2-fold CV: %s" % fmt(cv))
    t = tune_gate(arg_area, area, iou, gt_area)
    print("gate (tuned on all):  %s" % t.tolist())
    if args.out:
        json.dump({"eiou_gate": t.tolist(), "cv_comp": competition_miou(cv), "n": int(len(ids))}, open(args.out, "w"), indent=1)


def tune(preds, gts):
    """Per-class threshold that maximises the summed cell score (removing an absent class: 0 -> 1; a present one: loses its IoU)."""
    pred_area = np.stack([np.bincount(p.ravel(), minlength=C) for p in preds])
    gt_area = np.stack([np.bincount(g.ravel(), minlength=C) for g in gts])
    iou = np.stack([iou_from_confusion(confusion(p, g)) for p, g in zip(preds, gts)])
    best = np.zeros(C, dtype=np.int64)
    for c in range(C):
        gains = []
        for t in THRESHOLDS:
            sel = (pred_area[:, c] > 0) & (pred_area[:, c] < t)
            gains.append(np.where(gt_area[sel, c] == 0, 1.0, -iou[sel, c]).sum())
        best[c] = THRESHOLDS[int(np.argmax(gains))]
    return best


def _load(path):
    i = int(os.path.basename(path)[:-4])
    return i, cv2.imread(path, 0), cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0)


def score(preds, gts, min_area=None):
    return np.stack([confusion(p if min_area is None else remove_small(p, min_area), g) for p, g in zip(preds, gts)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", default=[], help="directories with out-of-fold validation predictions (<id>.png)")
    ap.add_argument("--prob", default="", help="instead of --pred: validation probabilities saved by infer.py --save-prob; "
                                               "tunes the gate of the expected-IoU decoding")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.prob:
        return main_eiou(args)
    paths = sorted(p for d in args.pred for p in glob.glob(f"{d}/*.png"))
    with Pool(12) as pool:
        items = sorted(pool.map(_load, paths, chunksize=16))
    ids = np.array([i for i, _, _ in items])
    preds, gts = [p for _, p, _ in items], [g for _, _, g in items]
    fmt = lambda cms: "comp %.4f  X %.4f  FA %.4f  miss %.4f" % ((competition_miou(cms),) + tuple(
        cell_breakdown(cms)[k] for k in ("iou_when_present", "false_alarm_rate", "miss_rate")))
    base = score(preds, gts)
    print("n = %d | argmax:            %s" % (len(ids), fmt(base)))
    # 2-fold cross-validation over blocks of 20 frames: thresholds tuned on one half, scored on the other
    half = (ids // 20) % 2 == 0
    cv = np.zeros_like(base)
    for a, b in ((half, ~half), (~half, half)):
        t = tune([preds[k] for k in np.where(a)[0]], [gts[k] for k in np.where(a)[0]])
        cv[b] = score([preds[k] for k in np.where(b)[0]], [gts[k] for k in np.where(b)[0]], t)
    print("min-area, 2-fold CV:        %s" % fmt(cv))
    t = tune(preds, gts)
    print("thresholds (tuned on all):  %s" % t.tolist())
    if args.out:
        json.dump({"min_area": t.tolist(), "cv_comp": competition_miou(cv), "argmax_comp": competition_miou(base), "n": int(len(ids))},
                  open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
