"""CPU study: how much do ensembling and metric-aware decoding add under the competition metric?

Uses the refinement probes (same input information, different width / training length) as
ensemble members, averages their class probabilities and then tunes, with 2-fold
cross-validation over the validation images:
  1. per-class logit biases   (the IoU-optimal decision is not plain argmax)
  2. per-class minimum area   (removes false alarms of absent classes)

    python code/analysis/ensemble_decode_study.py --runs runs/refine_hard8:32 runs/refine_hard8_long:32 runs/refine_hard8_w64:64
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cascade_probe import C, CACHE, Refiner, norm_t, read_img, read_mask, split_ids  # noqa: E402
from metric import cell_breakdown, competition_miou, confusion, iou_from_confusion  # noqa: E402
from postproc_study import remove_small, tune as tune_min_area  # noqa: E402

BIASES = [-1.5, -0.75, -0.35, 0.35, 0.75, 1.5]


def hard8_coarse():
    f4 = np.load(f"{CACHE}/frac4.npy")
    maj = f4.reshape(4000, 75, 2, 100, 2, C).sum(axis=(2, 4), dtype=np.uint16).argmax(-1).astype(np.uint8)
    return np.repeat(np.repeat(maj, 2, axis=1), 2, axis=2)          # [4000, 150, 200] hard labels


def score_cells(logp, gts, bias):
    """Mean of the (image, class) cells for log-probabilities + per-class bias."""
    tot = 0.0
    for lp, g in zip(logp, gts):
        pred = (lp.astype(np.float32) + bias[:, None, None]).argmax(0).astype(np.uint8)
        tot += iou_from_confusion(confusion(pred, g)).mean()
    return tot / len(gts)


def tune_bias(logp, gts, rounds=2):
    bias = np.zeros(C, dtype=np.float32)
    best = score_cells(logp, gts, bias)
    for _ in range(rounds):
        for c in range(C):
            for b in BIASES:
                cand = bias.copy()
                cand[c] += b
                s = score_cells(logp, gts, cand)
                if s > best + 1e-5:
                    best, bias = s, cand
    return bias


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run_dir:width")
    ap.add_argument("--n", type=int, default=160, help="number of validation images used")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    _, va_ids = split_ids()
    ids = va_ids[:: max(1, len(va_ids) // args.n)][: args.n]
    hard = hard8_coarse()
    models = []
    for spec in args.runs:
        d, w = spec.split(":")
        m = Refiner((int(w), int(w) * 2, int(w) * 4))
        m.load_state_dict(torch.load(f"{d}/model.pt"))
        models.append(m.eval())
    gts, single, ens = [], [[] for _ in models], []
    with torch.no_grad():
        for i in ids:
            i = int(i)
            co = torch.zeros(1, C, 150, 200)
            co.scatter_(1, torch.from_numpy(hard[i].astype(np.int64))[None, None], 1.0)
            x = norm_t(read_img(i))[None]
            probs = [torch.softmax(m(x, co)[0], 0) for m in models]
            for k, p in enumerate(probs):
                single[k].append(p.argmax(0).numpy().astype(np.uint8))
            ens.append(torch.log(torch.stack(probs).mean(0) + 1e-6).numpy().astype(np.float16))
            gts.append(read_mask(i))
    comp = lambda preds: competition_miou(np.stack([confusion(p, g) for p, g in zip(preds, gts)]))
    fmt = lambda b: "X %.4f  FA %.4f  miss %.4f" % (b["iou_when_present"], b["false_alarm_rate"], b["miss_rate"])
    for spec, preds in zip(args.runs, single):
        c1 = np.stack([confusion(p, g) for p, g in zip(preds, gts)])
        print("single %-28s comp %.4f | %s" % (spec, competition_miou(c1), fmt(cell_breakdown(c1))))
    half0 = len(ids) // 2
    for spec, preds in zip(args.runs, single):                       # same cross-validated decoding for each member
        r = []
        for tr, te in ((slice(0, half0), slice(half0, None)), (slice(half0, None), slice(0, half0))):
            t1 = tune_min_area(list(zip(preds[tr], gts[tr])))
            r.append(competition_miou(np.stack([confusion(remove_small(p, t1), g) for p, g in zip(preds[te], gts[te])])))
        print("single %-28s + min-area (2-fold CV) %.4f" % (spec, np.mean(r)))
    ens_pred = [lp.astype(np.float32).argmax(0).astype(np.uint8) for lp in ens]
    cms = np.stack([confusion(p, g) for p, g in zip(ens_pred, gts)])
    print("ensemble (mean prob, argmax)        comp %.4f | %s" % (competition_miou(cms), fmt(cell_breakdown(cms))))
    # 2-fold cross-validated decoding
    half = len(ids) // 2
    folds = [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]
    r_plain, r_bias, r_both, r_area = [], [], [], []
    for tr, te in folds:
        bias = tune_bias(ens[tr], gts[tr])
        pred_tr = [(lp.astype(np.float32) + bias[:, None, None]).argmax(0).astype(np.uint8) for lp in ens[tr]]
        pred_te = [(lp.astype(np.float32) + bias[:, None, None]).argmax(0).astype(np.uint8) for lp in ens[te]]
        t = tune_min_area(list(zip(pred_tr, gts[tr])))
        t0 = tune_min_area(list(zip(ens_pred[tr], gts[tr])))
        te_gt = gts[te]
        r_plain.append(competition_miou(np.stack([confusion(p, g) for p, g in zip(ens_pred[te], te_gt)])))
        r_area.append(competition_miou(np.stack([confusion(remove_small(p, t0), g) for p, g in zip(ens_pred[te], te_gt)])))
        r_bias.append(competition_miou(np.stack([confusion(p, g) for p, g in zip(pred_te, te_gt)])))
        both = np.stack([confusion(remove_small(p, t), g) for p, g in zip(pred_te, te_gt)])
        r_both.append(competition_miou(both))
        print("  fold: bias %s" % np.round(bias, 2).tolist())
        print("  fold: after bias + min-area  %s" % fmt(cell_breakdown(both)))
        area_only = np.stack([confusion(remove_small(p, t0), g) for p, g in zip(ens_pred[te], te_gt)])
        print("  fold: after min-area only    %s" % fmt(cell_breakdown(area_only)))
    print("cross-validated: ensemble %.4f | + min-area %.4f | + bias %.4f | + bias + min-area %.4f" % (
        np.mean(r_plain), np.mean(r_area), np.mean(r_bias), np.mean(r_both)))


if __name__ == "__main__":
    main()
