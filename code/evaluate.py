"""Evaluation with the competition metric (per-image, per-class IoU; see metric.py).

    python code/evaluate.py --ckpt runs/vitb_f4/ckpt.pt --fold 4 --flip        # re-evaluate a checkpoint
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import NUM_CLASSES, UAVDataset, fold_ids, normalize  # noqa: E402
from metric import cell_breakdown, competition_miou, dataset_miou  # noqa: E402
from model import build_model, predict_logits  # noqa: E402

C = NUM_CLASSES


def batch_confusion(pred, gt):
    """Per-image confusion matrices [B, C, C] (rows = ground truth) on the GPU."""
    b = pred.shape[0]
    idx = (gt.flatten(1) * C + pred.flatten(1)) + torch.arange(b, device=pred.device)[:, None] * C * C
    return torch.bincount(idx.flatten(), minlength=b * C * C).view(b, C, C)


def cell_majority(lab, s=8):
    """Majority class of every s x s cell."""
    return F.avg_pool2d(F.one_hot(lab, C).permute(0, 3, 1, 2).float(), s).argmax(1)


@torch.no_grad()
def evaluate(model, ids, dev, flip=False, haze=False, save_dir=None, batch=8, workers=8, split="train"):
    """Returns (per-image confusion matrices [N, C, C], confusion matrix of the 8x8-cell majority labels)."""
    model.eval()
    loader = DataLoader(UAVDataset(ids, split=split, haze_eval=haze), batch_size=batch, num_workers=workers)
    cms, cell_cm = [], torch.zeros(C, C, dtype=torch.long, device=dev)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for x, y, i in loader:
        x = normalize(x.to(dev)).contiguous(memory_format=torch.channels_last)
        y = y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = predict_logits(model, x, flip=flip).argmax(1)
        cms.append(batch_confusion(pred, y).cpu().numpy())
        cell_cm += batch_confusion(cell_majority(pred)[None].flatten(1), cell_majority(y)[None].flatten(1))[0]
        if save_dir:
            for p, k in zip(pred.cpu().numpy().astype(np.uint8), i.tolist()):
                cv2.imwrite(f"{save_dir}/{k}.png", p)
    return np.concatenate(cms), cell_cm.cpu().numpy()


def summarize(cms, cell_cm=None, ids=None):
    b = cell_breakdown(cms)
    inter = np.diagonal(cms, axis1=1, axis2=2)
    gt_n, pr_n = cms.sum(2), cms.sum(1)
    present = gt_n > 0
    iou = inter / np.maximum(gt_n + pr_n - inter, 1)
    out = {"comp": competition_miou(cms), "dataset_miou": dataset_miou(cms), "p_present": b["p_present"], "X": b["iou_when_present"],
           "FA": b["false_alarm_rate"], "miss": b["miss_rate"], "pix_acc": float(inter.sum() / cms.sum()),
           "iou_present": [round(float(iou[:, c][present[:, c]].mean()), 3) if present[:, c].any() else None for c in range(C)],
           "fa_class": [round(float((pr_n[:, c][~present[:, c]] > 0).mean()), 3) if (~present[:, c]).any() else None for c in range(C)]}
    if cell_cm is not None:
        d = np.diag(cell_cm)
        u = cell_cm.sum(0) + cell_cm.sum(1) - d
        out["cell_miou"] = float((d[u > 0] / u[u > 0]).mean())
        out["cell_acc"] = float(d.sum() / cell_cm.sum())
        out["cell_iou"] = [round(float(a / max(b_, 1)), 3) for a, b_ in zip(d, u)]
    if ids is not None:
        old = (np.asarray(ids) // 20) % 10 == 9                     # validation split of the planning probes
        if old.any():
            out["comp_old400"] = competition_miou(cms[old])
    return out


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location="cpu")
    a = ck["args"]
    model = build_model(a, pretrained=False, train=False)
    model.load_state_dict(ck["ema"])
    return model.to(dev).to(memory_format=torch.channels_last).eval(), a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--haze", action="store_true")
    ap.add_argument("--save-dir", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, a = load_model(args.ckpt, dev)
    _, va = fold_ids(a["fold"] if args.fold is None else args.fold)
    cms, cell_cm = evaluate(model, va, dev, flip=args.flip, haze=args.haze, save_dir=args.save_dir)
    print(json.dumps(summarize(cms, cell_cm, va), indent=1))


if __name__ == "__main__":
    main()
