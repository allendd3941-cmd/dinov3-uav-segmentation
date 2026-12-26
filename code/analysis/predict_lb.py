"""Label-free estimate of the test score of a model (no submission, no test label).

Per validation image, regress the competition score on confidence statistics of the
prediction (mean max-probability, share of pixels below several confidence levels,
number of predicted classes); then apply the regression to the test images.
The idea follows "average thresholded confidence" (Garg et al., ICLR 2022).

    python code/analysis/predict_lb.py --ckpt runs/vitb_f4/ckpt.pt
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import UAVDataset, fold_ids, normalize  # noqa: E402
from evaluate import batch_confusion, load_model  # noqa: E402
from metric import iou_from_confusion  # noqa: E402
from model import predict_logits  # noqa: E402


@torch.no_grad()
def features(model, ids, split, dev):
    feats, scores = [], []
    for x, y, _ in DataLoader(UAVDataset(ids, split=split), batch_size=2, num_workers=6):
        x = normalize(x.to(dev)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = predict_logits(model, x, flip=True).softmax(1)
        conf, pred = prob.max(1)
        for c, p, g in zip(conf, pred, y.to(dev)):
            feats.append([float(c.mean())] + [float((c < t).float().mean()) for t in (0.5, 0.7, 0.9)] + [float(len(torch.unique(p))) / 16])
            if split == "train":
                scores.append(iou_from_confusion(batch_confusion(p[None], g[None])[0].cpu().numpy()).mean())
    return np.array(feats), np.array(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, a = load_model(args.ckpt, dev)
    va = fold_ids(a["fold"])[1]
    fv, sv = features(model, va, "train", dev)
    ft, _ = features(model, np.arange(4000, 5000), "test", dev)
    A = lambda f: np.concatenate([f, np.ones((len(f), 1))], 1)
    # 2-fold check of the regression on validation blocks, then fit on all validation images
    half = (va // 20) % 2 == 0
    for tr, te in ((half, ~half), (~half, half)):
        w = np.linalg.lstsq(A(fv[tr]), sv[tr], rcond=None)[0]
        print("regression check: held-out validation half true %.4f predicted %.4f" % (sv[te].mean(), (A(fv[te]) @ w).mean()))
    w = np.linalg.lstsq(A(fv), sv, rcond=None)[0]
    pt = A(ft) @ w
    print("validation score %.4f (flip TTA, argmax)" % sv.mean())
    for name, sl in (("test 4000-4199", slice(0, 200)), ("test 4200-4399", slice(200, 400)), ("test 4400-4599", slice(400, 600)),
                     ("test 4600-4799", slice(600, 800)), ("test dust", slice(800, 900)), ("test fog", slice(900, 1000))):
        print("   predicted %-16s %.4f" % (name, pt[sl].mean()))
    print("predicted test score (all 1000): %.4f   | validation by weather block: %s" % (
        pt.mean(), " ".join("%.3f" % sv[(va // 1000) == k].mean() for k in range(4))))


if __name__ == "__main__":
    main()
