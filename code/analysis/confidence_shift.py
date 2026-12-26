"""Label-free check of train -> test shift: prediction confidence per image group.

Compares the mean max-probability (and the share of low-confidence pixels) of a model on
its validation fold (clean and with synthetic dust / fog) and on the test blocks.
No test label is used.

    python code/analysis/confidence_shift.py --ckpt runs/vitb_f4/ckpt.pt
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import UAVDataset, fold_ids, normalize  # noqa: E402
from evaluate import load_model  # noqa: E402
from model import predict_logits  # noqa: E402


@torch.no_grad()
def stats(model, ids, split, haze, dev):
    out = []
    for x, _, _ in DataLoader(UAVDataset(ids, split=split, haze_eval=haze), batch_size=2, num_workers=6):
        x = normalize(x.to(dev)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = predict_logits(model, x).softmax(1).max(1)[0]
        out += [(float(a.mean()), float((a < 0.7).float().mean())) for a in p]
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, a = load_model(args.ckpt, dev)
    tr, va = fold_ids(a["fold"])
    groups = [("train (every 20th)", tr[::20], "train", False), ("validation fold", va[::2], "train", False)]
    groups += [("validation weather block %d" % w, va[(va // 1000) == w][::2], "train", False) for w in range(4)]
    groups += [("validation + synthetic dust", va[va % 2 == 0][::2], "train", True), ("validation + synthetic fog", va[va % 2 == 1][::2], "train", True)]
    groups += [("test %d-%d" % (s, s + 199), np.arange(s, s + 200)[::2], "test", False) for s in (4000, 4200, 4400, 4600)]
    groups += [("test 4800-4899 (dust)", np.arange(4800, 4900), "test", False), ("test 4900-4999 (fog)", np.arange(4900, 5000), "test", False)]
    for name, ids, split, haze in groups:
        s = stats(model, ids, split, haze, dev)
        print("%-30s n=%3d  mean max-prob %.4f   share of pixels with max-prob < 0.7: %.4f" % (name, len(ids), s[:, 0].mean(), s[:, 1].mean()), flush=True)


if __name__ == "__main__":
    main()
