"""Label-free check of how a coarse model behaves on the test weather blocks.

Prints, per test block, the predicted class-area distribution (compared with the training
label distribution via total-variation distance) and the mean confidence.  A model that
breaks on dust / fog shows a much larger distance and lower confidence there.

    python code/analysis/test_shift_check.py --ckpt runs/stage1_dino_vits/model.pt
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from cascade_probe import CACHE, norm_t  # noqa: E402
from dino_head import DinoHead  # noqa: E402

BLOCKS = [("normal 4000-4199", 0, 200), ("rain   4200-4399", 200, 400), ("snow   4400-4599", 400, 600),
          ("fallen 4600-4799", 600, 800), ("dust   4800-4899", 800, 900), ("fog    4900-4999", 900, 1000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feat", default="runs/cache/dino_vits_test.npy")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    feats = np.load(args.feat, mmap_mode="r")
    model = DinoHead(feats.shape[-1])
    model.load_state_dict(torch.load(args.ckpt))
    model.eval()
    frac = np.load(f"{CACHE}/frac4.npy", mmap_mode="r")
    train_dist = np.asarray(frac[::10]).reshape(-1, 16).mean(0) / 16.0
    area, conf = np.zeros((1000, 16)), np.zeros(1000)
    with torch.no_grad():
        for k in range(1000):
            img = cv2.resize(cv2.imread(f"UAV_dataset/test/imgs/{4000 + k}.png"), (400, 300), interpolation=cv2.INTER_AREA)
            f = torch.from_numpy(np.asarray(feats[k]).astype(np.float32)).permute(2, 0, 1)[None]
            p = torch.softmax(model(f, norm_t(img)[None])[0], 0)
            area[k], conf[k] = p.mean((1, 2)).numpy(), float(p.max(0).values.mean())
    print("block               TV-distance to train label distribution   mean confidence   predicted share of class 0")
    for name, a, b in BLOCKS:
        d = area[a:b].mean(0)
        print(f"{name}        {0.5 * np.abs(d - train_dist).sum():.3f}                              {conf[a:b].mean():.3f}             {d[0]:.3f}")
    print("train label share of class 0: %.3f" % train_dist[0])


if __name__ == "__main__":
    main()
