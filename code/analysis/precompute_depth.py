"""Monocular depth (relative disparity) for every image, used for depth-aware fog / dust synthesis.

Uses the public pretrained Depth-Anything-V2-Small model.  Output: float16 disparity at
half resolution (300x400), larger = closer.

    python code/analysis/precompute_depth.py --split train --threads 2
"""
import argparse
import os

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/cache")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    name = "depth-anything/Depth-Anything-V2-Small-hf"
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForDepthEstimation.from_pretrained(name).eval()
    ids = range(4000) if args.split == "train" else range(4000, 5000)
    out = np.zeros((len(ids), 300, 400), dtype=np.float16)
    for k, i in enumerate(ids):
        # files have R/B swapped, so the OpenCV array is already natural RGB
        img = cv2.imread(f"UAV_dataset/{args.split}/imgs/{i}.png")
        with torch.no_grad():
            d = model(**proc(images=img, return_tensors="pt")).predicted_depth[0].numpy()
        out[k] = cv2.resize(d, (400, 300), interpolation=cv2.INTER_LINEAR)
        if k % 200 == 0:
            print(args.split, k, flush=True)
    os.makedirs(args.out, exist_ok=True)
    np.save(f"{args.out}/disp_{args.split}.npy", out)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
