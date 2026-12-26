"""Cache frozen DINOv2 patch features for every train image (CPU, planning probe).

    python code/analysis/extract_dino.py --model vit_small_patch14_reg4_dinov2.lvd142m --scale 1.0 --threads 4
Output: runs/cache/dino_<tag>.npy  float16 [4000, H/14, W/14, D]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import timm
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fog_aug  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--tag", default="vits")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--split", default="train")
    ap.add_argument("--haze", action="store_true", help="apply the deterministic synthetic dust/fog first")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = timm.create_model(args.model, pretrained=True, num_classes=0, dynamic_img_size=True).eval()
    # input size: nearest multiple of the 14-pixel patch to (600, 800) * scale
    gh, gw = round(600 * args.scale / 14), round(800 * args.scale / 14)
    ids = range(4000) if args.split == "train" else range(4000, 5000)
    path = f"runs/cache/dino_{args.tag}_{args.split}{'_haze' if args.haze else ''}.npy"
    disp = np.load(f"runs/cache/disp_{args.split}.npy", mmap_mode="r") if args.haze else None
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(ids), gh, gw, model.num_features))
    for k, i in enumerate(ids):
        img = cv2.imread(f"UAV_dataset/{args.split}/imgs/{i}.png")      # R/B swapped on disk -> already natural RGB
        if args.haze:
            img = fog_aug.deterministic_haze(img, np.asarray(disp[k], dtype=np.float32), i)
        img = cv2.resize(img, (gw * 14, gh * 14), interpolation=cv2.INTER_AREA if args.scale <= 1 else cv2.INTER_CUBIC)
        x = torch.from_numpy(((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))[None]
        with torch.no_grad():
            f = model.forward_features(x)[0, model.num_prefix_tokens:]   # [gh*gw, D], already layer-normed
        out[k] = f.reshape(gh, gw, -1).numpy().astype(np.float16)
        if k % 200 == 0:
            print(args.split, k, flush=True)
    out.flush()
    print("saved", path, out.shape, flush=True)


if __name__ == "__main__":
    main()
