"""Class probabilities of a trained model for a list of training-set image ids (uint8 [16, H, W], flip-averaged),
in the format of infer.py --save-prob.  Used by detail_specialist.py --pair.

    python code/analysis/dump_prob.py --ckpt runs/vitl_e80_s15ft_f4/ckpt.pt --ids 1000 1001 1002 --out runs/pair_prob
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data import UAVDataset, normalize  # noqa: E402
from model import build_model, predict_logits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--ids", type=int, nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = torch.device("cuda")
ck = torch.load(args.ckpt, map_location="cpu")
model = build_model(ck["args"], pretrained=False, train=False).to(dev).to(memory_format=torch.channels_last)
model.load_state_dict(ck["ema"])
model.eval()
os.makedirs(args.out, exist_ok=True)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for x, y, i in UAVDataset(args.ids):
        p = predict_logits(model, normalize(x[None].to(dev)).contiguous(memory_format=torch.channels_last), flip=True).softmax(1)[0]
        np.save(f"{args.out}/{i}.npy", (p / p.sum(0, keepdim=True) * 255).round().clamp(0, 255).byte().cpu().numpy())
        print(i, "accuracy of the model on this image: %.4f" % float((p.argmax(0).cpu() == y).float().mean()), flush=True)
