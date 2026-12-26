"""Which feature levels of the trained model carry the information that decides the speckle labels, and what does
each fusion step do with it?

The trained model is frozen.  For sampled pixels of validation images (never seen in training) the features of every
level are read out at the pixel position (bilinear up-sampling, as in the decoder):

    rgb1 / rgb7   the pixel itself / its 7x7 RGB neighbourhood
    s1 s2 s4 s8   convolutional pyramid on the image (stride 1 / 2 / 4 / 8)
    v             projected ViT features
    d8 d4 d2 d1   decoder features after each fusion step (d1 feeds the classifier)

A probe (linear, and an MLP with two hidden layers) is trained on the pixels of one set of validation images and
tested on the pixels of other validation images (different 20-frame blocks); accuracy is reported separately for
the speckle / edge-band / interior regions.  "in(dX)" is the concatenation a fusion block receives, "dX" what it
returns - the probe sees a single pixel position, the fusion block a 5x5 neighbourhood.

    python code/analysis/layer_probe.py --ckpt runs/vitl_e80_s15ft_f4/ckpt.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import NUM_CLASSES, UAVDataset, fold_ids, normalize  # noqa: E402
from detail_regions import regions  # noqa: E402
from model import build_model, pad_to_multiple  # noqa: E402

NAMES = ["speckle", "edge", "interior"]
SETS = [("rgb1", ["rgb1"]), ("rgb7", ["rgb7"]), ("s1", ["s1"]), ("s2", ["s2"]), ("s4", ["s4"]), ("s8", ["s8"]),
        ("s1+s2+s4+s8 (image pyramid)", ["s1", "s2", "s4", "s8"]), ("v (ViT)", ["v"]),
        ("in(d8) = v + s8", ["v", "s8"]), ("d8", ["d8"]),
        ("in(d4) = d8 + s4", ["d8", "s4"]), ("d4", ["d4"]),
        ("in(d2) = d4 + s2", ["d4", "s2"]), ("d2", ["d2"]),
        ("in(d1) = d2 + s1", ["d2", "s1"]), ("d1", ["d1"]),
        ("all inputs: v + s1 + s2 + s4 + s8", ["v", "s1", "s2", "s4", "s8"]),
        ("d1 + s1 + rgb7", ["d1", "s1", "rgb7"]), ("d1 + all inputs + rgb7", ["d1", "v", "s1", "s2", "s4", "s8", "rgb7"])]


@torch.no_grad()
def features(model, x):
    """Every intermediate feature map of UAVSegNet.forward_base, up-sampled to the image size."""
    h, w = x.shape[-2:]
    p = model.patch
    vh, vw = round(h * model.vit_scale / p) * p, round(w * model.vit_scale / p) * p
    xv = x if (vh, vw) == (h, w) else F.interpolate(x, size=(vh, vw), mode="bilinear", align_corners=False)
    feats = model.vit.forward_intermediates(xv, indices=model.idx, norm=True, output_fmt="NCHW", intermediates_only=True)
    v = model.vit_proj(torch.cat(feats, 1))
    s1 = model.s1(x); s2 = model.s2(s1); s4 = model.s4(s2); s8 = model.s8(s4)
    up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    d8 = model.d8(torch.cat([up(v, s8), s8], 1))
    d4 = model.d4(torch.cat([up(d8, s4), s4], 1))
    d2 = model.d2(torch.cat([up(d4, s2), s2], 1))
    d1 = model.d1(torch.cat([up(d2, s1), s1], 1))
    out = {"s1": s1, "s2": s2, "s4": s4, "s8": s8, "v": v, "d8": d8, "d4": d4, "d2": d2, "d1": d1}
    return {k: up(t.float(), s1) for k, t in out.items()}, model.head(d1).float()


def collect(model, ids, per_region, dev, rng):
    store, lab, reg, pred = {}, [], [], []
    for x, y, i in UAVDataset(ids):
        g = y.numpy().astype(np.uint8)
        yy, xx, rr = [], [], []
        for k, r in enumerate(regions(g)[0]):
            r = r.copy()
            r[:3] = r[-3:] = False
            r[:, :3] = r[:, -3:] = False                               # keep the 7x7 patch inside the image
            py, px = np.nonzero(r)
            if len(py) == 0:
                continue
            sel = rng.choice(len(py), min(per_region[k], len(py)), replace=False)
            yy.append(py[sel]); xx.append(px[sel]); rr.append(np.full(len(sel), k))
        yy, xx, rr = np.concatenate(yy), np.concatenate(xx), np.concatenate(rr)
        xn = normalize(x[None].to(dev))
        xp, (h, w) = pad_to_multiple(xn.contiguous(memory_format=torch.channels_last))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f, logits = features(model, xp)
        ty, tx = torch.from_numpy(yy).to(dev), torch.from_numpy(xx).to(dev)
        f["rgb1"] = xn
        patch = F.unfold(xn, 7, padding=3).view(1, 3 * 49, h, w)
        f["rgb7"] = patch
        for k, t in f.items():
            store.setdefault(k, []).append(t[0, :, ty, tx].T.half().cpu())
        pred.append(logits[0, :, ty, tx].argmax(0).cpu())
        lab.append(torch.from_numpy(g[yy, xx].astype(np.int64))); reg.append(torch.from_numpy(rr))
    return {k: torch.cat(v) for k, v in store.items()}, torch.cat(lab), torch.cat(reg), torch.cat(pred)


def probe(xtr, ytr, xte, yte, rte, kind, dev, epochs=12):
    mu, sd = xtr.float().mean(0, keepdim=True), xtr.float().std(0, keepdim=True) + 1e-6
    d = xtr.shape[1]
    net = nn.Linear(d, NUM_CLASSES) if kind == "linear" else nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, NUM_CLASSES))
    net = net.to(dev)
    mu, sd = mu.to(dev), sd.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    n, bs = len(xtr), 8192
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    xtr_d, ytr_d = xtr.to(dev), ytr.to(dev)
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for b in range(n // bs):
            idx = perm[b * bs:(b + 1) * bs]
            loss = F.cross_entropy(net((xtr_d[idx].float() - mu) / sd), ytr_d[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        p = torch.cat([net((xte[b:b + 65536].to(dev).float() - mu) / sd).argmax(1).cpu() for b in range(0, len(xte), 65536)])
    return [float((p[rte == k] == yte[rte == k]).float().mean()) for k in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=240)
    ap.add_argument("--n-test", type=int, default=120)
    ap.add_argument("--per-region", type=int, nargs=3, default=[1500, 600, 600])
    args = ap.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu")
    model = build_model(ck["args"], pretrained=False, train=False).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["ema"])
    model.eval()
    _, va = fold_ids(args.fold)
    blocks = np.unique(va // 20)
    rng = np.random.RandomState(0)
    rng.shuffle(blocks)
    tr_b, te_b = blocks[:len(blocks) * 2 // 3], blocks[len(blocks) * 2 // 3:]              # disjoint 20-frame blocks
    tr_ids = rng.permutation(va[np.isin(va // 20, tr_b)])[:args.n_train]
    te_ids = rng.permutation(va[np.isin(va // 20, te_b)])[:args.n_test]
    t0 = time.time()
    ftr, ytr, rtr, _ = collect(model, np.sort(tr_ids), args.per_region, dev, rng)
    fte, yte, rte, pte = collect(model, np.sort(te_ids), args.per_region, dev, rng)
    del model
    torch.cuda.empty_cache()
    print(f"{args.ckpt}: probe training pixels {len(ytr)} from {len(tr_ids)} images, test pixels {len(yte)} from {len(te_ids)} images "
          f"(validation images of fold {args.fold}; {time.time() - t0:.0f} s)", flush=True)
    print(f"{'features':38s} {'dim':>5s} | linear probe: " + " ".join(f"{n:>8s}" for n in NAMES) + " | MLP probe: " + " ".join(f"{n:>8s}" for n in NAMES), flush=True)
    for name, keys in SETS:
        xtr = torch.cat([ftr[k] for k in keys], 1)
        xte = torch.cat([fte[k] for k in keys], 1)
        lin = probe(xtr, ytr, xte, yte, rte, "linear", dev)
        mlp = probe(xtr, ytr, xte, yte, rte, "mlp", dev)
        print(f"{name:38s} {xtr.shape[1]:5d} |               " + " ".join(f"{a:8.3f}" for a in lin) + " |            " + " ".join(f"{a:8.3f}" for a in mlp), flush=True)
    print(f"{'the model itself (argmax of its logits)':38s} {'':5s} |               " + " ".join(f"{float((pte[rte == k] == yte[rte == k]).float().mean()):8.3f}" for k in range(3)), flush=True)


if __name__ == "__main__":
    main()
