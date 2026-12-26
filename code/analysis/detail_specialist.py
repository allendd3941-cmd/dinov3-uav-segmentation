"""Is the full-resolution capacity of the model what limits the speckle regions?

A dedicated full-resolution network (no down-sampling, `--blocks` residual blocks of width `--width`; the model's
own stride-1 path has 4 convolutions) receives the image and the class probabilities of the trained model and
predicts a correction to its logits.  To keep the test clean it is trained and tested on *validation* images only
(the big model never saw their labels, so its probabilities have the same quality on both sides); the split is by
20-frame blocks.

Readings (error rate in the speckle regions, on the specialist's training images and on its held-out images):
  both go down             -> a deeper full-resolution path finds signal the model misses: change the architecture
  training down, held-out flat -> it can only memorise: the missing information is not in a local image window
  both flat                -> not even fittable with this capacity

    python code/analysis/detail_specialist.py --prob runs/vitl_pl1_ms_f4/val_prob

--pair A B: a different, in-scene test with RGB only.  A and B are two training frames taken from (almost) the same
camera position (sub-pixel shift; found with the frame-difference scan in docs/experiments.md).  The network is
trained on frame A alone and tested on frame B: can the label changes caused by a sub-pixel shift be read from the
image?  Reference: copying the mask of A to B.

    python code/analysis/detail_specialist.py --pair 1001 1002 --iters 3000
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import normalize  # noqa: E402
from detail_regions import regions  # noqa: E402
from metric import per_image_iou  # noqa: E402
from model import ResBlock, conv_bn_relu  # noqa: E402

NAMES = ["speckle", "edge", "interior"]


class Specialist(nn.Module):
    def __init__(self, blocks, width, dilations=(1, 1, 2, 1, 1, 4)):
        super().__init__()
        self.body = nn.Sequential(conv_bn_relu(3 + 16, width), *[ResBlock(width, dilations[k % len(dilations)]) for k in range(blocks)])
        self.head = nn.Conv2d(width, 16, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img_u8, prob_u8):
        p = prob_u8.float() / 255
        x = torch.cat([normalize(img_u8), p], 1).contiguous(memory_format=torch.channels_last)
        return torch.log(p + 1e-3) + self.head(self.body(x)).float()


@torch.no_grad()
def evaluate(net, ids, img, prob, mask, dev):
    net.eval()
    err, cnt, e0 = np.zeros(3), np.zeros(3), np.zeros(3)
    s, s0 = [], []
    for i in ids:
        x = torch.from_numpy(img[i].transpose(2, 0, 1)[None]).to(dev)
        q = torch.from_numpy(prob[i][None]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x, q).argmax(1)[0].cpu().numpy().astype(np.uint8)
        p0, g = prob[i].argmax(0).astype(np.uint8), mask[i]
        for k, r in enumerate(regions(g)[0]):
            err[k] += (p[r] != g[r]).sum(); e0[k] += (p0[r] != g[r]).sum(); cnt[k] += r.sum()
        s.append(np.mean(per_image_iou(p, g))); s0.append(np.mean(per_image_iou(p0, g)))
    net.train()
    return err / cnt, np.mean(s), e0 / cnt, np.mean(s0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", default="", help="validation probabilities of the trained model (infer.py --save-prob)")
    ap.add_argument("--pair", type=int, nargs=2, default=None, help="train on frame A, test on frame B (RGB only)")
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--split", type=int, default=0, help="which quarter of the 20-frame blocks is held out")
    ap.add_argument("--n-train-eval", type=int, default=60)
    ap.add_argument("--speckle-weight", type=float, default=1.0, help="loss weight of pixels inside the speckle regions")
    args = ap.parse_args()
    print(vars(args), flush=True)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    torch.backends.cudnn.benchmark = True

    if args.pair:
        ids = list(args.pair)
    else:
        ids = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{args.prob}/*.npy"))
    img = {i: cv2.cvtColor(cv2.imread(f"UAV_dataset/train/imgs/{i}.png"), cv2.COLOR_BGR2RGB) for i in ids}
    mask = {i: cv2.imread(f"UAV_dataset/train/masks/{i}.png", 0) for i in ids}
    if args.pair:
        prob = {i: np.load(f"{args.prob}/{i}.npy") if args.prob else np.zeros((16,) + mask[i].shape, np.uint8) for i in ids}
        tr, te, tr_eval = [ids[0]], [ids[1]], [ids[0]]
        ga, gb = mask[ids[0]], mask[ids[1]]
        print(f"frame {ids[0]} -> frame {ids[1]}; copying the mask of A to B: " + " ".join(
            f"{n} {(ga[r] != gb[r]).mean():.4f}" for n, r in zip(NAMES, regions(gb)[0])) + f" score {np.mean(per_image_iou(ga, gb)):.4f}", flush=True)
    else:
        prob = {i: np.load(f"{args.prob}/{i}.npy") for i in ids}
        blocks = np.unique([i // 20 for i in ids])
        rng.shuffle(blocks)
        held = set(blocks[args.split::4].tolist())
        te = [i for i in ids if i // 20 in held]
        tr = [i for i in ids if i // 20 not in held]
        tr_eval = [tr[k] for k in np.linspace(0, len(tr) - 1, args.n_train_eval).round().astype(int)]
    speck = {i: regions(mask[i])[0][0] for i in tr} if args.speckle_weight != 1.0 else None
    print(f"specialist: training on {len(tr)} images, held out {len(te)}", flush=True)

    net = Specialist(args.blocks, args.width).to(dev).to(memory_format=torch.channels_last)
    print(f"parameters {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.iters, pct_start=0.05)
    h, w = mask[ids[0]].shape
    c = args.crop

    def report(it, loss, t0):
        a, b = evaluate(net, tr_eval, img, prob, mask, dev), evaluate(net, te, img, prob, mask, dev)
        fmt = lambda r: " ".join(f"{n} {e:.4f}" for n, e in zip(NAMES, r[0])) + f" score {r[1]:.4f}"
        base = lambda r: " ".join(f"{n} {e:.4f}" for n, e in zip(NAMES, r[2])) + f" score {r[3]:.4f}"
        if it == 0 and (args.prob or not args.pair):
            print(f"big model alone | specialist-train images: {base(a)} | held-out images: {base(b)}", flush=True)
        print(f"it {it:5d} loss {loss:.4f} | specialist-train images: {fmt(a)} | held-out images: {fmt(b)} | {(time.time() - t0) / 60:.1f} min", flush=True)

    t0 = time.time()
    report(0, float("nan"), t0)
    run = 0.0
    for it in range(1, args.iters + 1):
        xs, qs, ys, ws = [], [], [], []
        for i in rng.choice(tr, args.batch):
            y0, x0 = rng.randint(0, h - c + 1), rng.randint(0, w - c + 1)
            sl = (slice(y0, y0 + c), slice(x0, x0 + c))
            a, q, m = img[i][sl], prob[i][(slice(None),) + sl], mask[i][sl]
            wt = np.where(speck[i][sl], args.speckle_weight, 1.0).astype(np.float32) if speck is not None else None
            if rng.rand() < 0.5:
                a, q, m = a[:, ::-1], q[:, :, ::-1], m[:, ::-1]
                wt = wt[:, ::-1] if wt is not None else None
            xs.append(a.transpose(2, 0, 1)); qs.append(q); ys.append(m)
            if wt is not None:
                ws.append(wt)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(xs))).to(dev)
        q = torch.from_numpy(np.ascontiguousarray(np.stack(qs))).to(dev)
        y = torch.from_numpy(np.ascontiguousarray(np.stack(ys)).astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x, q)
        loss = F.cross_entropy(logits, y, reduction="none")
        loss = (loss * torch.from_numpy(np.ascontiguousarray(np.stack(ws))).to(dev)).mean() if ws else loss.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run = loss.item() if it == 1 else 0.98 * run + 0.02 * loss.item()
        if it % args.eval_every == 0:
            report(it, run, t0)


if __name__ == "__main__":
    main()
