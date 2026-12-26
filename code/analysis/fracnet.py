"""CPU planning probe: can sub-cell class fractions be predicted from the image?

Factorises the detail problem.  Input: the full-resolution image, losslessly rearranged to
1/4 resolution (pixel-unshuffle: every 4x4 patch -> 48 channels), plus region-level
semantics (majority class of each 8x8 cell, from the ground truth).  Output: the class
fractions inside every 4x4 cell.  The predicted fractions can then be fed to the
refinement network that was trained on ground-truth fractions (probe P4).

    python code/analysis/fracnet.py --iters 6000
"""
import argparse
import json
import os
import sys
import time
from multiprocessing.pool import ThreadPool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cascade_probe import C, CACHE, Refiner, cbr, jitter, norm_t, read_img, read_mask, split_ids  # noqa: E402
from ensemble_decode_study import hard8_coarse  # noqa: E402
from metric import breakdown, competition_miou, confusion  # noqa: E402


class Block(nn.Module):
    def __init__(self, ch, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        return F.relu(x + self.b2(self.c2(y)), inplace=True)


class FracNet(nn.Module):
    def __init__(self, ch=96, dilations=(1, 1, 2, 1, 4, 1)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(48 + C, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True), cbr(ch, ch))
        self.body = nn.Sequential(*[Block(ch, d) for d in dilations])
        self.head = nn.Conv2d(ch, C, 1)

    def forward(self, img, hard_onehot):
        x = torch.cat([F.pixel_unshuffle(img, 4), hard_onehot], 1)
        return self.head(self.body(self.stem(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--refiner", default="runs/refine_oracle/model.pt")
    ap.add_argument("--out", default="runs/fracnet")
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "planning probe is CPU-only"
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    frac = np.load(f"{CACHE}/frac4.npy", mmap_mode="r")
    hard = hard8_coarse()
    tr_ids, va_ids = split_ids()
    model = FracNet().to(memory_format=torch.channels_last)
    print("fracnet params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    refiner = Refiner()
    refiner.load_state_dict(torch.load(args.refiner))
    refiner.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    cs = args.crop

    def onehot(h):
        t = torch.zeros(C, *h.shape)
        return t.scatter_(0, torch.from_numpy(h.astype(np.int64))[None], 1.0)

    def sample(i):
        r = np.random.RandomState()
        img = read_img(i)
        y0, x0 = r.randint(0, (600 - cs) // 8 + 1) * 8, r.randint(0, (800 - cs) // 8 + 1) * 8
        im = img[y0:y0 + cs, x0:x0 + cs]
        fr = np.asarray(frac[i, y0 // 4:(y0 + cs) // 4, x0 // 4:(x0 + cs) // 4]).astype(np.float32) / 16.0
        hd = hard[i, y0 // 4:(y0 + cs) // 4, x0 // 4:(x0 + cs) // 4]
        if r.rand() < 0.5:
            im, fr, hd = im[:, ::-1], fr[:, ::-1], hd[:, ::-1]
        return norm_t(jitter(im, r)), onehot(np.ascontiguousarray(hd)), torch.from_numpy(np.ascontiguousarray(fr.transpose(2, 0, 1)))

    @torch.no_grad()
    def evaluate(ids, save=None):
        model.eval()
        cms, cms_arg, kl = [], [], []
        for i in ids:
            i = int(i)
            x, h = norm_t(read_img(i))[None], onehot(hard[i])[None]
            p = torch.softmax(model(x, h), 1)                               # predicted cell fractions [1, C, 150, 200]
            q = torch.from_numpy(np.asarray(frac[i]).transpose(2, 0, 1).astype(np.float32) / 16.0)
            kl.append(float((q * (torch.log(q + 1e-6) - torch.log(p[0] + 1e-6))).sum(0).mean()))
            gt = read_mask(i)
            pred = refiner(x, p)[0].argmax(0).numpy().astype(np.uint8)       # refinement net trained on GT fractions
            cms.append(confusion(pred, gt))
            up = F.interpolate(p, size=(600, 800), mode="bilinear", align_corners=False)[0].argmax(0).numpy().astype(np.uint8)
            cms_arg.append(confusion(up, gt))
            if save:
                os.makedirs(save, exist_ok=True)
                import cv2
                cv2.imwrite(f"{save}/{i}.png", pred)
        model.train()
        return np.stack(cms), np.stack(cms_arg), float(np.mean(kl))

    pool = ThreadPool(4)
    rng = np.random.RandomState(0)
    log, t0, run = [], time.time(), 0.0
    sub = va_ids[::5]
    for it in range(1, args.iters + 1):
        ids = rng.choice(tr_ids, args.batch, replace=False)
        ss = pool.map(sample, [int(i) for i in ids])
        x = torch.stack([s[0] for s in ss]).to(memory_format=torch.channels_last)
        h, y = torch.stack([s[1] for s in ss]), torch.stack([s[2] for s in ss])
        loss = -(y * F.log_softmax(model(x, h), 1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if it % 200 == 0:
            print(f"it {it:5d} loss {run / 200:.4f} {(time.time() - t0) / it:.2f} s/it", flush=True)
            run = 0.0
        if it % args.eval_every == 0 or it == args.iters:
            cms, cms_arg, kl = evaluate(sub)
            bd = breakdown(cms)
            rec = {"iter": it, "minutes": (time.time() - t0) / 60, "val_kl": kl, "comp_refined": competition_miou(cms),
                   "comp_bilinear": competition_miou(cms_arg), "iou_when_present": float(np.nanmean(bd["iou_when_present"])),
                   "false_alarm_rate": float(np.nanmean(bd["false_alarm_rate"])), "miss_rate": float(np.nanmean(bd["miss_rate"]))}
            log.append(rec)
            print("EVAL", json.dumps(rec), flush=True)
            json.dump(log, open(f"{args.out}/curve.json", "w"), indent=1)
            torch.save(model.state_dict(), f"{args.out}/model.pt")
    cms, cms_arg, kl = evaluate(va_ids, save=f"{args.out}/val_pred")
    np.save(f"{args.out}/val_cms.npy", cms)
    print("FINAL fracnet -> refiner, full val: comp %.4f | bilinear only %.4f | kl %.4f" % (competition_miou(cms), competition_miou(cms_arg), kl), flush=True)


if __name__ == "__main__":
    main()
