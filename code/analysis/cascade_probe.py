"""CPU-only two-stage probe used for planning (not the final pipeline).

The masks carry single-pixel detail, so the question "what score is reachable?"
is split into two cheaper questions that a CPU can answer:

  stage1  : how good can *semantics* get?  A small pretrained-encoder U-Net sees the
            image at 1/2 resolution and predicts, for every 4x4 pixel cell, the
            class fractions inside the cell (soft target).
  refine  : how well can *pixel detail* be recovered?  A small stride-1 network sees
            the full-resolution image plus coarse class fractions and predicts the
            full-resolution mask.  With `--coarse oracle` the fractions come from the
            ground truth (ceiling of the refinement step); with `--coarse stage1`
            they come from the stage-1 model (a real end-to-end result).

    python code/analysis/cascade_probe.py cache
    python code/analysis/cascade_probe.py stage1 --epochs 12
    python code/analysis/cascade_probe.py refine --coarse oracle --iters 2000
    python code/analysis/cascade_probe.py refine --coarse stage1 --iters 2000
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from losses import segmentation_loss  # noqa: E402
from metric import breakdown, competition_miou, confusion, dataset_miou  # noqa: E402

C = 16
ROOT = "UAV_dataset"
CACHE = "runs/cache"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def split_ids(n=4000, chunk=20, every=10):
    """Block-wise holdout (whole chunks of 20 consecutive frames), balanced over weather blocks."""
    ids = np.arange(n)
    is_val = (ids // chunk) % every == every - 1
    return ids[~is_val], ids[is_val]


def read_img(i, split="train"):
    # R and B are swapped on disk; OpenCV's BGR array used as-is has natural RGB colours.
    return cv2.imread(f"{ROOT}/{split}/imgs/{i}.png", cv2.IMREAD_COLOR)


def read_mask(i):
    return cv2.imread(f"{ROOT}/train/masks/{i}.png", cv2.IMREAD_GRAYSCALE)


def norm_t(img_u8):
    """uint8 HWC (numpy) -> normalised float CHW tensor."""
    x = (img_u8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def jitter(img_u8, rng):
    f = img_u8.astype(np.float32) / 255.0
    f = np.clip(f ** rng.uniform(0.75, 1.33) * rng.uniform(0.8, 1.2) * rng.uniform(0.92, 1.08, size=3), 0, 1)
    return (f * 255).astype(np.uint8)


def frac_cells(mask, s=4):
    """Class counts (0..s*s) inside every s x s cell: [H/s, W/s, C] uint8."""
    h, w = mask.shape
    oh = np.eye(C, dtype=np.uint8)[mask]                      # [H, W, C]
    return oh.reshape(h // s, s, w // s, s, C).sum(axis=(1, 3)).astype(np.uint8)


# ----------------------------------------------------------------------------- cache
def _cache_one(i):
    img = read_img(i)
    half = cv2.resize(img, (400, 300), interpolation=cv2.INTER_AREA)
    return half, frac_cells(read_mask(i), 4)


def cmd_cache(args):
    os.makedirs(CACHE, exist_ok=True)
    with Pool(args.workers) as pool:
        res = pool.map(_cache_one, range(4000), chunksize=16)
    np.save(f"{CACHE}/img_half.npy", np.stack([r[0] for r in res]))
    np.save(f"{CACHE}/frac4.npy", np.stack([r[1] for r in res]))
    print("cached", flush=True)


# ----------------------------------------------------------------------------- models
def cbr(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Stage1(nn.Module):
    """Pretrained encoder + U-Net decoder that stops at stride 2 of its (half-resolution) input."""

    def __init__(self, encoder="resnet18", dec=(256, 128, 96, 64)):
        super().__init__()
        self.enc = timm.create_model(encoder, features_only=True, pretrained=True)
        ch = self.enc.feature_info.channels()                 # strides 2, 4, 8, 16, 32
        blocks, cin = [], ch[-1]
        for skip, cout in zip(ch[-2::-1], dec):
            blocks.append(nn.Sequential(cbr(cin + skip, cout), cbr(cout, cout)))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(cin, C, 1)

    def forward(self, x):
        feats = self.enc(x)
        y = feats[-1]
        for blk, skip in zip(self.blocks, feats[-2::-1]):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, skip], 1))
        return self.head(y)                                    # [B, C, H/2, W/2] == 1/4 of full resolution


class Refiner(nn.Module):
    """Small stride-1 U-Net (two downsamplings): image + coarse class fractions -> full-res logits."""

    def __init__(self, ch=(32, 64, 128)):
        super().__init__()
        c1, c2, c3 = ch
        self.e1 = nn.Sequential(cbr(3 + C, c1), cbr(c1, c1))
        self.e2 = nn.Sequential(cbr(c1, c2), cbr(c2, c2))
        self.e3 = nn.Sequential(cbr(c2, c3), cbr(c3, c3))
        self.d2 = nn.Sequential(cbr(c3 + c2, c2), cbr(c2, c2))
        self.d1 = nn.Sequential(cbr(c2 + c1, c1), cbr(c1, c1))
        self.head = nn.Conv2d(c1, C, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img, coarse_prob):
        up = F.interpolate(coarse_prob, size=img.shape[-2:], mode="bilinear", align_corners=False)
        x1 = self.e1(torch.cat([img, up], 1))
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        y = self.d2(torch.cat([F.interpolate(x3, scale_factor=2, mode="bilinear", align_corners=False), x2], 1))
        y = self.d1(torch.cat([F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False), x1], 1))
        return self.head(y) + torch.log(up + 1e-3)            # residual on top of the coarse prior


# ----------------------------------------------------------------------------- stage 1
def cmd_stage1(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = args.out
    os.makedirs(out, exist_ok=True)
    imgs = np.load(f"{CACHE}/img_half.npy")                    # [4000, 300, 400, 3]
    frac = np.load(f"{CACHE}/frac4.npy")                       # [4000, 150, 200, 16]
    tr_ids, va_ids = split_ids()
    model = Stage1(args.encoder).to(memory_format=torch.channels_last)
    enc = list(model.enc.parameters())
    dec = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    steps = args.epochs * (len(tr_ids) // args.batch)
    opt = torch.optim.AdamW([{"params": enc, "lr": args.lr * 0.5}, {"params": dec, "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.5, args.lr], total_steps=steps, pct_start=0.1)
    rng = np.random.RandomState(0)
    ch, cw = 288, 384
    log, t0, it = [], time.time(), 0

    def batch_of(ids):
        xs, ys = [], []
        for i in ids:
            y0, x0 = rng.randint(0, 300 - ch + 1) // 2 * 2, rng.randint(0, 400 - cw + 1) // 2 * 2
            im = imgs[i, y0:y0 + ch, x0:x0 + cw]
            fr = frac[i, y0 // 2:(y0 + ch) // 2, x0 // 2:(x0 + cw) // 2]
            if rng.rand() < 0.5:
                im, fr = im[:, ::-1], fr[:, ::-1]
            xs.append(norm_t(jitter(im, rng)))
            ys.append(torch.from_numpy(np.ascontiguousarray(fr.transpose(2, 0, 1))).float() / 16.0)
        return torch.stack(xs).to(memory_format=torch.channels_last), torch.stack(ys)

    @torch.no_grad()
    def predict(i):
        """Class-fraction probabilities for image i at 1/4 resolution: [C, 150, 200]."""
        pad = cv2.copyMakeBorder(imgs[i], 0, 20, 0, 16, cv2.BORDER_REFLECT_101)
        return torch.softmax(model(norm_t(pad)[None])[0, :, :150, :200], 0)

    def evaluate(ids):
        model.eval()
        cms, kl = [], []
        for i in ids:
            p = predict(int(i))
            q = torch.from_numpy(frac[i].transpose(2, 0, 1).astype(np.float32) / 16.0)
            kl.append(float((q * (torch.log(q + 1e-6) - torch.log(p + 1e-6))).sum(0).mean()))
            up = F.interpolate(p[None], size=(600, 800), mode="bilinear", align_corners=False)[0].argmax(0).numpy().astype(np.uint8)
            cms.append(confusion(up, read_mask(int(i))))
        model.train()
        return np.stack(cms), float(np.mean(kl))

    sub = va_ids[::4]
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(tr_ids)
        run = 0.0
        for b in range(0, len(perm) - args.batch + 1, args.batch):
            x, y = batch_of(perm[b:b + args.batch])
            loss = -(y * F.log_softmax(model(x), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
            it += 1
        cms, kl = evaluate(sub)
        rec = {"epoch": ep, "minutes": (time.time() - t0) / 60, "train_loss": run / (len(perm) // args.batch), "val_kl": kl,
               "comp_miou_bilinear_up": competition_miou(cms), "dataset_miou": dataset_miou(cms)}
        log.append(rec)
        print("EVAL", json.dumps(rec), flush=True)
        json.dump(log, open(f"{out}/curve.json", "w"), indent=1)
        torch.save(model.state_dict(), f"{out}/model.pt")

    cms, kl = evaluate(va_ids)
    np.save(f"{out}/val_cms.npy", cms)
    b = breakdown(cms)
    print("FINAL stage1 (bilinear upsample to full res) full val: comp %.4f dataset %.4f  [ceiling of this representation: 0.823]" % (competition_miou(cms), dataset_miou(cms)), flush=True)
    for k in ("iou_when_present", "false_alarm_rate", "miss_rate"):
        print(k, np.round(b[k], 3).tolist(), flush=True)
    # coarse predictions for every image (input of the refinement stage)
    model.eval()
    probs = np.zeros((4000, 150, 200, C), dtype=np.uint8)
    for i in range(4000):
        probs[i] = (predict(i).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    np.save(f"{out}/coarse_probs.npy", probs)
    print("saved coarse probs", flush=True)


# ----------------------------------------------------------------------------- refinement
def cmd_refine(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = args.out
    os.makedirs(out, exist_ok=True)
    if args.coarse == "oracle":
        coarse = np.load(f"{CACHE}/frac4.npy", mmap_mode="r")
        scale = 16.0
    elif args.coarse == "oracle_hard8":
        # region-level semantics only: majority class of every 8x8-pixel cell, no sub-cell
        # information.  All pixel detail has to be recovered from the image itself.
        f4 = np.load(f"{CACHE}/frac4.npy")
        maj = f4.reshape(4000, 75, 2, 100, 2, C).sum(axis=(2, 4), dtype=np.uint16).argmax(-1).astype(np.uint8)
        del f4
        coarse = np.zeros((4000, 150, 200, C), dtype=np.uint8)
        hard = np.repeat(np.repeat(maj, 2, axis=1), 2, axis=2)
        np.put_along_axis(coarse, hard[..., None].astype(np.int64), 16, axis=-1)
        scale = 16.0
    else:
        coarse = np.load(f"{args.stage1}/coarse_probs.npy", mmap_mode="r")
        scale = 255.0
    tr_ids, va_ids = split_ids()
    model = Refiner((args.width, args.width * 2, args.width * 4)).to(memory_format=torch.channels_last)
    print("refiner params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    if args.init:
        model.load_state_dict(torch.load(args.init))     # continue training from an earlier probe
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    rng = np.random.RandomState(0)
    cs = args.crop

    def load_sample(i):
        r = np.random.RandomState()
        img, msk = read_img(i), read_mask(i)
        y0, x0 = r.randint(0, (600 - cs) // 4 + 1) * 4, r.randint(0, (800 - cs) // 4 + 1) * 4
        im, mk = img[y0:y0 + cs, x0:x0 + cs], msk[y0:y0 + cs, x0:x0 + cs]
        co = np.asarray(coarse[i, y0 // 4:(y0 + cs) // 4, x0 // 4:(x0 + cs) // 4]).astype(np.float32) / scale
        if r.rand() < 0.5:
            im, mk, co = im[:, ::-1], mk[:, ::-1], co[:, ::-1]
        return (norm_t(jitter(im, r)), torch.from_numpy(np.ascontiguousarray(co.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(mk)).long())

    @torch.no_grad()
    def evaluate(ids, save_dir=None):
        model.eval()
        cms, cms_coarse = [], []
        for i in ids:
            i = int(i)
            co = torch.from_numpy(np.asarray(coarse[i]).astype(np.float32).transpose(2, 0, 1) / scale)[None]
            gt = read_mask(i)
            logits = model(norm_t(read_img(i))[None], co)
            pred = logits[0].argmax(0).numpy().astype(np.uint8)
            cms.append(confusion(pred, gt))
            base = F.interpolate(co, size=(600, 800), mode="bilinear", align_corners=False)[0].argmax(0).numpy().astype(np.uint8)
            cms_coarse.append(confusion(base, gt))
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(f"{save_dir}/{i}.png", pred)
        model.train()
        return np.stack(cms), np.stack(cms_coarse)

    pool = ThreadPool(args.workers)   # threads: OpenCV releases the GIL
    log, t0, run = [], time.time(), 0.0
    sub = va_ids[::5]
    for it in range(1, args.iters + 1):
        ids = rng.choice(tr_ids, args.batch, replace=False)
        samples = pool.map(load_sample, [int(i) for i in ids])
        x = torch.stack([s[0] for s in samples]).to(memory_format=torch.channels_last)
        co = torch.stack([s[1] for s in samples])
        y = torch.stack([s[2] for s in samples])
        loss = segmentation_loss(model(x, co), y, args.lovasz)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if it % 100 == 0:
            print(f"it {it:5d} loss {run / 100:.4f} {(time.time() - t0) / it:.2f} s/it", flush=True)
            run = 0.0
        if it % args.eval_every == 0 or it == args.iters:
            cms, cms_c = evaluate(sub)
            bd = breakdown(cms)
            rec = {"iter": it, "minutes": (time.time() - t0) / 60, "comp_miou": competition_miou(cms), "dataset_miou": dataset_miou(cms),
                   "coarse_only_comp_miou": competition_miou(cms_c), "iou_when_present": float(np.nanmean(bd["iou_when_present"])),
                   "false_alarm_rate": float(np.nanmean(bd["false_alarm_rate"])), "miss_rate": float(np.nanmean(bd["miss_rate"]))}
            log.append(rec)
            print("EVAL", json.dumps(rec), flush=True)
            json.dump(log, open(f"{out}/curve.json", "w"), indent=1)
            torch.save(model.state_dict(), f"{out}/model.pt")
    pool.close()
    cms, cms_c = evaluate(va_ids, save_dir=f"{out}/val_pred")
    np.save(f"{out}/val_cms.npy", cms)
    b = breakdown(cms)
    print("FINAL refine[%s] full val: comp %.4f dataset %.4f | coarse only: comp %.4f" % (args.coarse, competition_miou(cms), dataset_miou(cms), competition_miou(cms_c)), flush=True)
    for k in ("per_class_score", "present_rate", "iou_when_present", "false_alarm_rate", "miss_rate"):
        print(k, np.round(b[k], 3).tolist(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("cache")
    a.add_argument("--workers", type=int, default=10)
    a = sp.add_parser("stage1")
    a.add_argument("--encoder", default="resnet18")
    a.add_argument("--epochs", type=int, default=12)
    a.add_argument("--batch", type=int, default=12)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--threads", type=int, default=12)
    a.add_argument("--out", default="runs/stage1_r18")
    a = sp.add_parser("refine")
    a.add_argument("--coarse", choices=["oracle", "oracle_hard8", "stage1"], required=True)
    a.add_argument("--stage1", default="runs/stage1_r18")
    a.add_argument("--iters", type=int, default=2000)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--crop", type=int, default=256)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--eval-every", type=int, default=500)
    a.add_argument("--threads", type=int, default=10)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--out", default="runs/refine_oracle")
    a.add_argument("--width", type=int, default=32, help="base channel width of the refiner")
    a.add_argument("--init", default="", help="checkpoint to continue from")
    a.add_argument("--lovasz", type=float, default=0.0, help="weight of the per-image Lovasz-softmax term added to cross-entropy")
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "planning probe is CPU-only: run with CUDA_VISIBLE_DEVICES=''"
    {"cache": cmd_cache, "stage1": cmd_stage1, "refine": cmd_refine}[args.cmd](args)


if __name__ == "__main__":
    main()
