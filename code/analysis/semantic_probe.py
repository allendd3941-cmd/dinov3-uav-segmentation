"""CPU planning probe: how well can a *fine-tuned* network learn the region-level semantics?

Classes 14 and 15 are specific object instances (particular trees / particular roofs) that
look like classes 1 and 0, so region-level semantics are not guaranteed to generalise to
new viewpoints.  This probe fine-tunes an ImageNet ResNet on half-resolution images to
predict the majority class of every 8x8-pixel cell (75x100 grid), which is cheap enough
for a CPU, and reports per-class cell-level IoU on the validation split.  The predicted
cell labels are saved so the detail network (trained on ground-truth cell labels) can turn
them into a full-resolution prediction: a real end-to-end score with no oracle input.

    python code/analysis/semantic_probe.py --encoder resnet34 --epochs 24
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cascade_probe import C, CACHE, cbr, jitter, norm_t, split_ids  # noqa: E402
from ensemble_decode_study import hard8_coarse  # noqa: E402
from losses import segmentation_loss  # noqa: E402


class SemNet(nn.Module):
    """ResNet encoder + FPN-style top-down decoder, output at 1/4 of the (half-resolution) input."""

    def __init__(self, encoder="resnet34", width=128):
        super().__init__()
        self.enc = timm.create_model(encoder, pretrained=True, features_only=True, out_indices=(1, 2, 3, 4))
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chs])
        self.smooth = nn.ModuleList([cbr(width, width) for _ in chs])
        self.head = nn.Sequential(cbr(width, width), nn.Conv2d(width, C, 1))

    def forward(self, x):
        feats = self.enc(x)
        y = self.lat[-1](feats[-1])
        y = self.smooth[-1](y)
        for k in range(len(feats) - 2, -1, -1):
            y = self.lat[k](feats[k]) + F.interpolate(y, size=feats[k].shape[-2:], mode="bilinear", align_corners=False)
            y = self.smooth[k](y)
        return self.head(y)


class SemViT(nn.Module):
    """Fine-tuned DINOv2 ViT (global attention) + a shallow image branch for localisation; output 75x100."""

    def __init__(self, name="vit_small_patch14_reg4_dinov2.lvd142m", width=128):
        super().__init__()
        self.enc = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True)
        self.np = self.enc.num_prefix_tokens
        d = self.enc.embed_dim
        self.reduce = nn.Sequential(nn.Conv2d(d, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True), cbr(width, width))
        self.img = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                 nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(cbr(width + 48, width), cbr(width, width))
        self.head = nn.Conv2d(width, C, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        gh, gw = round(h / 14), round(w / 14)
        xv = F.interpolate(x, size=(gh * 14, gw * 14), mode="bilinear", align_corners=False)
        tok = self.enc.forward_features(xv)[:, self.np:]                         # [B, gh*gw, D]
        f = tok.transpose(1, 2).reshape(x.shape[0], -1, gh, gw)
        im = self.img(x)                                                         # [B, 48, h/4, w/4]
        y = F.interpolate(self.reduce(f), size=im.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.fuse(torch.cat([y, im], 1)))


def scale_crop(im, lab, rng, lo=0.7, hi=1.4):
    """Random zoom of image (300x400) and cell labels (75x100) about a random centre, output size unchanged."""
    s = rng.uniform(lo, hi)
    h, w = im.shape[:2]
    cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
    M = np.array([[s, 0, (1 - s) * cx], [0, s, (1 - s) * cy]], dtype=np.float32)
    im2 = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    M4 = M.copy()
    M4[:, 2] = M4[:, 2] / 4.0 + (s - 1) * 0.375                                   # same map in cell coordinates (cell centres at 4i + 1.5)
    lab2 = cv2.warpAffine(lab, M4, (w // 4, h // 4), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return im2, lab2


def cell_confusion(pred, gt):
    return np.bincount(gt.ravel().astype(np.int64) * C + pred.ravel(), minlength=C * C).reshape(C, C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lovasz", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-iters", type=int, default=0, help="stop early (speed test)")
    ap.add_argument("--aug", choices=["basic", "strong"], default="basic", help="strong = basic + random zoom 0.7-1.4")
    ap.add_argument("--enc-lr-mult", type=float, default=0.3)
    ap.add_argument("--out", default="runs/sem_r34")
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "planning probe is CPU-only"
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    imgs = np.load(f"{CACHE}/img_half.npy", mmap_mode="r")          # [4000, 300, 400, 3]
    hard = hard8_coarse()[:, ::2, ::2]                               # [4000, 75, 100] majority class per 8x8 cell
    tr_ids, va_ids = split_ids()
    model = (SemViT() if args.encoder == "dinov2" else SemNet(args.encoder)).to(memory_format=torch.channels_last)
    print("params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    enc = list(model.enc.parameters())
    dec = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    steps = args.epochs * (len(tr_ids) // args.batch)
    opt = torch.optim.AdamW([{"params": enc, "lr": args.lr * args.enc_lr_mult}, {"params": dec, "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * args.enc_lr_mult, args.lr], total_steps=steps, pct_start=0.1)
    rng = np.random.RandomState(0)

    def batch_of(ids):
        xs, ys = [], []
        for i in ids:
            im, lab = np.asarray(imgs[i]), hard[i]
            if rng.rand() < 0.5:
                im, lab = im[:, ::-1], lab[:, ::-1]
            if args.aug == "strong" and rng.rand() < 0.8:
                im, lab = scale_crop(np.ascontiguousarray(im), np.ascontiguousarray(lab), rng)
            xs.append(norm_t(jitter(im, rng)))
            ys.append(torch.from_numpy(np.ascontiguousarray(lab)).long())
        return torch.stack(xs).to(memory_format=torch.channels_last), torch.stack(ys)

    @torch.no_grad()
    def predict(i):
        x = norm_t(np.asarray(imgs[i]))[None]
        logits = model(x) + torch.flip(model(torch.flip(x, dims=[3])), dims=[3])      # flip TTA
        return logits[0].argmax(0).numpy().astype(np.uint8)

    def evaluate(ids):
        model.eval()
        cm = np.zeros((C, C), dtype=np.int64)
        present_gt, present_pr = [], []
        for i in ids:
            p = predict(int(i))
            cm += cell_confusion(p, hard[i])
            present_gt.append(np.bincount(hard[i].ravel(), minlength=C) > 0)
            present_pr.append(np.bincount(p.ravel(), minlength=C) > 0)
        model.train()
        g, p = np.array(present_gt), np.array(present_pr)
        iou = np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1)
        return {"cell_acc": float(np.diag(cm).sum() / cm.sum()), "cell_miou": float(iou.mean()), "cell_iou": np.round(iou, 3).tolist(),
                "recall": np.round(np.diag(cm) / np.maximum(cm.sum(1), 1), 3).tolist(),
                "precision": np.round(np.diag(cm) / np.maximum(cm.sum(0), 1), 3).tolist(),
                "image_false_alarm": np.round((p & ~g).sum(0) / np.maximum((~g).sum(0), 1), 3).tolist(),
                "image_miss": np.round((g & ~p).sum(0) / np.maximum(g.sum(0), 1), 3).tolist()}

    log, t0, it = [], time.time(), 0
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(tr_ids)
        run, nb = 0.0, 0
        for b in range(0, len(perm) - args.batch + 1, args.batch):
            x, y = batch_of(np.sort(perm[b:b + args.batch]))
            loss = segmentation_loss(model(x), y, args.lovasz)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
            nb += 1
            it += 1
            if it % 50 == 0:
                print(f"ep {ep} it {it} loss {run / nb:.4f} {(time.time() - t0) / it:.2f} s/it", flush=True)
            if args.max_iters and it >= args.max_iters:
                return
        rec = {"epoch": ep, "minutes": (time.time() - t0) / 60, "train_loss": run / nb}
        rec.update(evaluate(va_ids[::2]))
        log.append(rec)
        print("EVAL", json.dumps(rec), flush=True)
        json.dump(log, open(f"{args.out}/curve.json", "w"), indent=1)
        torch.save(model.state_dict(), f"{args.out}/model.pt")
    final = evaluate(va_ids)
    print("FINAL", json.dumps(final), flush=True)
    # training-set fit (subset) -> generalisation gap of the instance-level classes
    print("TRAINFIT", json.dumps(evaluate(tr_ids[::18])), flush=True)
    model.eval()
    pred = np.stack([predict(int(i)) for i in va_ids])
    np.savez(f"{args.out}/val_cells.npz", ids=va_ids, pred=pred)
    print("saved predicted cell labels", flush=True)


if __name__ == "__main__":
    main()
