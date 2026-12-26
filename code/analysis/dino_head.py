"""CPU planning probe: semantic stage built on *frozen* DINOv2 features.

A light convolutional head is trained on cached DINOv2 patch features (plus a shallow
branch on the half-resolution image for edge localisation) to predict the class
fractions of every 4x4-pixel cell.  This approximates, at CPU cost, the semantic
quality a strong pretrained backbone gives; the real pipeline fine-tunes the backbone.

    python code/analysis/extract_dino.py
    python code/analysis/dino_head.py --feat runs/cache/dino_vits_train.npy --epochs 6
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fog_aug  # noqa: E402
from cascade_probe import C, CACHE, cbr, norm_t, read_mask, split_ids  # noqa: E402
from metric import breakdown, competition_miou, confusion, dataset_miou  # noqa: E402


class DinoHead(nn.Module):
    def __init__(self, dim, mid=128, img_ch=48, out_ch=96):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(dim, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True), cbr(mid, mid))
        self.mid = cbr(mid, mid)
        self.img = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), cbr(32, img_ch))
        self.fuse = nn.Sequential(cbr(mid + img_ch, out_ch), cbr(out_ch, out_ch))
        self.head = nn.Conv2d(out_ch, C, 1)

    def forward(self, feat, img_half):
        y = self.reduce(feat)                                              # patch grid
        y = self.mid(F.interpolate(y, size=(75, 100), mode="bilinear", align_corners=False))
        y = F.interpolate(y, size=(150, 200), mode="bilinear", align_corners=False)
        return self.head(self.fuse(torch.cat([y, self.img(img_half)], 1)))  # [B, C, 150, 200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="runs/cache/dino_vits_train.npy")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", default="runs/stage1_dino_vits")
    ap.add_argument("--haze-feat", default="", help="features of the synthetically hazed images (enables dust/fog evaluation)")
    ap.add_argument("--haze-train", type=float, default=0.0, help="probability of using the hazed version of a training image")
    ap.add_argument("--init", default="", help="checkpoint to start from")
    ap.add_argument("--no-save-probs", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "planning probe is CPU-only"
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)

    feats = np.load(args.feat, mmap_mode="r")                    # [4000, gh, gw, D] float16
    imgs = np.load(f"{CACHE}/img_half.npy", mmap_mode="r")
    frac = np.load(f"{CACHE}/frac4.npy", mmap_mode="r")
    tr_ids, va_ids = split_ids()
    model = DinoHead(feats.shape[-1]).to(memory_format=torch.channels_last)
    print("head params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    steps = max(1, args.epochs * (len(tr_ids) // args.batch))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    rng = np.random.RandomState(0)

    hfeats = np.load(args.haze_feat, mmap_mode="r") if args.haze_feat else None
    disp = np.load(f"{CACHE}/disp_train.npy", mmap_mode="r") if args.haze_feat else None
    if args.init:
        model.load_state_dict(torch.load(args.init))

    def inputs(ids, haze=None):
        """haze: None (clean) or a boolean per id selecting the synthetically hazed version."""
        haze = [False] * len(ids) if haze is None else haze
        f = torch.from_numpy(np.stack([np.asarray((hfeats if h else feats)[i]) for i, h in zip(ids, haze)]).astype(np.float32)).permute(0, 3, 1, 2)
        x = torch.stack([norm_t(fog_aug.deterministic_haze(np.asarray(imgs[i]), np.asarray(disp[i], dtype=np.float32), int(i)) if h else np.asarray(imgs[i]))
                         for i, h in zip(ids, haze)])
        return f.contiguous(memory_format=torch.channels_last), x.contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def predict(i, haze=False):
        f, x = inputs([int(i)], [haze])
        return torch.softmax(model(f, x)[0], 0)

    def evaluate(ids, haze=False):
        model.eval()
        cms, kl = [], []
        for i in ids:
            p = predict(i, haze)
            q = torch.from_numpy(np.asarray(frac[i]).transpose(2, 0, 1).astype(np.float32) / 16.0)
            kl.append(float((q * (torch.log(q + 1e-6) - torch.log(p + 1e-6))).sum(0).mean()))
            up = F.interpolate(p[None], size=(600, 800), mode="bilinear", align_corners=False)[0].argmax(0).numpy().astype(np.uint8)
            cms.append(confusion(up, read_mask(int(i))))
        model.train()
        return np.stack(cms), float(np.mean(kl))

    log, t0 = [], time.time()
    sub = va_ids[::4]
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(tr_ids)
        run, nb = 0.0, 0
        for b in range(0, len(perm) - args.batch + 1, args.batch):
            ids = np.sort(perm[b:b + args.batch])
            f, x = inputs(ids, list(rng.rand(len(ids)) < args.haze_train) if args.haze_train > 0 else None)
            y = torch.from_numpy(np.stack([np.asarray(frac[i]) for i in ids]).astype(np.float32) / 16.0).permute(0, 3, 1, 2)
            loss = -(y * F.log_softmax(model(f, x), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
            nb += 1
            if nb % 50 == 0:
                print(f"ep {ep} it {nb} loss {run / nb:.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
        cms, kl = evaluate(sub)
        rec = {"epoch": ep, "minutes": (time.time() - t0) / 60, "train_loss": run / nb, "val_kl": kl,
               "comp_miou_bilinear_up": competition_miou(cms), "dataset_miou": dataset_miou(cms)}
        log.append(rec)
        print("EVAL", json.dumps(rec), flush=True)
        json.dump(log, open(f"{args.out}/curve.json", "w"), indent=1)
        torch.save(model.state_dict(), f"{args.out}/model.pt")

    cms, kl = evaluate(va_ids)
    np.save(f"{args.out}/val_cms.npy", cms)
    b = breakdown(cms)
    print("FINAL dino head (bilinear upsample) full val: comp %.4f dataset %.4f kl %.4f" % (competition_miou(cms), dataset_miou(cms), kl), flush=True)
    for k in ("iou_when_present", "false_alarm_rate", "miss_rate"):
        print(k, np.round(b[k], 3).tolist(), flush=True)
    if hfeats is not None:
        # same validation images with synthetic dust (even index) / fog (odd index)
        clean_iou = np.stack([np.diag(c) / np.maximum(c.sum(0) + c.sum(1) - np.diag(c), 1) for c in cms])
        for name, sel in (("dust", va_ids[va_ids % 2 == 0]), ("fog", va_ids[va_ids % 2 == 1])):
            hc, _ = evaluate(sel, haze=True)
            cc = cms[np.isin(va_ids, sel)]
            print("HAZE %s: clean comp %.4f -> hazed comp %.4f  (n=%d)" % (name, competition_miou(cc), competition_miou(hc), len(sel)), flush=True)
        np.save(f"{args.out}/val_cms_clean.npy", cms)
    if args.no_save_probs:
        return
    model.eval()
    probs = np.zeros((4000, 150, 200, C), dtype=np.uint8)
    for i in range(4000):
        probs[i] = (predict(i).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    np.save(f"{args.out}/coarse_probs.npy", probs)
    print("saved coarse probs", flush=True)


if __name__ == "__main__":
    main()
