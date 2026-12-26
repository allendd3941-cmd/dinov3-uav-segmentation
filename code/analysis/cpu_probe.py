"""CPU-only feasibility probe: how pixel-accurate can a small full-resolution model get?

Not the final training pipeline.  It trains a small pretrained-encoder U-Net on
native-resolution crops (no resizing: the masks carry 1-pixel detail) and reports
the competition metric on a held-out, block-wise validation split.

    CUDA_VISIBLE_DEVICES="" python code/analysis/cpu_probe.py --iters 3000 --out runs/probe_r34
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metric import breakdown, competition_miou, confusion, dataset_miou  # noqa: E402

NUM_CLASSES = 16
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def split_ids(n=4000, chunk=20, every=10):
    """Block-wise holdout: every 10th chunk of 20 consecutive frames goes to validation.

    Consecutive frames can be near-duplicates, so whole chunks are held out; the
    split is balanced over the four 1000-image weather blocks.
    """
    ids = np.arange(n)
    is_val = (ids // chunk) % every == every - 1
    return ids[~is_val], ids[is_val]


def load_image(root, split, i):
    # Files are stored with R and B swapped: reading with OpenCV (BGR) and using the
    # array as if it were RGB gives natural colours (blue sky, green grass).
    img = cv2.imread(os.path.join(root, split, "imgs", f"{i}.png"), cv2.IMREAD_COLOR)
    return img


def normalize(img):
    x = img.astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


class CropSet(Dataset):
    def __init__(self, root, ids, crop, length, seed=0):
        self.root, self.ids, self.crop, self.length = root, ids, crop, length
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, k):
        rng = np.random.RandomState((self.seed * 1000003 + k) % (2**31))
        i = int(self.ids[rng.randint(len(self.ids))])
        img = load_image(self.root, "train", i)
        msk = cv2.imread(os.path.join(self.root, "train", "masks", f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        h, w = msk.shape
        y, x = rng.randint(0, h - self.crop + 1), rng.randint(0, w - self.crop + 1)
        img, msk = img[y:y + self.crop, x:x + self.crop], msk[y:y + self.crop, x:x + self.crop]
        if rng.rand() < 0.5:
            img, msk = img[:, ::-1], msk[:, ::-1]
        # mild photometric jitter (gamma / gain / per-channel gain)
        f = img.astype(np.float32) / 255.0
        f = np.clip(f ** rng.uniform(0.75, 1.33) * rng.uniform(0.8, 1.2) * rng.uniform(0.92, 1.08, size=3), 0, 1)
        x_t = torch.from_numpy(((f - MEAN) / STD).transpose(2, 0, 1).astype(np.float32).copy())
        return x_t, torch.from_numpy(msk.astype(np.int64).copy())


def conv_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class FullResUNet(nn.Module):
    """Pretrained encoder + U-Net decoder + a stride-1 branch on the raw image.

    The stride-1 branch matters here: labels change at single-pixel scale.
    """

    def __init__(self, encoder="resnet34", dec=(256, 128, 64, 64), stem=32, num_classes=NUM_CLASSES):
        super().__init__()
        self.enc = timm.create_model(encoder, features_only=True, pretrained=True)
        ch = self.enc.feature_info.channels()          # strides 2, 4, 8, 16, 32
        self.stem = nn.Sequential(conv_bn_relu(3, stem), conv_bn_relu(stem, stem))
        blocks, cin = [], ch[-1]
        for skip, cout in zip(ch[-2::-1], dec):
            blocks.append(nn.Sequential(conv_bn_relu(cin + skip, cout), conv_bn_relu(cout, cout)))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.last = nn.Sequential(conv_bn_relu(cin + stem, 48), conv_bn_relu(48, 48))
        self.head = nn.Conv2d(48, num_classes, 1)

    def forward(self, x):
        feats = self.enc(x)
        y = feats[-1]
        for blk, skip in zip(self.blocks, feats[-2::-1]):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, skip], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.last(torch.cat([y, self.stem(x)], 1)))


@torch.no_grad()
def predict_full(model, img, flip_tta=False):
    """Full-resolution logits for one 600x800 image (reflect-pad to a multiple of 32)."""
    h, w = img.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    x = torch.from_numpy(normalize(pad)[None].copy())
    logits = model(x)
    if flip_tta:
        logits = logits + model(torch.flip(x, dims=[3])).flip(3)
    return logits[0, :, :h, :w]


@torch.no_grad()
def evaluate(model, root, ids, transform=None, flip_tta=False, save_dir=None):
    model.eval()
    cms = []
    for i in ids:
        img = load_image(root, "train", int(i))
        if transform is not None:
            img = transform(img, int(i))
        gt = cv2.imread(os.path.join(root, "train", "masks", f"{int(i)}.png"), cv2.IMREAD_GRAYSCALE)
        logits = predict_full(model, img, flip_tta)
        pred = logits.argmax(0).numpy().astype(np.uint8)
        cms.append(confusion(pred, gt))
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"{int(i)}.png"), pred)
            prob = torch.softmax(logits, 0)
            np.save(os.path.join(save_dir, f"{int(i)}_maxprob.npy"), (prob.max(0).values.numpy() * 255).astype(np.uint8))
    model.train()
    return np.stack(cms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="UAV_dataset")
    ap.add_argument("--out", default="runs/probe")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--crop", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=80)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bench", action="store_true", help="time 5 iterations and exit")
    args = ap.parse_args()

    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == "", "probe is CPU-only"
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    tr_ids, va_ids = split_ids()
    print(f"train {len(tr_ids)} val {len(va_ids)}", flush=True)

    model = FullResUNet(args.encoder).to(memory_format=torch.channels_last)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"encoder {args.encoder}  params {n_par:.1f}M", flush=True)
    enc_params = list(model.enc.parameters())
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr * 0.3}, {"params": dec_params, "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.3, args.lr], total_steps=args.iters, pct_start=0.05)

    loader = DataLoader(CropSet(args.root, tr_ids, args.crop, args.iters * args.batch), batch_size=args.batch,
                        num_workers=args.workers, drop_last=True, persistent_workers=True)
    sub_val = va_ids[:: max(1, len(va_ids) // args.eval_n)][: args.eval_n]
    log = []
    t0 = time.time()
    model.train()
    run_loss = 0.0
    for it, (x, y) in enumerate(loader, 1):
        x = x.to(memory_format=torch.channels_last)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run_loss += loss.item()
        if args.bench and it == 6:
            print(f"bench: {(time.time() - t0) / 6:.2f} s/iter (batch {args.batch}, crop {args.crop})", flush=True)
            return
        if it % 50 == 0:
            print(f"it {it:5d}  loss {run_loss / 50:.4f}  {(time.time() - t0) / it:.2f} s/it  elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
            run_loss = 0.0
        if it % args.eval_every == 0 or it == args.iters:
            cms = evaluate(model, args.root, sub_val)
            rec = {"iter": it, "minutes": (time.time() - t0) / 60, "comp_miou": competition_miou(cms), "dataset_miou": dataset_miou(cms)}
            log.append(rec)
            print("EVAL", json.dumps(rec), flush=True)
            json.dump(log, open(os.path.join(args.out, "curve.json"), "w"), indent=1)
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))

    # final: full validation split, with and without flip TTA; keep predictions for post-processing studies
    cms = evaluate(model, args.root, va_ids, save_dir=os.path.join(args.out, "val_pred"))
    np.save(os.path.join(args.out, "val_cms.npy"), cms)
    b = breakdown(cms)
    print("FINAL full val: comp %.4f dataset %.4f" % (competition_miou(cms), dataset_miou(cms)), flush=True)
    for k in ("per_class_score", "present_rate", "iou_when_present", "false_alarm_rate", "miss_rate"):
        print(k, np.round(b[k], 3).tolist(), flush=True)
    cms_tta = evaluate(model, args.root, va_ids, flip_tta=True)
    print("FINAL full val + hflip TTA: comp %.4f dataset %.4f" % (competition_miou(cms_tta), dataset_miou(cms_tta)), flush=True)


if __name__ == "__main__":
    main()
