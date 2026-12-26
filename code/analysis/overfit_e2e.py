"""End-to-end small-sample overfitting test of the complete model (ViT + pyramid + decoder, every parameter trainable).

Question: can the model, as built, reproduce the pixel-exact labels of the foliage "speckle" regions at all when it
is allowed to memorise a handful of images?  (The earlier memorisation test only trained a refinement head on a
frozen model.)

  * N training images, no augmentation, no drop-path, BatchNorm statistics frozen (so the training-time and the
    evaluation-time network are the same function), constant learning rate, same loss as train.py unless --loss ce.
  * Every --eval-every iterations: error rate in the speckle / edge-band / interior regions (detail_regions.regions)
    and the competition score, on the N memorised images and on N held-out validation images.

    python code/analysis/overfit_e2e.py --init runs/vitl_e80_s15ft_f4/ckpt.pt --n 16 --iters 1200
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import NUM_CLASSES, UAVDataset, fold_ids, normalize  # noqa: E402
from detail_regions import regions  # noqa: E402
from losses import lovasz_softmax_batched  # noqa: E402
from metric import per_image_iou  # noqa: E402
from model import build_model, pad_to_multiple  # noqa: E402
from train import param_groups  # noqa: E402

NAMES = ["speckle", "edge", "interior"]


@torch.no_grad()
def evaluate(model, items, dev):
    err, cnt, score = np.zeros(3), np.zeros(3), []
    for x, y in items:
        xp, (h, w) = pad_to_multiple(normalize(x[None].to(dev)).contiguous(memory_format=torch.channels_last))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(xp)[0][..., :h, :w].float().argmax(1)[0].cpu().numpy().astype(np.uint8)
        g = y.numpy().astype(np.uint8)
        for k, r in enumerate(regions(g)[0]):
            err[k] += (p[r] != g[r]).sum()
            cnt[k] += r.sum()
        score.append(np.mean(per_image_iou(p, g)))
    return err / np.maximum(cnt, 1), float(np.mean(score)), err.sum() / cnt.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--enc-lr", type=float, default=3e-5)
    ap.add_argument("--layer-decay", type=float, default=0.9)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--loss", choices=["full", "ce"], default="full", help="full = CE + Lovasz + 0.4 aux (train.py); ce = cross-entropy only")
    ap.add_argument("--vit-scale", type=float, default=None, help="default: the scale stored in the checkpoint")
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(args.init, map_location="cpu")
    cfg = dict(ck["args"])
    cfg["drop_path"] = 0.0
    if args.vit_scale:
        cfg["vit_scale"] = args.vit_scale
    model = build_model(cfg, pretrained=False).to(dev).to(memory_format=torch.channels_last)
    print("init", model.load_state_dict(ck["ema"], strict=False), "| ViT scale", cfg.get("vit_scale", 1.0), "| args", vars(args), flush=True)
    model.vit.set_grad_checkpointing(True)
    model.eval()                                                      # BatchNorm statistics stay fixed; drop-path is 0

    tr_ids, va_ids = fold_ids(args.fold)
    pick = lambda ids: [int(ids[k]) for k in np.linspace(0, len(ids) - 1, args.n).round().astype(int)]
    load = lambda ids: [(x, y) for x, y, _ in UAVDataset(ids)]
    train_items, val_items = load(pick(tr_ids)), load(pick(va_ids))
    print("memorised images:", pick(tr_ids), "\nheld-out images:", pick(va_ids), flush=True)

    opt = torch.optim.AdamW(param_groups(model, args.lr, args.enc_lr, args.layer_decay, 0.0), betas=(0.9, 0.999))
    base = [g["lr"] for g in opt.param_groups]

    def report(it, loss, t0):
        tr, va = evaluate(model, train_items, dev), evaluate(model, val_items, dev)
        print(f"it {it:5d} passes {it * args.batch / args.n:6.1f} loss {loss:.4f} | memorised: "
              + " ".join(f"{n} {e:.4f}" for n, e in zip(NAMES, tr[0])) + f" all {tr[2]:.4f} score {tr[1]:.4f} | held-out: "
              + " ".join(f"{n} {e:.4f}" for n, e in zip(NAMES, va[0])) + f" all {va[2]:.4f} score {va[1]:.4f} | {(time.time() - t0) / 60:.1f} min", flush=True)

    t0 = time.time()
    report(0, float("nan"), t0)
    rng = np.random.RandomState(args.seed)
    order, run = [], 0.0
    for it in range(1, args.iters + 1):
        if len(order) < args.batch:
            order += list(rng.permutation(args.n))
        idx, order = order[:args.batch], order[args.batch:]
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, it / 20)
        x = normalize(torch.stack([train_items[k][0] for k in idx]).to(dev)).contiguous(memory_format=torch.channels_last)
        y = torch.stack([train_items[k][1] for k in idx]).to(dev)
        xp, (h, w) = pad_to_multiple(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, aux = model(xp)
        logits = logits[..., :h, :w].float()
        loss = F.cross_entropy(logits, y)
        if args.loss == "full":
            frac = F.avg_pool2d(F.one_hot(y, NUM_CLASSES).permute(0, 3, 1, 2).float(), 8)
            a = aux[..., :frac.shape[-2], :frac.shape[-1]].float()
            loss = loss + lovasz_softmax_batched(logits, y) + 0.4 * (-(frac * F.log_softmax(a, 1)).sum(1).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run = loss.item() if it == 1 else 0.95 * run + 0.05 * loss.item()
        if it % args.eval_every == 0:
            report(it, run, t0)


if __name__ == "__main__":
    main()
