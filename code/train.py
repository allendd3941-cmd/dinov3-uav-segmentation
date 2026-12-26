"""Training entry point.

    python code/train.py --name vitb_f4 --backbone vit_base_patch16_dinov3.lvd1689m --fold 4 --epochs 30

Writes runs/<name>/{config.json, log.jsonl, ckpt.pt, val_cms.npy, val_pred/*.png} and the
training curves fig/<name>_curves.png (regenerated after every evaluation).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import NUM_CLASSES, UAVDataset, fold_ids, normalize  # noqa: E402
from evaluate import evaluate, summarize  # noqa: E402
from losses import lovasz_softmax_batched  # noqa: E402
from model import build_model, pad_to_multiple  # noqa: E402


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--fold", type=int, default=4, help="validation fold (0-4); -1 = train on all images")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate of the decoder / detail branch")
    ap.add_argument("--enc-lr", type=float, default=1e-4, help="learning rate of the last ViT block")
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--vit-scale", type=float, default=1.0, help="resize factor of the image fed to the ViT")
    ap.add_argument("--vit-jitter", type=float, nargs=2, default=None,
                    help="random factor on the ViT input scale, drawn every iteration, e.g. 0.75 1.25 (scale augmentation "
                         "of the semantic branch only; the masks and the detail branch stay pixel-exact)")
    ap.add_argument("--cnn", default="", help="optional pretrained CNN for the high-resolution features, e.g. convnext_tiny.dinov3_lvd1689m")
    ap.add_argument("--cnn-scale", type=float, default=2.0, help="resize factor of the image fed to the CNN")
    ap.add_argument("--cnn-level", type=int, default=2, choices=[1, 2], help="finest decoder level that receives CNN features: 2 (stride 2 / 4 / 8) "
                                                                             "or 1 (stride 1 / 2 / 4; use with --cnn-scale 4)")
    ap.add_argument("--vflip", action="store_true", help="augmentation: vertical flip with probability 0.5 (keeps the pixel-exact image / label relation)")
    ap.add_argument("--rot90", action="store_true", help="augmentation: rotate the whole batch by 90 degrees with probability 0.5 (no resampling)")
    ap.add_argument("--speckle-weight", type=float, default=1.0, help="cross-entropy weight of the pixels inside speckle regions (7x7 neighbourhoods "
                                                                      "in which more than 40%% of the pixels touch another class)")
    ap.add_argument("--val-chunk", type=int, default=20, help="length of the validation blocks: 20 = interleaved with training blocks (default), "
                                                             "200 = one contiguous run per 1000-image weather segment")
    ap.add_argument("--ohem", type=float, default=0.0, help="if > 0: cross-entropy over this fraction of hardest pixels only (online hard example mining)")
    ap.add_argument("--lovasz", type=float, default=1.0)
    ap.add_argument("--aux", type=float, default=0.4)
    ap.add_argument("--haze-p", type=float, default=0.3)
    ap.add_argument("--scale", type=float, nargs=2, default=None, help="random zoom range, e.g. 0.75 1.33")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--warmup", type=float, default=1.0, help="warm-up epochs")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refine", type=int, default=0, help="number of residual blocks of the full-resolution refinement head (0 = none)")
    ap.add_argument("--refine-width", type=int, default=64)
    ap.add_argument("--freeze-base", action="store_true", help="train only the refinement head (use with --init)")
    ap.add_argument("--pseudo-test", default="", help="directory of pseudo-labels for the 1000 test images (infer.py --save-pseudo): they join the training set")
    ap.add_argument("--pseudo-val", default="", help="same for the images of the validation fold (transductive experiment; their true labels are not used)")
    ap.add_argument("--subset", type=int, default=0, help="diagnostic: train on only N evenly spaced training images")
    ap.add_argument("--no-aug", action="store_true", help="diagnostic: no augmentation (memorisation test)")
    ap.add_argument("--init", default="", help="checkpoint to initialise from")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model for the training forward / backward "
                                                           "(about 1.2x faster on an RTX 5090; same computation)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing in the ViT (less memory, slower)")
    ap.add_argument("--max-iters", type=int, default=0, help="debug: stop every epoch after this many iterations")
    return ap.parse_args()


def param_groups(model, lr, enc_lr, layer_decay, wd):
    """AdamW groups: decoder at `lr`; ViT block i at enc_lr * layer_decay^(n - 1 - i) (layer-wise lr decay, BEiT)."""
    n = len(model.vit.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or (model.freeze_base and not name.startswith("refine.")):
            continue
        if name.startswith("vit."):
            if name.startswith("vit.blocks."):
                layer = int(name.split(".")[2])
            elif name.startswith("vit.norm"):
                layer = n - 1
            else:
                layer = -1                                   # patch embedding, tokens
            g_lr = enc_lr * layer_decay ** (n - 1 - layer)
        elif name.startswith("cnn."):
            g_lr = enc_lr
        else:
            g_lr = lr
        decay = 0.0 if (p.ndim <= 1 or name.endswith(".bias")) else wd
        groups.setdefault((g_lr, decay), []).append(p)
    return [{"params": ps, "lr": g_lr, "weight_decay": d} for (g_lr, d), ps in groups.items()]


@torch.no_grad()
def speckle_mask(y):
    """Float mask [B, H, W] of the speckle regions of a label map: more than 40% of the pixels of the 7x7 neighbourhood
    have a 4-neighbour of another class (same definition as analysis/detail_regions.py)."""
    b = torch.zeros_like(y, dtype=torch.bool)
    dx, dy = y[:, :, 1:] != y[:, :, :-1], y[:, 1:] != y[:, :-1]
    b[:, :, 1:] |= dx
    b[:, :, :-1] |= dx
    b[:, 1:] |= dy
    b[:, :-1] |= dy
    dens = F.avg_pool2d(b[:, None].float(), 7, stride=1, padding=3, count_include_pad=True)[:, 0]
    return (dens > 0.4).float()


def ema_update(ema, model, decay):
    for (k, e), m in zip(ema.state_dict().items(), model.state_dict().values()):
        if e.dtype.is_floating_point:
            e.mul_(decay).add_(m.detach(), alpha=1 - decay)
        else:
            e.copy_(m)


def plot_curves(log, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ev = [r for r in log if "val" in r]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot([r["epoch"] for r in log], [r["train_loss"] for r in log], label="train loss (CE + Lovasz + aux)")
    ax[0].plot([r["epoch"] for r in log], [r["train_ce"] for r in log], label="train CE")
    ax[0].set_yscale("log"), ax[0].set_xlabel("epoch"), ax[0].legend(), ax[0].set_title("loss")
    for key, lab in (("comp", "val mIoU (competition metric)"), ("X", "val IoU when class present"), ("cell_miou", "val 8x8-cell mIoU")):
        ax[1].plot([r["epoch"] for r in ev], [r["val"][key] for r in ev], marker="o", label=lab)
    tv = [r for r in log if "trainview" in r]
    ax[1].plot([r["epoch"] for r in tv], [r["trainview"]["comp"] for r in tv], "--", label="train-view mIoU")
    ax[1].set_xlabel("epoch"), ax[1].legend(), ax[1].grid(alpha=0.3), ax[1].set_title("mIoU")
    ax[2].plot([r["epoch"] for r in ev], [r["val"]["FA"] for r in ev], marker="o", label="false-alarm rate")
    ax[2].plot([r["epoch"] for r in ev], [r["val"]["miss"] for r in ev], marker="o", label="miss rate")
    ax[2].plot([r["epoch"] for r in ev], [1 - r["val"]["pix_acc"] for r in ev], marker="o", label="pixel error")
    ax[2].set_xlabel("epoch"), ax[2].legend(), ax[2].grid(alpha=0.3), ax[2].set_title("errors")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    out = f"runs/{args.name}"
    os.makedirs(out, exist_ok=True)
    os.makedirs("fig", exist_ok=True)
    json.dump(vars(args), open(f"{out}/config.json", "w"), indent=1)
    print("config", json.dumps(vars(args)), flush=True)

    tr_ids, va_ids = fold_ids(args.fold, chunk=args.val_chunk)
    if args.subset:
        tr_ids = tr_ids[:: max(1, len(tr_ids) // args.subset)][:args.subset]
    train_ds = UAVDataset(tr_ids, train=not args.no_aug, haze_p=args.haze_p, scale=args.scale)
    if args.pseudo_val:                                            # self-training (Lee, 2013): unlabeled images with the model's own confident predictions
        train_ds = torch.utils.data.ConcatDataset([train_ds, UAVDataset(va_ids, train=not args.no_aug, haze_p=args.haze_p, scale=args.scale, mask_dir=args.pseudo_val)])
    if args.pseudo_test:
        train_ds = torch.utils.data.ConcatDataset([train_ds, UAVDataset(np.arange(4000, 5000), split="test", train=not args.no_aug, haze_p=args.haze_p,
                                                                        scale=args.scale, mask_dir=args.pseudo_test)])
    print("training images:", len(train_ds), flush=True)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                        pin_memory=True, persistent_workers=True, prefetch_factor=4)
    trainview_ids = tr_ids[:: max(1, len(tr_ids) // 160)][:160]

    model = build_model(vars(args)).to(dev).to(memory_format=torch.channels_last)
    model.vit.set_grad_checkpointing(args.grad_ckpt)
    if model.cnn is not None and args.grad_ckpt and hasattr(model.cnn, "set_grad_checkpointing"):
        model.cnn.set_grad_checkpointing(True)
    if args.init:
        print("init", model.load_state_dict(torch.load(args.init, map_location="cpu")["ema"], strict=False), flush=True)
    ema = build_model(vars(args), pretrained=False, train=False).to(dev).to(memory_format=torch.channels_last)
    ema.load_state_dict(model.state_dict())
    ema.eval()
    print("params %.1fM (ViT %.1fM)" % (sum(p.numel() for p in model.parameters()) / 1e6,
                                        sum(p.numel() for p in model.vit.parameters()) / 1e6), flush=True)

    net = torch.compile(model) if args.compile else model         # only the training step; EMA / evaluation use the plain modules
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.enc_lr, args.layer_decay, args.wd), betas=(0.9, 0.999))
    steps_per_epoch = len(loader) if not args.max_iters else min(len(loader), args.max_iters)
    total, warm = args.epochs * steps_per_epoch, max(1, int(args.warmup * steps_per_epoch))
    lr_at = lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    log, step, t0 = [], 0, time.time()
    jit_rng = np.random.RandomState(args.seed + 1)
    for epoch in range(1, args.epochs + 1):
        model.train()
        acc = np.zeros(4)
        for it, (x, y, _) in enumerate(loader):
            if args.max_iters and it >= args.max_iters:
                break
            x = normalize(x.to(dev, non_blocking=True)).contiguous(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            if args.vflip:                                          # per-image vertical flip; exact, no interpolation
                fl = torch.rand(len(x), device=dev) < 0.5
                x, y = torch.where(fl[:, None, None, None], x.flip(2), x), torch.where(fl[:, None, None], y.flip(1), y)
            if args.rot90 and torch.rand(()) < 0.5:
                x, y = torch.rot90(x, 1, (2, 3)).contiguous(memory_format=torch.channels_last), torch.rot90(y, 1, (1, 2))
            xp, (h, w) = pad_to_multiple(x)
            if args.vit_jitter:
                model.vit_scale = args.vit_scale * jit_rng.uniform(*args.vit_jitter)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = net(xp)
            logits = logits[..., :h, :w].float()
            if args.ohem > 0:                                   # OHEM (Shrivastava et al., CVPR 2016): keep the hardest pixels
                ce_pix = F.cross_entropy(logits, y, reduction="none", ignore_index=255).flatten()
                ce = torch.topk(ce_pix, int(args.ohem * ce_pix.numel()), sorted=False)[0].mean()
            elif args.speckle_weight != 1.0:                      # more weight where the label changes at almost every pixel
                wt = 1.0 + (args.speckle_weight - 1.0) * speckle_mask(y)
                ce = (F.cross_entropy(logits, y, reduction="none", ignore_index=255) * wt).sum() / (wt * (y != 255)).sum().clamp(min=1.0)
            else:
                ce = F.cross_entropy(logits, y, ignore_index=255)
            lov = lovasz_softmax_batched(logits, y) if args.lovasz > 0 else logits.new_zeros(())
            # auxiliary target: class fractions inside every 8x8 cell (soft cross-entropy)
            valid = (y != 255)[:, None].float()                    # unlabelled pixels (pseudo-labelled images) do not count
            frac = F.avg_pool2d(F.one_hot(y.clamp(max=NUM_CLASSES - 1), NUM_CLASSES).permute(0, 3, 1, 2).float() * valid, 8)
            aux = aux[..., :frac.shape[-2], :frac.shape[-1]].float()
            aux_loss = -(frac * F.log_softmax(aux, 1)).sum() / F.avg_pool2d(valid, 8).sum().clamp(min=1.0)
            loss = ce + args.lovasz * lov + args.aux * aux_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
            acc += [loss.item(), ce.item(), lov.item(), aux_loss.item()]
            if (it + 1) % 100 == 0:
                print("ep %d it %d/%d loss %.4f ce %.4f lov %.4f aux %.4f | %.1f min" % (
                    epoch, it + 1, steps_per_epoch, *(acc / (it + 1)), (time.time() - t0) / 60), flush=True)
        n_it = it + 1 if not args.max_iters else min(it + 1, args.max_iters)
        rec = {"epoch": epoch, "minutes": round((time.time() - t0) / 60, 2), "train_loss": acc[0] / n_it, "train_ce": acc[1] / n_it,
               "train_lovasz": acc[2] / n_it, "train_aux": acc[3] / n_it, "lr": sched.get_last_lr()[-1]}
        last = epoch == args.epochs
        if (epoch % args.eval_every == 0 or last) and len(va_ids):
            cms, cell_cm = evaluate(ema, va_ids, dev, flip=last, save_dir=f"{out}/val_pred" if last else None)
            rec["val"] = summarize(cms, cell_cm, va_ids)
            tcms, tcell = evaluate(ema, trainview_ids, dev)
            rec["trainview"] = summarize(tcms, tcell)
            np.save(f"{out}/val_cms.npy", cms)
            v = rec["val"]
            print("EVAL ep %d | val comp %.4f (old-400 split %.4f) X %.4f FA %.4f miss %.4f | cell mIoU %.4f acc %.4f | train-view comp %.4f cell %.4f" % (
                epoch, v["comp"], v.get("comp_old400", float("nan")), v["X"], v["FA"], v["miss"], v["cell_miou"], v["cell_acc"],
                rec["trainview"]["comp"], rec["trainview"]["cell_miou"]), flush=True)
            print("     IoU when present per class:", v["iou_present"], flush=True)
        elif epoch % args.eval_every == 0 or last:                     # training on all images: no validation, monitor seen images only
            tcms, tcell = evaluate(ema, trainview_ids, dev)
            rec["trainview"] = summarize(tcms, tcell)
            print("EVAL ep %d | no validation fold | train-view comp %.4f cell %.4f" % (
                epoch, rec["trainview"]["comp"], rec["trainview"]["cell_miou"]), flush=True)
        log.append(rec)
        with open(f"{out}/log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.save({"ema": ema.state_dict(), "epoch": epoch, "args": vars(args)}, f"{out}/ckpt.pt")
        if any("trainview" in r for r in log):
            plot_curves(log, f"fig/{args.name}_curves.png", args.name)

    if len(va_ids):                                                # synthetic dust / fog on a validation subset
        sub = np.sort(np.concatenate([va_ids[0::8], va_ids[1::8]]))     # even ids -> dust, odd ids -> fog
        clean, _ = evaluate(ema, sub, dev, flip=True)
        hazy, _ = evaluate(ema, sub, dev, flip=True, haze=True)
        res = {}
        for kind, par in (("dust", 0), ("fog", 1)):
            m = sub % 2 == par
            res[kind] = {"clean": summarize(clean[m])["comp"], "hazy": summarize(hazy[m])["comp"]}
            print("HAZE %s: clean %.4f -> synthetic %.4f (n=%d)" % (kind, res[kind]["clean"], res[kind]["hazy"], m.sum()), flush=True)
        json.dump(res, open(f"{out}/haze_eval.json", "w"), indent=1)
    print("done in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
