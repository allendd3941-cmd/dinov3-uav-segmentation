"""Training-speed benchmark for the settings used by code/train.py (it does not change train.py).

One training step is rebuilt exactly as in train.py (same model, losses, optimizer groups, EMA, bf16 autocast)
and timed on one fixed batch that is already on the GPU, so the numbers are GPU compute only.  Every variant
changes one thing with respect to the baseline:

    baseline            what train.py does today (channels_last, TF32, cuDNN benchmark, bf16, gradient checkpointing,
                        AdamW with the default "foreach" implementation, SDPA attention inside timm)
    fused_adamw         AdamW(fused=True)
    no_grad_ckpt        gradient checkpointing off (faster, more memory)
    no_channels_last    model and input in the default NCHW memory format
    no_tf32             TF32 off for matmul and cuDNN
    no_cudnn_benchmark  cudnn.benchmark off
    no_sdpa             timm attention without F.scaled_dot_product_attention
    compile             torch.compile(model)

The data loader is timed separately (images per second with the training augmentation).  Run it on an idle GPU:

    python scripts/bench_train_speed.py --vit-scale 1.0 --batch 8
    python scripts/bench_train_speed.py --vit-scale 1.5 --batch 8 --variants baseline fused_adamw no_grad_ckpt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "code"))
from data import NUM_CLASSES, UAVDataset, fold_ids, normalize  # noqa: E402
from losses import lovasz_softmax_batched  # noqa: E402
from model import build_model, pad_to_multiple  # noqa: E402
from train import ema_update, param_groups  # noqa: E402

VARIANTS = ["baseline", "fused_adamw", "no_grad_ckpt", "no_channels_last", "no_tf32", "no_cudnn_benchmark", "no_sdpa", "compile"]
PARTS = ["forward", "loss", "backward", "clip+step", "ema"]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def run_variant(name, args, x_u8, y):
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = name != "no_cudnn_benchmark"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = name != "no_tf32"
    fmt = torch.contiguous_format if name == "no_channels_last" else torch.channels_last
    cfg = {"backbone": args.backbone, "drop_path": 0.2, "vit_scale": args.vit_scale}
    model = build_model(cfg, pretrained=False).to(dev).to(memory_format=fmt)
    model.vit.set_grad_checkpointing(name != "no_grad_ckpt")
    if name == "no_sdpa":
        for m in model.vit.modules():
            if hasattr(m, "fused_attn"):
                m.fused_attn = False
    ema = build_model(cfg, pretrained=False, train=False).to(dev).to(memory_format=fmt)
    ema.load_state_dict(model.state_dict())
    ema.eval()
    opt = torch.optim.AdamW(param_groups(model, 1e-3, 6e-5, 0.9, 0.05), betas=(0.9, 0.999), fused=(name == "fused_adamw") or None)
    net = model
    t_compile = 0.0
    if name == "compile":
        net = torch.compile(model)
    model.train()
    x = normalize(x_u8.to(dev)).contiguous(memory_format=fmt)
    y = y.to(dev)
    xp, (h, w) = pad_to_multiple(x)
    torch.cuda.reset_peak_memory_stats()

    def step(timed):
        t = [sync()] if timed else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, aux = net(xp)
        logits = logits[..., :h, :w].float()
        if timed:
            t.append(sync())
        ce = F.cross_entropy(logits, y, ignore_index=255)
        lov = lovasz_softmax_batched(logits, y)
        valid = (y != 255)[:, None].float()
        frac = F.avg_pool2d(F.one_hot(y.clamp(max=NUM_CLASSES - 1), NUM_CLASSES).permute(0, 3, 1, 2).float() * valid, 8)
        a = aux[..., :frac.shape[-2], :frac.shape[-1]].float()
        aux_loss = -(frac * F.log_softmax(a, 1)).sum() / F.avg_pool2d(valid, 8).sum().clamp(min=1.0)
        loss = ce + lov + 0.4 * aux_loss
        if timed:
            t.append(sync())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if timed:
            t.append(sync())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if timed:
            t.append(sync())
        ema_update(ema, model, 0.999)
        loss.item()
        if timed:
            t.append(sync())
            return np.diff(t)

    t0 = sync()
    step(False)                                                   # first step: cuDNN autotuning / compilation
    t_first = sync() - t0
    for _ in range(args.warmup):
        step(False)
    t0 = sync()
    for _ in range(args.iters):
        step(False)
    per_it = (sync() - t0) / args.iters
    parts = np.mean([step(True) for _ in range(max(3, args.iters // 3))], 0)
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    del model, ema, opt, net
    torch.cuda.empty_cache()
    return per_it, mem, parts, t_first


def bench_loader(args):
    tr_ids, _ = fold_ids(4)
    ds = UAVDataset(tr_ids, train=True, haze_p=0.3)
    out = []
    for workers in args.loader_workers:
        loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=workers, drop_last=True,
                            pin_memory=True, persistent_workers=True, prefetch_factor=4)
        it = iter(loader)
        for _ in range(10):
            next(it)
        t0 = time.perf_counter()
        n = 60
        for _ in range(n):
            next(it)
        out.append((workers, n * args.batch / (time.perf_counter() - t0)))
        del it, loader
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vit_large_patch16_dinov3.lvd1689m")
    ap.add_argument("--vit-scale", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--loader-workers", type=int, nargs="*", default=[12], help="time the data loader with these worker counts ([] to skip)")
    args = ap.parse_args()
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | {args.backbone} | batch {args.batch} | ViT scale {args.vit_scale}", flush=True)

    tr_ids, _ = fold_ids(4)
    x_u8, y, _ = next(iter(DataLoader(UAVDataset(tr_ids[:args.batch], train=True, haze_p=0.3), batch_size=args.batch)))
    base = None
    print(f"{'variant':20s} {'s/it':>7s} {'img/s':>7s} {'vs base':>8s} {'peak GB':>8s} {'1st step s':>10s}   " + "  ".join(f"{p:>9s}" for p in PARTS), flush=True)
    for name in args.variants:
        try:
            per_it, mem, parts, t_first = run_variant(name, args, x_u8, y)
        except Exception as e:                                    # out of memory, compile failure, ...
            torch.cuda.empty_cache()
            print(f"{name:20s} failed: {type(e).__name__}: {str(e)[:150]}", flush=True)
            continue
        base = base or per_it
        print(f"{name:20s} {per_it:7.3f} {args.batch / per_it:7.1f} {base / per_it:7.2f}x {mem:8.1f} {t_first:10.1f}   "
              + "  ".join(f"{p / parts.sum():8.0%} " for p in parts), flush=True)
    for workers, ips in bench_loader(args) if args.loader_workers else []:
        print(f"data loader, {workers} workers: {ips:.1f} img/s", flush=True)


if __name__ == "__main__":
    main()
