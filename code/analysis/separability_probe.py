"""Are the rare classes separable at all, or are they arbitrary object-ID splits?

Class-balanced linear / small-MLP probe on frozen DINOv2 patch features: every patch whose
area is >= 60 % one class becomes a sample.  Trained on the training split, evaluated on the
validation split (different flight segments).  A class that a balanced probe cannot separate
from its look-alike would cap the score of any model; a class it separates well only needs
a properly weighted loss and fine-tuning.

    python code/analysis/separability_probe.py
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cascade_probe import C, CACHE, split_ids  # noqa: E402


def patch_labels(frac, gh, gw):
    """Per-patch (label, purity) from 4x4-cell class fractions [150, 200, C]."""
    f = cv2.resize(frac.astype(np.float32) / 16.0, (gw, gh), interpolation=cv2.INTER_AREA) if C <= 4 else \
        np.stack([cv2.resize(frac[..., c].astype(np.float32) / 16.0, (gw, gh), interpolation=cv2.INTER_AREA) for c in range(C)], -1)
    return f.argmax(-1), f.max(-1)


def collect(ids, feats, frac, per_image, rng):
    X, Y = [], []
    gh, gw = feats.shape[1:3]
    for i in ids:
        lab, pur = patch_labels(np.asarray(frac[i]), gh, gw)
        ok = pur >= 0.6
        f = np.asarray(feats[i]).reshape(-1, feats.shape[-1])
        lab, ok = lab.ravel(), ok.ravel()
        # keep every pure patch of the rare classes, subsample the frequent ones
        idx = np.where(ok)[0]
        rare = idx[lab[idx] >= 5]
        freq = idx[lab[idx] < 5]
        if len(freq) > per_image:
            freq = rng.choice(freq, per_image, replace=False)
        sel = np.concatenate([rare, freq])
        X.append(f[sel].astype(np.float32))
        Y.append(lab[sel])
    return np.concatenate(X), np.concatenate(Y)


def fit_eval(Xtr, Ytr, Xva, Yva, hidden, epochs=30):
    torch.manual_seed(0)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xt, yt = torch.from_numpy((Xtr - mu) / sd), torch.from_numpy(Ytr).long()
    xv, yv = torch.from_numpy((Xva - mu) / sd), torch.from_numpy(Yva).long()
    d = xt.shape[1]
    model = nn.Linear(d, C) if hidden == 0 else nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, C))
    w = 1.0 / torch.bincount(yt, minlength=C).float().clamp(min=1)
    w = w / w.sum() * C
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(xt) // 4096 + 1))
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for b in range(0, len(xt), 4096):
            j = perm[b:b + 4096]
            loss = nn.functional.cross_entropy(model(xt[j]), yt[j], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        pv = torch.cat([model(xv[b:b + 65536]).argmax(1) for b in range(0, len(xv), 65536)])
        pt = torch.cat([model(xt[b:b + 65536]).argmax(1) for b in range(0, len(xt), 65536)])
    cm = np.bincount((yv * C + pv).numpy(), minlength=C * C).reshape(C, C).astype(float)
    rec_tr = np.array([(pt[yt == c] == c).float().mean().item() if (yt == c).any() else np.nan for c in range(C)])
    return cm, rec_tr


def main():
    torch.set_num_threads(12)
    rng = np.random.RandomState(0)
    feats = np.load(f"{CACHE}/dino_vits_train.npy", mmap_mode="r")
    frac = np.load(f"{CACHE}/frac4.npy", mmap_mode="r")
    tr, va = split_ids()
    Xtr, Ytr = collect(tr[::2], feats, frac, 60, rng)
    Xva, Yva = collect(va, feats, frac, 60, rng)
    print("train patches", len(Ytr), "val patches", len(Yva), "| val patches per class", np.bincount(Yva, minlength=C).tolist(), flush=True)
    for hidden in (0, 512):
        cm, rec_tr = fit_eval(Xtr, Ytr, Xva, Yva, hidden)
        rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
        print("probe:", "linear" if hidden == 0 else f"MLP {hidden}", "| balanced accuracy (val) %.3f" % np.nanmean(rec))
        print("   recall per class, val  :", np.round(rec, 2).tolist())
        print("   recall per class, train:", np.round(rec_tr, 2).tolist())
        cn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        np.fill_diagonal(cn, 0)
        for g in (5, 7, 9, 10, 14, 15):
            top = np.argsort(cn[g])[::-1][:3]
            print("   class %2d is mistaken for: " % g + ", ".join("%d (%.2f)" % (t, cn[g, t]) for t in top))


if __name__ == "__main__":
    main()
