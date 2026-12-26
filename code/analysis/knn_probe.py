"""CPU planning probe: retrieval + nearest-neighbour label transfer.

The scene is static, so every object of the validation views has been seen in many training
views.  For a query image: (1) retrieve the K most similar training images by a global
descriptor (mean DINOv2 patch feature); (2) give every query patch the label of its nearest
patches among those K images.  Uses training labels only.  Reports patch-level IoU per
class on the validation split, to compare with the parametric probes on the classes that
are specific object instances (14, 15).

    python code/analysis/knn_probe.py --K 20 --k 5
"""
import argparse
import os
import sys
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cascade_probe import C, CACHE, split_ids  # noqa: E402

cv2.setNumThreads(1)


def patch_fracs(frac, gh, gw):
    return np.stack([cv2.resize(frac[..., c].astype(np.float32) / 16.0, (gw, gh), interpolation=cv2.INTER_AREA) for c in range(C)], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=20, help="retrieved training images")
    ap.add_argument("--k", type=int, default=5, help="nearest patches that vote")
    ap.add_argument("--n", type=int, default=200, help="validation images used")
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    torch.set_num_threads(16)
    feats = np.load(f"{CACHE}/dino_vits_train.npy", mmap_mode="r")      # [4000, gh, gw, D]
    frac = np.load(f"{CACHE}/frac4.npy", mmap_mode="r")
    gh, gw, D = feats.shape[1:]
    cache = "runs/cache/patch_frac.npy"
    if os.path.exists(cache):
        pf = np.load(cache)
    else:
        with ThreadPool(16) as pool:
            pf = np.stack(pool.map(lambda i: patch_fracs(np.asarray(frac[i]), gh, gw), range(4000))).astype(np.float16)
        np.save(cache, pf)
    lab = pf.argmax(-1).astype(np.int64)                                  # [4000, gh, gw] majority label per patch
    gcache = "runs/cache/dino_global.npy"
    if os.path.exists(gcache):
        g = np.load(gcache)
    else:
        g = np.stack([np.asarray(feats[i], dtype=np.float32).reshape(-1, D).mean(0) for i in range(4000)])
        np.save(gcache, g)
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    tr, va = split_ids()
    va = va[:: max(1, len(va) // args.n)][: args.n]
    gt_tr = torch.from_numpy(g[tr])
    cm = np.zeros((C, C), dtype=np.int64)
    cm_soft = np.zeros((C, C), dtype=np.int64)
    out = {}
    for i in va:
        i = int(i)
        sim = gt_tr @ torch.from_numpy(g[i])
        top = tr[torch.topk(sim, args.K).indices.numpy()]
        q = torch.from_numpy(np.asarray(feats[i], dtype=np.float32).reshape(-1, D))
        q = q / q.norm(dim=1, keepdim=True)
        ref = torch.from_numpy(np.concatenate([np.asarray(feats[j], dtype=np.float32).reshape(-1, D) for j in np.sort(top)]))
        ref = ref / ref.norm(dim=1, keepdim=True)
        ref_frac = torch.from_numpy(np.concatenate([pf[j].reshape(-1, C) for j in np.sort(top)]).astype(np.float32))
        s, idx = torch.topk(q @ ref.T, args.k, dim=1)                     # [P, k]
        w = torch.softmax(s / 0.05, dim=1)
        vote = (w[..., None] * ref_frac[idx]).sum(1)                      # [P, C] soft label votes
        pred = vote.argmax(1).numpy()
        cm += np.bincount(lab[i].ravel() * C + pred, minlength=C * C).reshape(C, C)
        out[i] = vote.numpy().reshape(gh, gw, C).astype(np.float16)
    iou = np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    print(f"K={args.K} k={args.k} n={len(va)} | patch accuracy %.3f | patch mIoU %.3f" % (np.diag(cm).sum() / cm.sum(), iou.mean()))
    print("   IoU   ", np.round(iou, 2).tolist())
    print("   recall", np.round(rec, 2).tolist())
    if args.save:
        np.savez(args.save, ids=np.array(sorted(out)), vote=np.stack([out[i] for i in sorted(out)]))


if __name__ == "__main__":
    main()
