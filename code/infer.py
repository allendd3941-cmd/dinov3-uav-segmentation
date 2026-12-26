"""Inference: ensemble of checkpoints + flip TTA + min-area decoding -> masks (+ Kaggle CSV).

    # test set -> masks and submission CSV (verified against sample_submission.csv)
    python code/infer.py --ckpts runs/a/ckpt.pt runs/b/ckpt.pt --min-area runs/a/min_area.json \
        --out runs/sub1/masks --csv submissions/sub1.csv
    # out-of-fold ensemble on a validation fold (prints the metric, writes predictions)
    python code/infer.py --ckpts runs/a/ckpt.pt runs/b/ckpt.pt --fold 4 --out runs/ens_f4/val_pred
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import submission  # noqa: E402
from data import UAVDataset, fold_ids, normalize  # noqa: E402
from evaluate import batch_confusion, load_model, summarize  # noqa: E402
from model import predict_logits  # noqa: E402
from postprocess import decode_expected_iou, remove_small  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", type=float, nargs="*", default=None)
    ap.add_argument("--fold", type=int, default=None, help="predict this validation fold instead of the test set")
    ap.add_argument("--train-view", action="store_true", help="with --fold: predict 160 training images of that split (seen during training) instead of the validation images")
    ap.add_argument("--save-prob", default="", help="also save the averaged class probabilities here (uint8 [16, H, W] per image; for decoding studies)")
    ap.add_argument("--save-pseudo", default="", help="write pseudo-labels here: the predicted class where the averaged probability is at least --pseudo-thr, 255 elsewhere")
    ap.add_argument("--pseudo-thr", type=float, default=0.9)
    ap.add_argument("--out", required=True, help="directory for the predicted masks")
    ap.add_argument("--min-area", default="", help="json written by postprocess.py")
    ap.add_argument("--eiou-gate", default="", help="json written by postprocess.py --prob: decode with the expected-IoU rule "
                                                    "and its class gate instead of argmax (+ min-area)")
    ap.add_argument("--csv", default="", help="write and verify the submission CSV (test set only)")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--vit-scales", nargs="*", default=None,
                    help="multi-scale TTA: factors applied to each model's own ViT input scale (the output stays at stride 1). "
                         "Either one list for all models (1.0 1.25 1.5) or one comma-separated list per checkpoint (1,1.25,1.5 1,1.15,1.3)")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    dev = torch.device("cuda")
    models = [load_model(c, dev)[0] for c in args.ckpts]
    wts = args.weights or [1.0] * len(models)
    assert len(wts) == len(models)
    vs = args.vit_scales or ["1.0"]
    if any("," in v for v in vs):                                  # one list per checkpoint
        assert len(vs) == len(models)
        factors = [[float(f) for f in v.split(",")] for v in vs]
    else:
        factors = [[float(f) for f in vs]] * len(models)
    base_scale = [m.vit_scale for m in models]
    min_area = json.load(open(args.min_area))["min_area"] if args.min_area else None
    eiou_gate = json.load(open(args.eiou_gate))["eiou_gate"] if args.eiou_gate else None
    assert min_area is None or eiou_gate is None, "--min-area and --eiou-gate are alternatives"
    if args.fold is None:
        ids, split = np.arange(4000, 5000), "test"
    else:
        tr_ids, va_ids = fold_ids(args.fold)
        ids, split = (tr_ids[:: max(1, len(tr_ids) // 160)][:160] if args.train_view else va_ids), "train"
    os.makedirs(args.out, exist_ok=True)
    loader = DataLoader(UAVDataset(ids, split=split), batch_size=args.batch, num_workers=8)
    cms = []
    with torch.no_grad():
        for x, y, i in loader:
            x = normalize(x.to(dev)).contiguous(memory_format=torch.channels_last)
            prob = 0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for m, w, s0, fs in zip(models, wts, base_scale, factors):
                    for f in fs:                                    # only the ViT branch changes scale
                        m.vit_scale = s0 * f
                        prob = prob + w / len(fs) * predict_logits(m, x, flip=not args.no_flip).softmax(1)
                    m.vit_scale = s0
            pred = prob.argmax(1).cpu().numpy().astype(np.uint8)
            if args.save_pseudo:
                os.makedirs(args.save_pseudo, exist_ok=True)
                conf = (prob.max(1)[0] / prob.sum(1)).cpu().numpy()
                for p, cf, k in zip(pred, conf, i.tolist()):
                    cv2.imwrite(f"{args.save_pseudo}/{k}.png", np.where(cf >= args.pseudo_thr, p, 255).astype(np.uint8))
            if args.save_prob:
                os.makedirs(args.save_prob, exist_ok=True)
                q = (prob / prob.sum(1, keepdim=True) * 255).round().to(torch.uint8).cpu().numpy()
                for qq, k in zip(q, i.tolist()):
                    np.save(f"{args.save_prob}/{k}.npy", qq)
            if eiou_gate is not None:                               # same uint8 quantisation as the tuned probabilities
                q = (prob / prob.sum(1, keepdim=True) * 255).round().float().div(255).cpu().numpy()
                pred = np.stack([decode_expected_iou(qq.reshape(qq.shape[0], -1), eiou_gate).reshape(qq.shape[1:]) for qq in q])
            for p, k, g in zip(pred, i.tolist(), y):
                if min_area is not None:
                    p = remove_small(p, min_area)
                cv2.imwrite(f"{args.out}/{k}.png", p)
                if split == "train":
                    cms.append(batch_confusion(torch.from_numpy(p.astype(np.int64))[None], g[None]).numpy()[0])
    if cms:
        s = summarize(np.stack(cms), None, ids)
        np.save(os.path.join(os.path.dirname(args.out.rstrip("/")), "ens_cms.npy"), np.stack(cms))
        print("fold %d ensemble of %d: comp %.4f X %.4f FA %.4f miss %.4f" % (args.fold, len(models), s["comp"], s["X"], s["FA"], s["miss"]))
        print("IoU when present:", s["iou_present"])
    if args.csv:
        assert split == "test"
        submission.build(args.out, args.csv)
        submission.check(args.csv, args.out, "UAV_dataset/test/imgs")
        print("submission written and verified:", args.csv)
        # provenance record: everything needed to regenerate this file (kept in git under docs/submissions/)
        import hashlib
        import subprocess
        import time
        name = os.path.splitext(os.path.basename(args.csv))[0]
        os.makedirs("docs/submissions", exist_ok=True)
        manifest = {
            "csv": args.csv, "sha256": hashlib.sha256(open(args.csv, "rb").read()).hexdigest(),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "command": "python " + " ".join(sys.argv),
            "flip_tta": not args.no_flip, "vit_scale_factors": factors, "weights": wts, "min_area": min_area, "eiou_gate": eiou_gate,
            "models": [{"ckpt": c, "train_args": torch.load(c, map_location="cpu")["args"]} for c in args.ckpts],
        }
        json.dump(manifest, open(f"docs/submissions/{name}.json", "w"), indent=1)
        print("provenance written:", f"docs/submissions/{name}.json")


if __name__ == "__main__":
    main()
