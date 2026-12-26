"""Detail-level sensitivity to dust / fog: evaluate a refinement probe on hazed validation images.

The coarse input stays the ground-truth-derived region labels, so the number isolates how much
the *pixel-detail* step loses when the image is hazy (the probe was not trained with haze).

    python code/analysis/refine_haze_eval.py --run runs/refine_hard8 --width 32
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fog_aug  # noqa: E402
from cascade_probe import C, CACHE, Refiner, norm_t, read_img, read_mask, split_ids  # noqa: E402
from ensemble_decode_study import hard8_coarse  # noqa: E402
from metric import competition_miou, confusion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/refine_hard8")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = Refiner((args.width, args.width * 2, args.width * 4))
    model.load_state_dict(torch.load(f"{args.run}/model.pt"))
    model.eval()
    hard = hard8_coarse()
    disp = np.load(f"{CACHE}/disp_train.npy", mmap_mode="r")
    _, va = split_ids()
    ids = va[:: max(1, len(va) // args.n)][: args.n]
    res = {"dust": ([], []), "fog": ([], [])}
    with torch.no_grad():
        for i in ids:
            i = int(i)
            co = torch.zeros(1, C, 150, 200)
            co.scatter_(1, torch.from_numpy(hard[i].astype(np.int64))[None, None], 1.0)
            img, gt = read_img(i), read_mask(i)
            hz = fog_aug.deterministic_haze(img, np.asarray(disp[i], dtype=np.float32), i)
            kind = "dust" if i % 2 == 0 else "fog"
            for im, store in ((img, res[kind][0]), (hz, res[kind][1])):
                pred = model(norm_t(im)[None], co)[0].argmax(0).numpy().astype(np.uint8)
                store.append(confusion(pred, gt))
    for kind, (c, h) in res.items():
        a, b = competition_miou(np.stack(c)), competition_miou(np.stack(h))
        print(f"{kind}: clean {a:.4f} -> hazed {b:.4f}  ({(b - a) / a * 100:+.1f}% relative, n={len(c)})")


if __name__ == "__main__":
    main()
