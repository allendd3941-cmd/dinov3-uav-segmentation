"""End-to-end score of the two-stage CPU pipeline, with no oracle input.

Stage 1: cell labels predicted by the fine-tuned semantic probe (semantic_probe.py).
Stage 2: the detail network that was trained on ground-truth cell labels turns them, together
with the full-resolution image, into the final prediction.

    python code/analysis/e2e_eval.py --cells runs/sem_r34/val_cells.npz --refiner runs/refine_hard8_cont_lov/model.pt --out runs/e2e_sem_r34
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cascade_probe import C, Refiner, norm_t, read_img, read_mask  # noqa: E402
from metric import cell_breakdown, competition_miou, confusion, dataset_miou  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--refiner", default="runs/refine_hard8_cont_lov/model.pt")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    z = np.load(args.cells)
    model = Refiner((args.width, args.width * 2, args.width * 4))
    model.load_state_dict(torch.load(args.refiner))
    model.eval()
    os.makedirs(f"{args.out}/val_pred", exist_ok=True)
    cms = []
    with torch.no_grad():
        for i, cells in zip(z["ids"], z["pred"]):
            i = int(i)
            lab = np.repeat(np.repeat(cells, 2, axis=0), 2, axis=1)                       # 75x100 -> 150x200
            co = torch.zeros(1, C, 150, 200)
            co.scatter_(1, torch.from_numpy(lab.astype(np.int64))[None, None], 1.0)
            pred = model(norm_t(read_img(i))[None], co)[0].argmax(0).numpy().astype(np.uint8)
            cv2.imwrite(f"{args.out}/val_pred/{i}.png", pred)
            cms.append(confusion(pred, read_mask(i)))
    cms = np.stack(cms)
    np.save(f"{args.out}/val_cms.npy", cms)
    b = cell_breakdown(cms)
    print("end-to-end (argmax): comp %.4f dataset %.4f | X %.4f FA %.4f miss %.4f" % (
        competition_miou(cms), dataset_miou(cms), b["iou_when_present"], b["false_alarm_rate"], b["miss_rate"]))


if __name__ == "__main__":
    main()
