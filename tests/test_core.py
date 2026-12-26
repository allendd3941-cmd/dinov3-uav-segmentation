"""Unit tests for the two things that must never be wrong: the metric and the submission encoding."""
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import metric  # noqa: E402
import submission  # noqa: E402


def test_metric_definition():
    gt = np.zeros((4, 4), np.uint8); gt[:2] = 1                 # classes 0 and 1 present, others absent
    assert metric.per_image_iou(gt, gt).mean() == 1.0            # perfect prediction: every cell is 1
    pred = gt.copy(); pred[3, 3] = 5                             # one stray pixel of an absent class
    cells = metric.per_image_iou(pred, gt)
    assert cells[5] == 0.0 and cells[1] == 1.0 and abs(cells[0] - 7 / 8) < 1e-9
    assert abs(cells.mean() - (13 + 1 + 7 / 8) / 16) < 1e-9


def test_rle_roundtrip_and_csv(tmp_path):
    rng = np.random.RandomState(0)
    sample = pd.DataFrame({"img": [f"{i}.png" for i in range(4000, 4004)]})
    for c in range(16):
        sample[f"class_{c}"] = ""
    sample_csv = tmp_path / "sample.csv"; sample.to_csv(sample_csv, index=False)
    mask_dir = tmp_path / "pred"; mask_dir.mkdir()
    for k, name in enumerate(sample["img"]):
        m = rng.randint(0, 16 if k else 3, (60, 80)).astype(np.uint8)   # first image: only 3 classes -> 'none' cells
        cv2.imwrite(str(mask_dir / name), m)
    out = submission.build(str(mask_dir), str(tmp_path / "sub.csv"), str(sample_csv))
    assert submission.check(out, str(mask_dir), sample_csv=str(sample_csv))
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert (df.iloc[0, 4:] == "none").all()
    # column-major, 1-indexed: a mask whose first column is set starts at pixel 1 with run = height
    m = np.zeros((60, 80), np.uint8); m[:, 0] = 1
    assert submission.rle_encode(m) == "1 60"
