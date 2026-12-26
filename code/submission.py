"""Build and verify the Kaggle submission CSV.

`rle_encode` is the run-length encoding of the competition's reference script, reproduced
unchanged: column-major order, 1-indexed, "start length" pairs, "none" when a class is absent.
The image order is read from the competition's `sample_submission.csv` (not redistributed here;
place it in the repository root or pass its path).

    python code/submission.py --masks runs/final/test_pred --out submissions/submission_xxx.csv
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM_CLASSES = 16


def rle_encode(mask):
    """Run-length encoding of a binary mask, as defined by the competition's reference script."""
    pixels = mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])  # padding
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[:-1:2]
    return ' '.join(str(x) for x in runs)


def rle_decode(rle, shape):
    """Inverse of rle_encode for one class: binary mask of `shape` (H, W)."""
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if isinstance(rle, str) and rle != "none":
        nums = np.array(rle.split(), dtype=np.int64)
        for start, length in zip(nums[0::2], nums[1::2]):
            flat[start - 1:start - 1 + length] = 1
    return flat.reshape(shape, order="F")


def build(mask_dir, out_csv, sample_csv=None):
    sample_csv = sample_csv or os.path.join(REPO, "sample_submission.csv")
    names = pd.read_csv(sample_csv)["img"].tolist()
    records = []
    for name in names:
        mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"missing prediction for {name}"
        row = {"img": name}
        for c in range(NUM_CLASSES):
            cm = (mask == c).astype(np.uint8)
            row[f"class_{c}"] = "none" if cm.sum() == 0 else rle_encode(cm)
        records.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    pd.DataFrame(records).to_csv(out_csv, index=False)
    return out_csv


def check(out_csv, mask_dir, image_dir=None, sample_csv=None):
    """Pre-submission self-check against the competition format. Raises AssertionError on any problem."""
    sample_csv = sample_csv or os.path.join(REPO, "sample_submission.csv")
    sample = pd.read_csv(sample_csv)
    df = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["img"] + [f"class_{c}" for c in range(NUM_CLASSES)], "wrong columns"
    assert len(df) == len(sample), f"{len(df)} rows, expected {len(sample)}"
    assert df["img"].tolist() == sample["img"].tolist(), "img column differs from sample_submission.csv"
    assert not (df.iloc[:, 1:] == "").any().any(), "empty cell (must be an RLE string or 'none')"
    for _, row in df.iterrows():
        mask = cv2.imread(os.path.join(mask_dir, row["img"]), cv2.IMREAD_GRAYSCALE)
        if image_dir is not None:
            img = cv2.imread(os.path.join(image_dir, row["img"]))
            assert mask.shape == img.shape[:2], f"{row['img']}: mask {mask.shape} != image {img.shape[:2]}"
        assert mask.max() < NUM_CLASSES, f"{row['img']}: label out of range"
        rebuilt = np.full(mask.shape, 255, dtype=np.uint8)
        covered = np.zeros(mask.shape, dtype=np.uint8)
        for c in range(NUM_CLASSES):
            m = rle_decode(row[f"class_{c}"], mask.shape)
            rebuilt[m == 1] = c
            covered += m
        assert (covered == 1).all(), f"{row['img']}: classes overlap or leave holes"
        assert (rebuilt == mask).all(), f"{row['img']}: RLE does not decode back to the mask"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", default=os.path.join(REPO, "UAV_dataset", "test", "imgs"))
    args = ap.parse_args()
    build(args.masks, args.out)
    check(args.out, args.masks, args.images)
    print("submission written and verified:", args.out)


if __name__ == "__main__":
    main()
