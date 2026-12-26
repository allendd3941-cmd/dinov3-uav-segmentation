"""Data loading and preprocessing for the UAV segmentation task.

* The PNG files are decoded once into uint8 arrays (runs/cache/*.npy) and memory-mapped.
* Channel order: the dataset stores R and B swapped, so the array returned by
  cv2.imread already has natural RGB colours and is used as-is everywhere.
* Validation: block-wise K-fold.  Every block of 20 consecutive frames belongs to one
  fold, so neighbouring frames of a validation image are mostly not in the training set,
  and every fold contains all four training weather types in equal amounts.
* Augmentation keeps the mask pixel-exact (flip only) unless `scale` is set; photometric
  jitter and depth-aware synthetic dust / fog (fog_aug.py) only change the image.

    python code/data.py            # build the caches
"""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import fog_aug

ROOT = "UAV_dataset"
CACHE = "runs/cache"
NUM_CLASSES = 16
IGNORE = 255                                             # label of pixels without a (pseudo-)label
H, W = 600, 800
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def fold_of(ids, n_folds=5, chunk=20):
    """Fold index of every image id (block-wise)."""
    return (np.asarray(ids) // chunk) % n_folds


def fold_ids(fold, n_folds=5, n=4000, chunk=20):
    """(train ids, validation ids) of one fold; fold < 0 -> train on everything.
    chunk = 20 (default): validation blocks of 20 frames between training blocks.  chunk = 200: every 1000-image
    weather segment gives one contiguous run of 200 frames, far from any training frame (train.py --val-chunk)."""
    ids = np.arange(n)
    if fold < 0:
        return ids, ids[:0]
    is_val = fold_of(ids, n_folds, chunk) == fold
    return ids[~is_val], ids[is_val]


def _read(path, flag):
    a = cv2.imread(path, flag)
    assert a is not None and a.shape[:2] == (H, W), path
    return a


def build_cache():
    """Decode all PNG files once: train_img / train_mask / test_img as uint8 .npy."""
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(CACHE, exist_ok=True)
    jobs = [("train_img", [f"{ROOT}/train/imgs/{i}.png" for i in range(4000)], cv2.IMREAD_COLOR, (H, W, 3)),
            ("train_mask", [f"{ROOT}/train/masks/{i}.png" for i in range(4000)], cv2.IMREAD_GRAYSCALE, (H, W)),
            ("test_img", [f"{ROOT}/test/imgs/{i}.png" for i in range(4000, 5000)], cv2.IMREAD_COLOR, (H, W, 3))]
    for name, paths, flag, shape in jobs:
        out = f"{CACHE}/{name}.npy"
        if os.path.exists(out):
            continue
        arr = np.lib.format.open_memmap(out + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(paths),) + shape)
        with ThreadPoolExecutor(16) as ex:
            for k, a in enumerate(ex.map(lambda p: _read(p, flag), paths)):
                arr[k] = a
        arr.flush()
        os.rename(out + ".tmp.npy", out)
        print("cached", out, arr.shape, flush=True)


def photometric(img, rng):
    """Brightness / gamma / per-channel gain jitter on a uint8 image."""
    f = img.astype(np.float32) / 255.0
    f = np.clip(f ** rng.uniform(0.75, 1.33) * rng.uniform(0.8, 1.2) * rng.uniform(0.92, 1.08, size=3).astype(np.float32), 0, 1)
    return (f * 255).astype(np.uint8)


def scale_crop(img, mask, rng, lo, hi, disp=None):
    """Random zoom about a random centre, output size unchanged (image bilinear, mask nearest).
    The disparity map (used by the synthetic haze) is warped with the image when given."""
    s = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    cx, cy = rng.uniform(0, W), rng.uniform(0, H)
    # keep the source window inside the image when zooming in; reflect when zooming out
    tx = W / 2 - s * cx
    ty = H / 2 - s * cy
    if s >= 1:
        tx, ty = np.clip(tx, W - s * W, 0), np.clip(ty, H - s * H, 0)
    else:
        tx, ty = (W - s * W) / 2, (H - s * H) / 2
    M = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float32)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)   # nearest keeps 255 = ignore
    if disp is not None:
        disp = cv2.warpAffine(np.asarray(disp, dtype=np.float32), M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return img, mask, disp


class UAVDataset(Dataset):
    """Returns (uint8 image CHW, int64 mask HW, id).  Normalisation happens on the GPU."""

    def __init__(self, ids, split="train", train=False, haze_p=0.0, scale=None, haze_eval=False, seed=0, mask_dir=None):
        """mask_dir: read the labels from <mask_dir>/<id>.png instead of the ground truth (pseudo-labels written by
        infer.py --save-pseudo; pixels with value 255 are ignored by the loss).  Works for the test split too."""
        self.ids = np.asarray(ids)
        self.mask_dir = mask_dir
        self.split, self.train, self.haze_p, self.scale, self.haze_eval = split, train, haze_p, scale, haze_eval
        self.seed = seed
        self.img = self.mask = self.disp = None

    def _open(self):
        self.img = np.load(f"{CACHE}/{self.split}_img.npy", mmap_mode="r")
        if self.split == "train":
            self.mask = np.load(f"{CACHE}/train_mask.npy", mmap_mode="r")
        if (self.haze_p > 0 or self.haze_eval) and os.path.exists(f"{CACHE}/disp_{self.split}.npy"):
            self.disp = np.load(f"{CACHE}/disp_{self.split}.npy", mmap_mode="r")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        if self.img is None:
            self._open()
        i = int(self.ids[k])
        row = i - 4000 if self.split == "test" else i
        img = np.array(self.img[row])
        if self.mask_dir is not None:
            mask = _read(f"{self.mask_dir}/{i}.png", cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.array(self.mask[row]) if self.mask is not None else np.zeros((H, W), np.uint8)
        if self.haze_eval:                               # reproducible synthetic dust (even id) / fog (odd id)
            img = fog_aug.deterministic_haze(img, np.asarray(self.disp[row], dtype=np.float32), i)
        if self.train:
            rng = np.random.RandomState((torch.initial_seed() + k * 7919 + int(torch.randint(0, 2 ** 31 - 1, (1,)))) % (2 ** 32))
            disp = self.disp[row] if self.disp is not None else None
            if self.scale is not None and rng.rand() < 0.8:  # random zoom; the depth map follows so that haze stays depth-aware
                img, mask, disp = scale_crop(img, mask, rng, *self.scale, disp=disp)
            if disp is not None and rng.rand() < self.haze_p:
                img = fog_aug.random_haze(img, np.asarray(disp, dtype=np.float32), rng)
            else:
                img = photometric(img, rng)
            if rng.rand() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        y = torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64))
        return x, y, i


def normalize(x_u8):
    """uint8 [B,3,H,W] on any device -> normalised float tensor."""
    mean = torch.tensor(MEAN, device=x_u8.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x_u8.device).view(1, 3, 1, 1)
    return (x_u8.float() / 255.0 - mean) / std


if __name__ == "__main__":
    build_cache()
