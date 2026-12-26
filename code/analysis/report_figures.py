"""Figures for the report (written to fig/).  Everything is computed from the dataset, the caches and the run logs.

    python code/analysis/report_figures.py                     # all figures
    python code/analysis/report_figures.py --only classes examples
    python code/analysis/report_figures.py --pred runs/ens4_f4/val_pred --runs vitb_f4 vitb_s15_f4 vitl_f4

Figures
  eda_class_stats.png   pixel share and image-presence rate of every class (training set)
  eda_examples.png      example frames of every weather block with their masks; test dust / fog frames
  aug_haze.png          depth-aware synthetic dust / fog next to real test dust / fog frames
  results_models.png    validation score of every finished run (read from runs/<name>/log.jsonl)
  error_by_size.png     where the score is lost, by ground-truth area of the (image, class) pair
  error_examples.png    image / ground truth / prediction / wrong pixels for validation frames
"""
import argparse
import glob
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fog_aug  # noqa: E402

C = 16
CACHE = "runs/cache"
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
# 16 label colours for mask rendering only (identity of a class inside an image, not a chart series)
LABEL_RGB = np.array([[110, 110, 110], [34, 139, 34], [205, 170, 125], [124, 252, 0], [255, 215, 0], [220, 20, 60], [70, 130, 180],
                      [255, 140, 0], [148, 0, 211], [0, 206, 209], [255, 105, 180], [139, 69, 19], [0, 0, 205], [240, 230, 140],
                      [0, 100, 0], [178, 34, 34]], dtype=np.uint8)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 160, "savefig.bbox": "tight"})


def bars(ax, labels, values, fmt, color=BLUE, xlabel=""):
    """Horizontal bars with a direct value label at every bar end (single series: no legend)."""
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.68, color=color)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel(xlabel)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt(v), va="center", ha="left", fontsize=8, color=INK)
    ax.set_xlim(0, max(values) * 1.15)


def fig_classes():
    mask = np.load(f"{CACHE}/train_mask.npy", mmap_mode="r")
    counts = np.zeros((len(mask), C), np.int64)
    for i in range(len(mask)):
        counts[i] = np.bincount(mask[i].ravel(), minlength=C)
    share = counts.sum(0) / counts.sum()
    presence = (counts > 0).mean(0)
    json.dump({"pixel_share": share.tolist(), "presence": presence.tolist()}, open("fig/eda_class_stats.json", "w"), indent=1)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
    names = [f"class {c}" for c in range(C)]
    bars(axes[0], names, share * 100, lambda v: f"{v:.1f}%" if v >= 0.95 else f"{v:.2f}%", xlabel="share of all training pixels (%)")
    axes[0].set_title("Pixel share per class")
    bars(axes[1], names, presence * 100, lambda v: f"{v:.0f}%", xlabel="share of training images that contain the class (%)")
    axes[1].set_title("How often a class appears in an image")
    fig.tight_layout(w_pad=3)
    fig.savefig("fig/eda_class_stats.png")
    plt.close(fig)
    print("fig/eda_class_stats.png | pixel share %:", np.round(share * 100, 2).tolist(), "| presence:", np.round(presence, 3).tolist())


def colour(mask):
    return LABEL_RGB[mask]


def legend_strip(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=LABEL_RGB[c] / 255) for c in range(C)]
    fig.legend(handles, [str(c) for c in range(C)], title="class id", ncol=C, loc="lower center", frameon=False, fontsize=7,
               title_fontsize=8, handlelength=1.0, columnspacing=0.8, bbox_to_anchor=(0.5, -0.03))


def fig_examples():
    img = np.load(f"{CACHE}/train_img.npy", mmap_mode="r")
    mask = np.load(f"{CACHE}/train_mask.npy", mmap_mode="r")
    test = np.load(f"{CACHE}/test_img.npy", mmap_mode="r")
    cols = [("train 0-999", img, mask, 130), ("train 1000-1999", img, mask, 1130), ("train 2000-2999", img, mask, 2130),
            ("train 3000-3999", img, mask, 3130), ("test 4800-4899 (dust)", test, None, 850), ("test 4900-4999 (fog)", test, None, 950)]
    fig, axes = plt.subplots(2, len(cols), figsize=(15, 4.4))
    for k, (title, im, mk, row) in enumerate(cols):
        axes[0, k].imshow(im[row])
        axes[0, k].set_title(title, fontsize=8)
        if mk is not None:
            axes[1, k].imshow(colour(mk[row]), interpolation="nearest")
        else:
            axes[1, k].text(0.5, 0.5, "no labels\n(test set)", ha="center", va="center", color=INK2, fontsize=8, transform=axes[1, k].transAxes)
        for a in axes[:, k]:
            a.set_xticks([]), a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    legend_strip(fig)
    fig.tight_layout(w_pad=0.4, h_pad=0.4)
    fig.savefig("fig/eda_examples.png")
    plt.close(fig)
    print("fig/eda_examples.png")


def fig_haze():
    img = np.load(f"{CACHE}/train_img.npy", mmap_mode="r")
    disp = np.load(f"{CACHE}/disp_train.npy", mmap_mode="r")
    test = np.load(f"{CACHE}/test_img.npy", mmap_mode="r")
    a, b = 2260, 2261                                             # even id -> dust, odd id -> fog (fog_aug.deterministic_haze)
    panels = [("training frame (original)", np.array(img[a])),
              ("synthetic dust (augmentation)", fog_aug.deterministic_haze(np.array(img[a]), np.asarray(disp[a], np.float32), a)),
              ("synthetic fog (augmentation)", fog_aug.deterministic_haze(np.array(img[b]), np.asarray(disp[b], np.float32), b)),
              ("real test frame, dust", np.array(test[860])), ("real test frame, fog", np.array(test[960]))]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 2.6))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=0.4)
    fig.savefig("fig/aug_haze.png")
    plt.close(fig)
    print("fig/aug_haze.png")


def fig_results(runs):
    rows = []
    for name in runs or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob("runs/*/log.jsonl")):
        path = f"runs/{name}/log.jsonl"
        if not os.path.exists(path):
            continue
        recs = [json.loads(line) for line in open(path)]
        recs = [r for r in recs if "val" in r]
        if recs:
            rows.append((name, recs[-1]["val"]["comp"], recs[-1]["epoch"]))
    if not rows:
        print("no finished runs")
        return
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(rows) + 1.3))
    bars(ax, [f"{n} ({e} ep)" for n, _, e in rows], [v for _, v, _ in rows], lambda v: f"{v:.3f}", xlabel="validation score (fold 4, competition metric)")
    ax.set_xlim(0.6, max(v for _, v, _ in rows) + 0.03)
    ax.set_title("Validation score of every training run")
    fig.savefig("fig/results_models.png")
    plt.close(fig)
    print("fig/results_models.png", rows)


def load_pred(pred_dir):
    files = sorted(glob.glob(f"{pred_dir}/*.png"), key=lambda p: int(os.path.basename(p)[:-4]))
    ids = np.array([int(os.path.basename(p)[:-4]) for p in files])
    mask = np.load(f"{CACHE}/train_mask.npy", mmap_mode="r")
    return ids, files, mask


def fig_error_by_size(pred_dir):
    ids, files, mask = load_pred(pred_dir)
    edges = [1, 50, 200, 1000, 5000, 20000, 100000, 480001]
    lost, n_pairs, fa = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1), 0.0
    for i, f in zip(ids, files):
        p, g = cv2.imread(f, 0), np.asarray(mask[i])
        gt_n, pr_n = np.bincount(g.ravel(), minlength=C), np.bincount(p.ravel(), minlength=C)
        inter = np.bincount(g[p == g].ravel(), minlength=C)
        for c in range(C):
            if gt_n[c] == 0:
                fa += pr_n[c] > 0
                continue
            k = np.searchsorted(edges, gt_n[c], side="right") - 1
            lost[k] += 1 - inter[c] / (gt_n[c] + pr_n[c] - inter[c])
            n_pairs[k] += 1
    total = len(ids) * C
    labels = [f"{a}-{b - 1} px" for a, b in zip(edges[:-1], edges[1:])] + ["false alarms (class absent)"]
    values = np.append(lost, fa) / total
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars(ax, labels, values, lambda v: f"{v:.3f}", xlabel="score lost (share of the whole metric)")
    ax.set_title(f"Where the score is lost, by ground-truth area of the class in the image (total lost {values.sum():.3f})")
    fig.savefig("fig/error_by_size.png")
    plt.close(fig)
    print("fig/error_by_size.png", dict(zip(labels, np.round(values, 4).tolist())), "pairs per bin", n_pairs.astype(int).tolist())


def fig_error_examples(pred_dir, pick=(2085, 1190, 3295)):
    ids, files, mask = load_pred(pred_dir)
    img = np.load(f"{CACHE}/train_img.npy", mmap_mode="r")
    pick = [i for i in pick if i in set(ids.tolist())] or ids[:: max(1, len(ids) // 3)][:3].tolist()
    fig, axes = plt.subplots(len(pick), 4, figsize=(13, 2.55 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(pick):
        p, g = cv2.imread(f"{pred_dir}/{i}.png", 0), np.asarray(mask[i])
        wrong = np.full(g.shape + (3,), 255, np.uint8)
        wrong[p != g] = (220, 60, 61)
        for ax, (t, im) in zip(axes[r], [(f"image {i}", img[i]), ("ground truth", colour(g)), ("prediction", colour(p)),
                                         (f"wrong pixels ({(p != g).mean() * 100:.1f}%)", wrong)]):
            ax.imshow(im, interpolation="nearest")
            ax.set_title(t, fontsize=8)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    legend_strip(fig)
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    fig.savefig("fig/error_examples.png")
    plt.close(fig)
    print("fig/error_examples.png", pick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="classes examples haze results size errors")
    ap.add_argument("--pred", default="runs/ens4_f4/val_pred", help="validation predictions used for the error figures")
    ap.add_argument("--runs", nargs="*", default=None, help="run names for the comparison chart (default: all with a log)")
    args = ap.parse_args()
    os.makedirs("fig", exist_ok=True)
    todo = {"classes": fig_classes, "examples": fig_examples, "haze": fig_haze, "results": lambda: fig_results(args.runs),
            "size": lambda: fig_error_by_size(args.pred), "errors": lambda: fig_error_examples(args.pred)}
    for name, fn in todo.items():
        if args.only is None or name in args.only:
            fn()


if __name__ == "__main__":
    main()
