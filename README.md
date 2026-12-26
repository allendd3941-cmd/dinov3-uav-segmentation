# UAV-Seg: pixel-exact semantic segmentation of UAV imagery with a dual-branch DINOv3 network

Semantic segmentation of synthetic UAV aerial images (16 classes, 800×600) under a per-image,
per-class mean-IoU metric, with two weather conditions (dust and fog) that appear only in the test set.

This repository contains the complete project: the feasibility study carried out before any GPU
training, the model and training code, every experiment and every leaderboard submission with the
commands that produced them, the error analysis, and a paper describing the method and the findings.

**Result.** Public leaderboard mIoU **0.8121**, 1st of 72 teams (runner-up 0.8001), in a private
in-class Kaggle competition (Machine Learning, Department of Electrical Engineering, National Cheng
Kung University, 2026). The same submission scores 0.8009 on the private split, which was released
after the competition closed. The best version trained without pseudo-labels on the test images scores
0.8081 (public) and 0.7959 (private).

| | |
|---|---|
| Paper | [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/`](paper)) |
| Experiment record | [`docs/experiments.md`](docs/experiments.md) |
| Research log | [`docs/research-log.md`](docs/research-log.md) |
| Reproduction commands | [`docs/reproduce.md`](docs/reproduce.md) |

## What is in here

**A study of the metric before choosing a model.** The score is the mean over *image × class* cells of
the IoU, and a class absent from both prediction and ground truth counts as 1. Writing it as
`score = (1 − p)(1 − FA) + p·X` (presence rate `p`, false-alarm rate `FA`, IoU-when-present `X`) shows
that one stray pixel of an absent class costs a full cell, and that a 30-pixel object weighs as much as
half an image. Feeding processed ground truth back into the metric gives hard ceilings: shifting the
labels by one pixel scores 0.814, and predicting at 1/4 resolution then upsampling scores 0.823.
The output therefore has to be produced at native resolution.

**CPU-only probes that located the bottleneck.** Sixteen probes (small models and evaluations of them),
run without a GPU, showed that the dominant loss was semantic generalisation rather than detail: a fine-tuned ResNet34
reached a region mIoU of 0.82 on training views and 0.585 on validation views, because some classes are
*specific objects* (one particular roof, one particular tree) that can only be told apart from scene
context. A self-supervised ViT with global attention closed part of that gap; heavier augmentation and
retrieval did not.

**The model.** A DINOv3 ViT-L/16 sees the whole image and provides semantics; a convolutional pyramid
trained from scratch at strides 1/2/4/8 provides native-resolution detail; a U-Net-style decoder fuses
them. The ViT input can be enlarged independently of the output resolution.

```mermaid
flowchart LR
    I[Image 800×600] --> V["DINOv3 ViT-L/16<br/>input scaled 1× → 1.5× → 2×<br/>layers 6/12/18/24"]
    I --> C["Convolutional pyramid<br/>strides 1 / 2 / 4 / 8<br/>trained from scratch"]
    V --> D["U-Net-style decoder<br/>256 / 160 / 96 / 64"]
    C --> D
    D --> O[16-class logits at 800×600]
    D -.-> A["Auxiliary head<br/>class fractions per 8×8 cell"]
```

![Validation examples: image, ground truth, prediction and wrong pixels](fig/error_examples.png)

*Validation examples of an intermediate model (B11, validation 0.814): image, ground truth, prediction
and wrong pixels. Most of the remaining error is pixel-level speckle in foliage.*

**Training and decoding matched to the metric.** Cross-entropy plus a per-image Lovász-softmax over all
16 classes (absent classes included, which penalises false alarms directly); depth-aware synthetic dust
and fog built from monocular depth; progressive enlargement of the ViT input; expected-IoU decoding
instead of arg-max at test time.

**Measured findings** (all on one fixed validation fold of 800 images; run-to-run noise estimated at ±0.003):

| Change | Validation mIoU |
|---|---|
| ViT-B, 30 epochs, batch 8 | 0.746 |
| 30 → 80 epochs | 0.784 (+0.038) |
| batch 8 → batch 2 at the same number of epochs (4× the updates) | 0.797 (+0.013) |
| ViT-B → ViT-L | +0.015 to +0.019 at every stage |
| ViT input 1× → 1.5× fine-tune | +0.015 |
| ViT input 1.5× → 2× fine-tune (against a control trained equally long) | +0.005 |
| Final single model: ViT-L, batch 2, 1× → 1.5× → 2×, TTA + expected-IoU decoding | **0.839** |

Things that did not help are recorded with the same care: OHEM, random-zoom augmentation, a
full-resolution refinement head, a pretrained ConvNeXt detail branch (small gain at about twice the cost),
ensembles with weaker members, and — on the final pipeline — self-training on the unlabeled test images
(0.8069 with, 0.8081 without; the difference is below the noise).

**An error analysis that corrected an earlier conclusion.** Two thirds of the remaining error sits in
"speckle" regions where foliage and background alternate pixel by pixel. These pixels were first judged
unlearnable from a single image; direct tests (label determinism across near-static frame pairs,
end-to-end memorisation of four images, per-layer probes) showed that the labels are a deterministic
function of the image and that the model can represent them. The error is underfitting, and the
investigation led to the batch-size finding above.

## Leaderboard submissions

| # | Model | Validation | Public LB | Private LB |
|---|---|---|---|---|
| S1 | ViT-B, 30 epochs (calibration submission) | 0.749 | 0.7097 | 0.6830 |
| S4 | ViT-L, 80 epochs + 1.5× fine-tune | 0.818 | 0.7818 | 0.7679 |
| S5e | + self-training + expected-IoU decoding | 0.821 | 0.7871 | 0.7771 |
| S6 | same recipe retrained on all 4000 images | – | 0.7952 | 0.7860 |
| S8 | + 2× fine-tune | – | 0.7970 | 0.7874 |
| S9 | stage 1 at batch 2 | – | 0.8069 | 0.7979 |
| S10 | two seeds | – | 0.8101 | 0.8007 |
| S11 | ablation: S9 without pseudo-labels | 0.839† | 0.8081 | 0.7959 |
| **S12** | **S10 + the S11 model (three models)** | – | **0.8121** | **0.8009** |

† Validation score of the same design trained on the validation split (B29); the submitted model was
trained on all 4000 images.

Twelve submissions in total; each one is recorded in [`docs/submissions/`](docs/submissions) with its
models, training arguments, decoding settings, command and file hash. The gap between validation and
the public leaderboard was measured with the first submission (−0.039) and stayed between −0.031 and
−0.039 afterwards, which allowed later scores to be estimated before submitting. The private scores
(200 test images) became visible only after the competition closed and were not used for any decision.

## Repository layout

```
code/               model, data, losses, training, evaluation, inference, submission writer
code/analysis/      49 analysis scripts: metric oracles, CPU probes, Monte Carlo feasibility
                    estimates, error decomposition, speckle diagnostics, figures
scripts/            job queue and watchdog for unattended GPU runs, smoke tests, submission snapshots
tests/              unit tests for the metric, the submission encoding, the folds, the loss and the model
docs/experiments.md every experiment: settings, scores, decomposition, log and figure names
docs/research-log.md the feasibility study and the dated updates that followed each result
docs/submissions/   one JSON record per leaderboard submission
docs/reproduce.md   commands that rebuild the final submission
plan/               parameters of the Monte Carlo feasibility estimates
logs/               training, inference and analysis logs (209 files)
fig/                training curves and figures, all produced by the code
paper/              the paper (LaTeX source and PDF)
```

## Getting started

```bash
# environment: Python 3.12, PyTorch 2.15 with CUDA; see requirements.txt and the Dockerfile
pip install -r requirements.txt
python -m pytest tests -q            # 7 tests, no dataset or GPU required
```

**Data.** The dataset belongs to the course and is not redistributed. To run the pipeline, place it as

```
UAV_dataset/train/imgs/0.png … 3999.png      UAV_dataset/train/masks/0.png … 3999.png
UAV_dataset/test/imgs/4000.png … 4999.png    sample_submission.csv   (repository root)
```

**Train and evaluate one model** (validation fold 4, about 50 minutes on an RTX 5090):

```bash
python code/data.py                        # decode the PNG files into a memory-mapped cache
python code/analysis/precompute_depth.py   # monocular depth for the dust / fog augmentation
python code/train.py --name vitb_b2_f4 --fold 4 --epochs 30 --batch 2 2>&1 | tee logs/train_vitb_b2_f4.log
python code/evaluate.py --ckpt runs/vitb_b2_f4/ckpt.pt --fold 4 --flip
```

`train.py` prints its log, saves the checkpoint under `runs/<name>/` and writes its loss / validation
curves to `fig/` while it runs; the files in `logs/` were captured with `tee` as above.
The full four-stage recipe of the final models is in [`docs/reproduce.md`](docs/reproduce.md).

## Reproducibility and limits

- Seeds are fixed, but GPU training is not bit-reproducible; the run-to-run difference is estimated at
  about ±0.003 (it was not measured with a multi-seed study).
- Model weights are not included (three ViT-L checkpoints). The DINOv3 backbone weights are downloaded
  through `timm` and are subject to their own licence.
- The all-data models behind S6–S12 have no local validation score by construction; their design was
  fixed on the validation fold and confirmed only by the public leaderboard.
- The public leaderboard uses 800 test images and the private split 200; only this project's own
  private scores are known, so no private ranking is claimed.
- Commit ids inside `docs/` refer to the private development history and do not resolve in this
  repository.
- Open problems are stated in the paper: the speckle regions are still underfitted, and the two
  "specific object" classes (14 and 15) remain at an IoU of 0.50 and 0.58.

## Citation

```bibtex
@misc{wang2026uavseg,
  author = {Yu-Cheng Wang},
  title  = {Global Semantics, Pixel-Exact Output: A Dual-Branch DINOv3 Network for
            Per-Image mIoU on Synthetic UAV Imagery},
  year   = {2026},
  note   = {Technical report},
  url    = {https://github.com/allendd3941-cmd/dinov3-uav-segmentation}
}
```

## Licence

Code and documentation: MIT (see [`LICENSE`](LICENSE)). The dataset and the pretrained weights are not
part of this repository and keep their own terms.

**Author:** Yu-Cheng Wang, National Cheng Kung University.
