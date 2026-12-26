# Reproducing the final submission (S12, public LB 0.8121)

S12 is an equal-weight ensemble of three ViT-L/16 models trained on all 4000 labelled images with the
same four-stage recipe:

| Model | Seed | Stages 3-4 |
|---|---|---|
| `vitl_b2_s20pl_all` | 0 | with pseudo-labels on the 1000 unlabeled test images |
| `vitl_b2_s20pl_all_s1` | 1 | with pseudo-labels on the 1000 unlabeled test images |
| `vitl_b2_s20nopl_all` | 0 | labelled images only (shares stages 1-2 with the first model) |

The hyper-parameters, the TTA scales and the decoding gate were fixed on validation fold 4
(`docs/experiments.md`): the batch-2 schedule up to the 1.5x stage before these models were trained
(B25-B27), the 2x stage on an earlier batch-8 model (B14) and again afterwards on this design (B28, B29).
The training commands below match the configurations printed at the top of the training logs
(`logs/train_<name>.log`); the inference command is the one recorded in
`docs/submissions/sub12_ens_m_m2_nopl.json`. On one RTX 5090 (32 GB) the four stages of one model take
about 12 hours; the three models take about 27 hours because two of them share stages 1-2.
GPU training is not bit-reproducible; expect differences of a few thousandths.

**Prerequisites that this page does not rebuild.** Two inputs come from earlier experiments, whose
commands are in `docs/experiments.md`; together they cost roughly 20 more GPU-hours:

- the decoding gate `runs/vitl_pl1_ms_f4/eiou_gate.json`, tuned on validation with the fold-4 models
  B9 -> B11 -> P1 (about 8 hours);
- the earlier all-data model `runs/vitl_s20pl_all/ckpt.pt` (the S8 model, about 12 hours), which is one
  of the two models that produce the pseudo-labels of step 3.

## 0. Preparation

```bash
python code/data.py                       # decode the PNG files into the cache
python code/analysis/precompute_depth.py                # monocular depth of the training images (dust / fog augmentation)
python code/analysis/precompute_depth.py --split test   # the same for the test images (needed when pseudo-labels are used)
```

## 1. Stage 1 - 80 epochs, ViT input 1x, batch 2

```bash
python code/train.py --name vitl_b2_e80_all_s1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 80 --batch 2 --lr 0.001 --enc-lr 6e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 1.0 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 8 --seed 1 --refine-width 64 --grad-ckpt
python code/train.py --name vitl_b2_e80_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 80 --batch 2 --lr 0.001 --enc-lr 6e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 1.0 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 8 --seed 0 --refine-width 64 --grad-ckpt
```

## 2. Stage 2 - 12 epochs, ViT input 1.5x, batch 8, half the learning rate

```bash
python code/train.py --name vitl_b2_s15ft_all_s1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 12 --batch 8 --lr 0.0005 --enc-lr 3e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 1.5 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 4 --seed 1 --refine-width 64 --init runs/vitl_b2_e80_all_s1/ckpt.pt --grad-ckpt
python code/train.py --name vitl_b2_s15ft_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 12 --batch 8 --lr 0.0005 --enc-lr 3e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 1.5 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 4 --seed 0 --refine-width 64 --init runs/vitl_b2_e80_all/ckpt.pt --grad-ckpt
```

## 3. Pseudo-labels for the test images (models 1 and 2 only)

An ensemble of two models (the stage-2 model and the best earlier model; see the S9 and S10 rows of
the submission table in `docs/experiments.md`) predicts the 1000 test images with flip and multi-scale TTA; pixels whose mean
probability is at least 0.9 keep their predicted class, the rest are ignored (label 255). The exact
commands, including which models were ensembled for each set of pseudo-labels, are in
`docs/experiments.md` (sections on self-training and on S9 / S10). They write
`runs/pseudo/ens_b2_all_test_t90` and `runs/pseudo/ens_b2s1_all_test_t90`.

## 4. Stage 3 - 6 epochs, ViT input 1.5x, a quarter of the initial learning rate

```bash
python code/train.py --name vitl_b2_pl_all_s1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --batch 8 --lr 0.00025 --enc-lr 1.5e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 1.5 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 2 --seed 1 --refine-width 64 --pseudo-test runs/pseudo/ens_b2s1_all_test_t90 --init runs/vitl_b2_s15ft_all_s1/ckpt.pt --grad-ckpt
python code/train.py --name vitl_b2_pl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --batch 8 --lr 0.00025 --enc-lr 1.5e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 1.5 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 2 --seed 0 --refine-width 64 --pseudo-test runs/pseudo/ens_b2_all_test_t90 --init runs/vitl_b2_s15ft_all/ckpt.pt --grad-ckpt
python code/train.py --name vitl_b2_nopl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --batch 8 --lr 0.00025 --enc-lr 1.5e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 1.5 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 2 --seed 0 --refine-width 64 --init runs/vitl_b2_s15ft_all/ckpt.pt --grad-ckpt
```

## 5. Stage 4 - 6 epochs, ViT input 2x, batch 4

```bash
python code/train.py --name vitl_b2_s20pl_all_s1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --batch 4 --lr 0.00025 --enc-lr 1.5e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 2.0 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 2 --seed 1 --refine-width 64 --pseudo-test runs/pseudo/ens_b2s1_all_test_t90 --init runs/vitl_b2_pl_all_s1/ckpt.pt --grad-ckpt
python code/train.py --name vitl_b2_s20pl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --batch 4 --lr 0.00025 --enc-lr 1.5e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 2.0 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 2 --seed 0 --refine-width 64 --pseudo-test runs/pseudo/ens_b2_all_test_t90 --init runs/vitl_b2_pl_all/ckpt.pt --grad-ckpt
python code/train.py --name vitl_b2_s20nopl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --batch 4 --lr 0.00025 --enc-lr 1.5e-05 --layer-decay 0.9 --wd 0.05 --drop-path 0.2 --vit-scale 2.0 --cnn-scale 2.0 --cnn-level 2 --speckle-weight 1.0 --val-chunk 20 --lovasz 1.0 --aux 0.4 --haze-p 0.3 --ema 0.999 --warmup 1.0 --eval-every 2 --seed 0 --refine-width 64 --init runs/vitl_b2_nopl_all/ckpt.pt --grad-ckpt
```

## 6. Inference, decoding and the submission file

Flip + three ViT input scales, probabilities averaged over the three models, expected-IoU decoding
with the per-class gate tuned on validation (`eiou_gate.json`, see `docs/experiments.md`, S5e). The
script writes the masks, builds the CSV and verifies it (row count, columns, image order, mask size,
and that every RLE decodes back to the mask).

```bash
python code/infer.py --ckpts runs/vitl_b2_s20pl_all/ckpt.pt runs/vitl_b2_s20pl_all_s1/ckpt.pt runs/vitl_b2_s20nopl_all/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub12_ens_m_m2_nopl/masks --csv submissions/sub12_ens_m_m2_nopl.csv --batch 1
```

## The version without pseudo-labels (S11, public LB 0.8081)

Train only `vitl_b2_s20nopl_all` (stages 1, 2, then the two `nopl` commands) and run the same inference
command with that single checkpoint and a gate tuned with a model that was never trained on
pseudo-labels (the haze parameters are still fitted to the statistics of the test images); the
recorded command is in `docs/submissions/sub11_vitl_b2_notest.json`.
