# Experiment record

The settings and results of all experiments are recorded here, in the order in which they were run; it is the data source for the comparison tables of the paper (`paper/`).

> Experiment ids: P = CPU probes of the planning stage, B = GPU training runs, S = leaderboard submissions.
> In section B, "P1" also denotes the pseudo-label fine-tune of B11 (run name `vitl_pl1`).
> "The report" refers to the course report whose content is now in `paper/`. Log and figure names point to
> `logs/` and `fig/`; paths under `runs/`, `releases/` and `submissions/` are local outputs (weights, caches,
> submission files) that are not part of the repository. Commit ids refer to the private development history.
> "No test images" in the records of the S11 branch (B28, B29, S11) means that no pseudo-labels are used and no
> test image enters training. The dust / fog synthesis, shared by all GPU runs, takes its parameters from
> label-free image statistics of the test set (`code/fog_aug.py`; see the paper).

- **comp mIoU**: a local reproduction of the competition score (`code/metric.py`) - one IoU is computed for each image and each class, 1.0 is recorded when neither the GT nor the prediction contains the class, and the mean is then taken over "image × class".
- **min-area rule**: per-class post-processing (`code/postprocess.py`): a class whose predicted area in an image is below a per-class threshold, tuned by 2-fold cross-validation, is removed from that image and its pixels take the nearest remaining label. It suppresses false alarms.
- **dataset mIoU**: the conventional computation (accumulate the confusion matrix over the whole dataset, then compute).
- **validation split**: the 400 images with `(index // 20) % 10 == 9` (20 consecutive frames held out of every 200, 100 images for each of the four weather types); the other 3600 images are used for training. The class presence rate of this split is p = 0.689, lower than the 0.736 of the whole training set (see A5); the main training uses 5-fold block-wise cross-validation instead.
- Kaggle submissions: none during the planning stage (section A); the twelve made later are listed in section B.

## A. Planning stage (2026-12-04, CPU only throughout, GPU not used)

### A1. Data facts

| Item | Result | Code |
|---|---|---|
| Image / mask size | all 800×600; mask values 0–15 | `analysis/eda_stats.py` |
| File colour | the R and B channels are swapped in the files (the array returned by `cv2.imread` shows natural colours only when it is taken directly as RGB) | visual inspection |
| Class distribution | the class ids happen to be in order of decreasing pixel count: class 0 takes 33.0%, class 1 takes 23.9%, ..., class 15 takes 0.45% | `analysis/eda_stats.py` |
| Number of classes present per image | mean 11.78 / 16 (11.0 on the validation split); the class presence rate per 100 images lies in the range 0.47–0.87 | same as above |
| Small objects | when classes 7–15 are present, the area is < 100 px in 10–31% of the cases | same as above |
| Boundary density | 16.4% of the pixels have another class within 1 px; 24.5% within 2 px | planning script |
| Training set ordering | one weather type per 1000 images; adjacent frames are mostly different views (near-duplicates only about 4–9%) | planning script |
| Test set ordering | 4000–4799 are the four seen weather types, 200 images each; **4800–4899 dust, 4900–4999 fog** (200 images in total = 20%) | outlier detection on image statistics (202 outliers, 194 of them among the last 200 images) + visual inspection |
| Whether views repeat | No: the median agreement between each mask and its most similar other mask (at 1/8 resolution) is 0.68, and only 0.6% reach ≥ 0.98; the same holds across weather types | `analysis/view_overlap.py`, `logs/cpu_view_overlap.log` |
| Closeness of test to train | for the seen weather types, the nearest-neighbour similarity of test images to train is comparable to that within train (slightly lower for snow) | planning script |

### A2. GT-only oracles (sensitivity of the competition score to errors, 400 images)

| GT processed as follows and then used as the prediction | comp mIoU | dataset mIoU |
|---|---|---|
| Shift by 1 px | 0.814 | 0.879 |
| 3×3 majority-vote smoothing | 0.878 | 0.937 |
| 5×5 majority-vote smoothing | 0.838 | 0.911 |
| 1/2 resolution (area) → bilinear upsampling | 0.877 | 0.936 |
| 1/4 resolution (area) → bilinear upsampling | 0.823 | 0.900 |
| 1/8 resolution (area) → bilinear upsampling | 0.767 | 0.862 |
| 1/4 resolution, nearest | 0.744 | 0.821 |
| 1/8 resolution, nearest | 0.663 | 0.742 |

Conclusion: the annotation is fine-grained down to single pixels; any model that outputs at 1/4 resolution and then upsamples cannot exceed 0.823 even if its semantics are entirely correct.

### A3. CPU probe models

| # | Experiment | Setting | comp mIoU | dataset mIoU | Notes / log |
|---|---|---|---|---|---|
| P1 | Full-resolution U-Net (ResNet34) | 320² native crops, batch 8, stopped after 1000 iter | 0.433 | 0.322 | learns too slowly on CPU, of no reference value; `logs/cpu_probe_r34.log` |
| P2 | Half-resolution U-Net (ResNet18) predicting the class fractions of 4×4 cells | stopped after 5 epochs | 0.471 | 0.433 | same as above; `logs/cpu_stage1_r18.log` |
| P3 | Frozen DINOv2 ViT-S/14 + lightweight head (0.6M) | 6 epochs, bilinear upsampling | 0.563 | 0.522 | the classes are "model mesh types", frozen features are not enough; `logs/cpu_dino_head_vits.log` |
| P4 | **Upper bound of detail recovery**: input = image + class fractions of the GT in 4×4 cells; small 0.48M network | 256² crops, 2000 iter (< 1 epoch) | **0.899** | 0.947 | pixel accuracy 98.4%; 97.5% of the errors lie in the 1 px boundary band; `logs/cpu_refine_oracle.log` |
| P5 | **Region semantics only**: input = image + majority class of the GT in 8×8 cells; the same small network | 2000 iter | **0.767** | 0.883 | false-alarm rate (cell-weighted) 12.2%; `logs/cpu_refine_hard8.log` |
| P5+ | P5 + per-class min-area rule | 2-fold CV | **0.799** | – | +0.032; upper bound with all false alarms removed 0.805; `analysis/postproc_study.py` |
| P6 | P5 trained 4 times as long | 8000 iter (2.4 epochs) | 0.740 | 0.899 | X 0.717 → 0.742, but false alarms 12% → 26%; `logs/cpu_refine_hard8_long.log` |
| P6+ | P6 + min-area rule | 2-fold CV | **0.812** | – | +0.072; upper bound with all false alarms removed 0.822; `logs/cpu_postproc_long.log` |
| P9 | P6 trained for another 4000 iter (cross-entropy, lr 1e-3) | 12000 iter in total (3.6 epochs) | 0.743 | 0.902 | X 0.742 → 0.746, the small network has saturated; 0.816 after post-processing; `logs/cpu_refine_hard8_cont_ce.log` |
| P10 | P6 trained for another 4000 iter (cross-entropy + per-image Lovász, `code/losses.py`) | 12000 iter in total | **0.824** | 0.899 | X 0.745, false alarms 0.05%, misses higher; no extra gain from post-processing. The false alarms approach 0 partly because the input already reveals which classes are present; `logs/cpu_refine_hard8_cont_lov.log` |
| P11 | **Real semantic model**: fine-tuned ResNet34 + FPN, half-resolution whole image → class of each 8×8 cell (`analysis/semantic_probe.py`) | 30 epochs, CE + 0.5 Lovász | – | – | validation: region accuracy 0.881, region mIoU 0.585; training views: 0.948, 0.820. Validation rises by only 0.013 after epoch 14 (0.570 → 0.583 at epoch 30); `logs/cpu_sem_r34.log` |
| P12 | **End-to-end (no oracle)**: P11's predictions → P10's detail network (`analysis/e2e_eval.py`) | – | **0.619** | 0.577 | X 0.478, false alarms 6.9%, misses 22%; 0.624 after post-processing; 0.597 when converted to the training-set composition; `logs/cpu_e2e_sem_r34.log` |
| P13 | P11 + strong augmentation (random scaling 0.7–1.4) | 30 epochs | – | – | validation region mIoU 0.585 (same as P11), training views 0.773: augmentation does not help; `logs/cpu_sem_r34_aug.log` |
| P14 | Semantic stage replaced by a fine-tuned DINOv2 ViT-S/14 (+ shallow image branch) + strong augmentation | 20 epochs, backbone lr 3e-5 | – | – | validation region mIoU **0.663**, accuracy 0.909, training views 0.816; classes 14 / 15 are 0.29 / 0.12; `logs/cpu_sem_dinov2_aug.log` |
| P15 | **End-to-end (no oracle)**: P14's predictions → P10 | – | **0.662** | 0.651 | X 0.522, false alarms 2.7%; no gain from post-processing; 0.637 when converted to the training-set composition; `logs/cpu_e2e_sem_dinov2.log` |
| P16 | Retrieval + nearest-neighbour label transfer (frozen DINOv2, no training; `analysis/knn_probe.py`) | K = 20 images, k = 5 | – | – | patch mIoU 0.425, classes 14 / 15 are 0.08 / 0.07: ineffective; `logs/cpu_knn_probe.log` |
| P7 | P5 widened 2 times (1.89M) | stopped after 1000 iter | 0.757 | 0.866 | same as P5 at the same number of steps (X 0.679 vs 0.679), stopped because it is too slow; `logs/cpu_refine_hard8_w64.log` |
| P8 | Two-stage: a 1.09M network predicts the 4×4 class fractions from "image + 8×8 majority class", followed by P4's recovery network | 6000 iter | 0.787 | 0.876 | false alarms only 3%, but X 0.704 is lower than P6; `logs/cpu_fracnet.log` |
| P8+ | P8 + min-area rule | 2-fold CV | 0.790 | – | +0.004; `logs/cpu_postproc_fracnet.log` |

Cell-weighted decomposition of P4 / P5 (validation split: class presence rate p = 0.689):

| | IoU-when-present (X) | False-alarm rate (FA) | Miss rate |
|---|---|---|---|
| P4 | 0.853 | 0.0005 | 0.023 |
| P5 | 0.717 | 0.122 | 0.047 |

comp mIoU = (1 − p)(1 − FA) + p·X; both rows agree with the measured values.

### A5. Conversion to the class composition of the training set (p = 0.736)

The per-class X and FA on validation are re-weighted with the per-class presence rates of the 4000 training images (`analysis/reweight_study.py`, `logs/cpu_reweight_*.log`). The Monte Carlo simulation uses this set of numbers.

| Probe | argmax score | Score after post-processing | X after post-processing | FA after post-processing |
|---|---|---|---|---|
| P5 | 0.762 | 0.785 | 0.712 | 0.015 |
| P6 | 0.741 | 0.798 | 0.735 | 0.027 |
| P8 | 0.771 | 0.774 | 0.700 | 0.017 |
| P9 | 0.744 | 0.802 | 0.740 | 0.026 |
| P10 | 0.810 | 0.810 | 0.742 | 0.000 |
| P12 (end-to-end, ResNet34 semantics) | 0.593 | 0.597 | 0.467 | 0.041 |
| P15 (end-to-end, DINOv2 semantics) | 0.637 | 0.636 | 0.515 | 0.025 |
| P4 | 0.891 | 0.891 | 0.852 | 0.000 |

### A5b. On which object sizes the score is lost (validation, the 4410 cells in which the class is present)

| GT area (px) | Share | Mean IoU of P6 | Mean IoU of P4 |
|---|---|---|---|
| 1–50 | 5.1% | 0.011 | 0.229 |
| 50–200 | 5.3% | 0.266 | 0.650 |
| 200–1000 | 10.8% | 0.576 | 0.796 |
| 1000–5000 | 19.0% | 0.718 | 0.855 |
| 5000–20000 | 20.6% | 0.812 | 0.895 |
| > 20000 | 39.2% | 0.923 | 0.956 |

Objects smaller than 50 px reach only 0.23 even when sub-pixel information is given, so in practice they yield no score; raising X from 0.74 to above 0.76 has to come from the medium-sized objects of 200–20000 px, each gaining 0.02–0.05. `analysis/size_study.py`, `logs/cpu_size_study.log`.

### A5c. Semantic generalisation (per-class region IoU of P11)

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Training views | 0.95 | 0.92 | 0.95 | 0.81 | 0.86 | 0.80 | 0.85 | 0.81 | 0.76 | 0.65 | 0.90 | 0.79 | 0.70 | 0.82 | 0.89 | 0.67 |
| Validation views | 0.89 | 0.83 | 0.89 | 0.75 | 0.66 | 0.49 | 0.80 | 0.62 | 0.41 | 0.46 | 0.39 | 0.56 | 0.61 | 0.74 | 0.21 | 0.06 |

- Class 15 is the roofs of a few specific houses (among roofs of the same material on one building, part is class 15 and part is class 0); class 14 is specific trees (the rest are class 1). Confirmed by visual inspection.
- Class-balanced probes on frozen DINOv2 features (`analysis/separability_probe.py`, `logs/cpu_separability_probe.log`): the validation recall of the linear probe is 0.53 for class 14 (training 0.87) and 0.47 for class 15 (training 0.92); an MLP gets everything right on the training set but only 0.25 / 0.23 on validation.
- IoU of P12 by object size: 0.77 for > 20000 px (0.92 when the semantics are correct), 0.50 for 5000–20000 px (0.81), 0.30 for 1000–5000 px (0.72).

### A6. Ensemble and decoding (160-image validation subset, 2-fold CV)

| Setting | comp mIoU |
|---|---|
| P5 alone, argmax / + min-area rule | 0.751 / 0.774 |
| P6 alone, argmax / + min-area rule | 0.724 / 0.787 |
| P5 + P6 probability average, argmax | 0.758 |
| Ensemble + min-area rule | **0.788** |
| Ensemble + per-class logit offset | 0.768 |
| Ensemble + logit offset + min-area rule | 0.774 |

Conclusion: after post-processing the ensemble is only 0.001 above the better member (the two members share one architecture and differ in strength, which is not a favourable condition for an ensemble); the logit offset is harmful under cross-validation and is not adopted. `analysis/ensemble_decode_study.py`, `logs/cpu_ensemble_decode.log`.

### A4. Dust / fog (domain shift)

| Item | Result | Code |
|---|---|---|
| Monocular depth (Depth-Anything-V2-Small) | 0.4 s/image on CPU; still reasonable on the fog images of test | `analysis/precompute_depth.py` |
| Airlight colour (estimated from distant-scene pixels of test, no labels used) | dust [0.449, 0.416, 0.488], fog [0.469, 0.549, 0.633] (file channel order) | planning script |
| Fit of the synthesis parameters (gap in image statistics, in units of the test standard deviation) | fog: 2.45 → 0.42; dust: 1.87 → 0.61 | `analysis/fit_fog.py` |
| P3 on the synthetic dust / fog validation (no dust / fog training) | dust 0.564 → 0.525 (−6.9%); fog 0.562 → 0.505 (−10.1%) | `logs/cpu_dino_head_haze.log` |
| P3 trained for another 3 epochs with dust / fog augmentation | normal weather 0.567; dust 0.566 → 0.550 (−2.8%); fog 0.568 → 0.535 (−5.8%) | same as above |
| P5 (detail recovery, no dust / fog training) on synthetic dust / fog | dust 0.769 → 0.761 (−1.1%); fog 0.779 → 0.775 (−0.4%) | `analysis/refine_haze_eval.py` |
| Mean confidence on the real dust / fog images of test (label-free check) | dust 0.822 → 0.842; fog 0.800 → 0.812 (0.84–0.88 for the seen weather types) | `analysis/test_shift_check.py` |

### A7. Monte Carlo (parameters `plan/mc_params_*.json`, outputs `logs/mc_*.log`, `fig/mc_plan_*.png`)

Bottom-up (`analysis/monte_carlo.py`). The figures in parentheses are the estimates made before P11–P15 were included, when the semantic error was assumed to be 0.01–0.10. The measured relation X ≈ 0.74 − 0.65 × (1 − validation region mIoU) is now used, and the region mIoU of a GPU-class semantic stage is assumed to be 0.72 / 0.86 / 0.94.

| Plan version | P(LB > 0.8) | LB median |
|---|---|---|
| v1: single strong full-resolution model, argmax | 4% (19%) | 0.718 |
| v2: + dust / fog augmentation + min-area rule | 11% (51%) | 0.750 |
| v3 / v4: + detail design + Lovász + ensemble | 23% (65%) | 0.771 |
| Pessimistic assumptions | 6% (30%) | 0.730 |
| Optimistic assumptions | 56% (90%) | 0.805 |

Leaderboard-anchored on 1st place (`analysis/monte_carlo_lb.py`, `logs/mc_leaderboard_anchored.log`): 32%, LB median 0.787; 19% when the model quality equals that of 1st place, 58% when X is 0.04 higher.

## B. Main training (from 2026-12-05, GPU: RTX 5090)

Common settings (unless noted otherwise): `code/train.py`; model `code/model.py` (a DINOv3 ViT that sees the whole image + a full-resolution convolutional pyramid + a U-Net-style decoder, output stride 1);
input at the native 800×600 resolution without resizing; loss = CE + Lovász (per image, 16 classes) + 0.4 × an auxiliary loss on the 8×8 cell fractions; AdamW, layer-wise lr decay, cosine, EMA 0.999, bf16 mixed precision, batch 8;
augmentation = horizontal flip + brightness / gamma / channel gain + depth-based dust / fog synthesis (p = 0.3).
Validation = fold 4 of the 5-fold block-wise split (800 images, p = 0.726); the final evaluation includes horizontal-flip test-time augmentation (TTA). X = mean IoU-when-present, FA = false-alarm rate.
"Old 400" = the validation subset used in the planning stage (best CPU end-to-end result 0.662).

| # | Date | Model / setting | Epoch | Time | Validation comp | Old 400 | X | FA | Region mIoU | Training views comp | + min-area rule (2-fold CV) | Synthetic dust / fog (relative) | Log |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 12/05 | ViT-B/16 (DINOv3), ViT input 1× | 30 | 46 min | 0.7458 | 0.7537 | 0.668 | 0.049 | 0.813 | 0.789 | 0.7491 (FA 0.030) | −2.7% / −5.4% | `logs/train_vitb_f4.log`, `fig/vitb_f4_curves.png` |
| B2 | 12/05 | ViT-B/16, ViT input upscaled 1.5× (token spacing about 10.7 px) | 30 | 85 min | 0.7606 | 0.7670 | 0.686 | 0.042 | 0.827 | 0.800 | 0.7614 (FA 0.028) | −2.5% / −6.5% | `logs/train_vitb_s15_f4.log`, `fig/vitb_s15_f4_curves.png` |
| B3 | 12/06 | ViT-L/16 (DINOv3), ViT input 1×, enc lr 6e-5, layer decay 0.9, drop-path 0.2, ViT gradient checkpointing | 30 | 106 min | 0.7643 | 0.7719 | 0.689 | 0.036 | 0.844 | 0.794 | 0.7649 (FA 0.026) | −2.8% / −4.9% | `logs/train_vitl_f4.log`, `fig/vitl_f4_curves.png` |
| B4 | 12/06 | ViT-B/16 + pretrained ConvNeXt-T (DINOv3) high-resolution branch (image upscaled 2×, features attached at stride 2 / 4 / 8), ViT gradient checkpointing | 30 | 98 min | 0.7597 | 0.7671 | 0.688 | 0.051 | 0.813 | 0.823 | 0.7617 (FA 0.031) | −2.5% / −5.9% | `logs/train_vitb_cnn_f4.log`, `fig/vitb_cnn_f4_curves.png` |
| B5 | 12/06 | B1 + OHEM (cross-entropy computed only on the hardest 25% of the pixels) | 30 | 65 min (GPU shared with inference) | 0.7426 | 0.7516 | 0.664 | 0.049 | 0.822 | 0.785 | – | −3.1% / −5.6% | `logs/train_vitb_ohem_f4.log`, `fig/vitb_ohem_f4_curves.png` |
| B6 | 12/06 | B1, trained for 80 epochs (otherwise identical) | 80 | 127 min | **0.7835** | 0.7880 | 0.717 | 0.040 | 0.847 | 0.851 | **0.7858** (FA 0.026) | −2.6% / −5.7% | `logs/train_vitb_e80_f4.log`, `fig/vitb_e80_f4_curves.png` |
| B7 | 12/06 | B3 (ViT-L, 30 epochs) then fine-tuned for 12 epochs with ViT input 1.5× (`--init runs/vitl_f4/ckpt.pt`, lr 5e-4, enc lr 3e-5) | 30 + 12 | 108 min (GPU shared with inference) | 0.7869 | 0.7938 | 0.718 | 0.032 | 0.866 | 0.815 | 0.7882 (FA 0.020) | −2.2% / −4.6% | `logs/train_vitl_s15ft_f4.log`, `fig/vitl_s15ft_f4_curves.png` |
| B8 | 12/06 | B1, encoder learning rate doubled and layer-wise decay relaxed (enc lr 2e-4, layer decay 0.9; the learning rate of the lowest layer is 8 times that of B1) | 30 | 63 min (GPU shared with inference) | 0.7524 | 0.7601 | 0.677 | 0.047 | 0.823 | 0.804 | 0.7545 (FA 0.033) | −3.0% / −5.9% | `logs/train_vitb_lr2_f4.log`, `fig/vitb_lr2_f4_curves.png` |
| B9 | 12/06 | B3's settings (ViT-L/16, 1×) trained for 80 epochs (`vitl_e80_f4`; enc lr 6e-5, layer decay 0.9, drop-path 0.2, `--grad-ckpt`) | 80 | 275 min | 0.7988 | 0.8035 | 0.734 | 0.031 | 0.872 | 0.853 | 0.8001 (FA 0.018) | −2.3% / −5.3% | `logs/train_vitl_e80_f4.log`, `fig/vitl_e80_f4_curves.png` |
| B10 | 12/06 | B6 (ViT-B, 80 epochs) then fine-tuned for 12 epochs with ViT input 1.5× (`vitb_e80_s15ft_f4`; `--init runs/vitb_e80_f4/ckpt.pt`, lr 5e-4, enc lr 5e-5, `--grad-ckpt`) | 80 + 12 | 51 min | 0.7974 | 0.8019 | 0.733 | 0.033 | 0.857 | 0.850 | 0.7991 (FA 0.021) | −2.3% / −6.0% | `logs/train_vitb_e80_s15ft_f4.log`, `fig/vitb_e80_s15ft_f4_curves.png` |
| B11 | 12/06 | B9 (ViT-L, 80 epochs) then fine-tuned for 12 epochs with ViT input 1.5× (`vitl_e80_s15ft_f4`; `--init runs/vitl_e80_f4/ckpt.pt`, lr 5e-4, enc lr 3e-5, layer decay 0.9, drop-path 0.2, `--grad-ckpt`) | 80 + 12 | 106 min (GPU shared with inference part of the time) | **0.8139** | 0.8187 | 0.753 | 0.025 | 0.884 | 0.855 | 0.8143 (FA 0.017) | −2.4% / −5.0% | `logs/train_vitl_e80_s15ft_f4.log`, `fig/vitl_e80_s15ft_f4_curves.png` |
| B12 | 12/06 | B10 + native-resolution refinement head (`--refine 4 --freeze-base`: 4 residual blocks, 64 channels, input = decoder features + stride 1 features + image + probabilities of the first prediction; everything else frozen), `vitb_refine4_f4`, batch 4, lr 1e-3 | 3 (6 planned, stopped early) | 13 min | 0.7930 (without flip; B10 under the same condition 0.793) | 0.7981 | 0.729 | 0.039 | 0.858 | 0.850 (B10: 0.850) | – | – | `logs/train_vitb_refine4_f4.log` |
| B13 | 12/06 | B6 (ViT-B, 80 epochs) + random scale-and-crop (`--scale 0.75 1.5`, 80% of the samples; the depth map is scaled along with the image, dust / fog synthesis as usual), `vitb_e80_zoom_f4` | 80 | 173 min (GPU shared with other jobs most of the time) | 0.7799 | 0.7864 | 0.710 | 0.035 | 0.857 | 0.816 | see `runs/vitb_e80_zoom_f4/min_area.json` | see log | `logs/train_vitb_e80_zoom_f4.log`, `fig/vitb_e80_zoom_f4_curves.png` |
| B14 | 12/07 | B11 → fine-tuned for 6 more epochs at ViT input 2.0× (batch 4, lr 2.5e-4 / enc lr 1.5e-5; identical to the control `vitl_ft2ctrl_f4` except for scale and batch), `vitl_s20ft_f4` | +6 | 102 min | **0.8201** | 0.8256 | 0.761 | 0.024 | 0.887 | 0.858 | – | see log | `logs/train_vitl_s20ft_f4.log`, `fig/vitl_s20ft_f4_curves.png` |
| B14c | 12/07 | Control for B14: B11 → kept at 1.5× and fine-tuned for 6 more epochs, batch 4 (otherwise identical to B14, differing only in the ViT input scale), `vitl_ft2ctrl_b4_f4` | +6 | 49 min | 0.8152 | 0.8206 | 0.755 | 0.025 | 0.885 | 0.857 | – | −2.3% / −4.7% | `logs/train_vitl_ft2ctrl_b4_f4.log`, `fig/vitl_ft2ctrl_b4_f4_curves.png` |
| B15 | 12/08 | Longer version of B14: B11 → fine-tuned for **12** epochs at ViT input 2.0× (otherwise as B14), `vitl_s20ft12_f4`. Epochs 2 / 4 / 6 / 8 / 10 (no flip): 0.8154 / 0.8169 / 0.8189 / 0.8187 / 0.8191 | +12 | 237 min (GPU shared with diagnostic experiments in the second half) | 0.8216 | 0.8269 | 0.764 | 0.025 | 0.888 | 0.862 | – | −2.2% / −5.1% | `logs/train_vitl_s20ft12_f4.log`, `fig/vitl_s20ft12_f4_curves.png` |
| B16 | 12/08 | B6 extended to **120 epochs** (ViT-B, otherwise identical), `vitb_e120_f4`. Epochs 80 / 88 / 96 / 104 / 112 (no flip): 0.7871 / 0.7888 / 0.7888 / 0.7891 / 0.7893 | 120 | 176 min | **0.7937** | 0.7966 | 0.729 | 0.034 | 0.860 | 0.871 | – | −2.7% / −5.2% | `logs/train_vitb_e120_f4.log`, `fig/vitb_e120_f4_curves.png` |
| B17 | 12/08 | B1, decoder learning rate ×3 (`--lr 3e-3`), `vitb_lr3_f4` | 30 | 44 min | 0.7465 | 0.7535 | 0.669 | 0.048 | 0.815 | 0.790 | – | −3.1% / −6.1% | `logs/train_vitb_lr3_f4.log`, `fig/vitb_lr3_f4_curves.png` |
| B18 | 12/08 | B1 + cross-entropy weight ×3 in the speckle region (`--speckle-weight 3`), `vitb_spw3_f4` | 30 | 45 min | 0.7492 | 0.7574 | 0.673 | 0.048 | 0.816 | 0.796 | – | −3.2% / −5.8% | `logs/train_vitb_spw3_f4.log`, `fig/vitb_spw3_f4_curves.png` |
| B19 | 12/08 | B1, **batch 2** (number of updates ×4), `vitb_b2_f4` | 30 | 50 min | **0.7659** | 0.7727 | 0.693 | 0.042 | 0.838 | 0.815 | – | −3.1% / −5.9% | `logs/train_vitb_b2_f4.log`, `fig/vitb_b2_f4_curves.png` |
| B20 | 12/08 | B1, **batch 1** (number of updates ×8), `vitb_b1_f4` | 30 | 58 min | 0.7684 | 0.7765 | 0.694 | 0.034 | 0.828 | 0.822 | – | −3.6% / −6.7% | `logs/train_vitb_b1_f4.log`, `fig/vitb_b1_f4_curves.png` |
| B21 | 12/08 | B6, **batch 2** (80 epochs, number of updates 128000), `vitb_b2_e80_f4`. Epochs 56 / 64 / 72 (no flip): 0.7900 / 0.7917 / 0.7923 | 80 | 131 min | **0.7965** | 0.8004 | 0.733 | 0.036 | 0.860 | 0.873 | – | −2.4% / −5.9% | `logs/train_vitb_b2_e80_f4.log`, `fig/vitb_b2_e80_f4_curves.png` |
| B22 | 12/08 | B1, validation changed to the last 200 consecutive images of each weather segment (`--val-chunk 200`, the 200 images farthest from the training frames; **the validation images differ from those of the other rows, so the scores cannot be compared directly**), `vitb_contig_f4` | 30 | 44 min | 0.7286 | – | 0.655 | 0.049 | 0.831 | 0.802 | – | −2.1% / −5.2% | `logs/train_vitb_contig_f4.log`, `fig/vitb_contig_f4_curves.png` |
| B23 | 12/08 | B19 (batch 2) + pretrained ConvNeXt-T high-resolution branch (image upscaled 2×, `--grad-ckpt`), `vitb_cnn_b2_f4` | 30 | 102 min | 0.7774 | 0.7831 | 0.710 | 0.043 | 0.835 | 0.844 | – | −2.3% / −5.7% | `logs/train_vitb_cnn_b2_f4.log`, `fig/vitb_cnn_b2_f4_curves.png` |
| B24 | 12/08 | B19 (batch 2) + full-resolution refinement path with 6 residual blocks, trained end-to-end from scratch (`--refine 6 --grad-ckpt`), `vitb_refine6_b2_f4` | 30 | 103 min | 0.7692 | 0.7740 | 0.697 | 0.040 | 0.839 | 0.820 | – | −3.0% / −6.3% | `logs/train_vitb_refine6_b2_f4.log`, `fig/vitb_refine6_b2_f4_curves.png` |
| B25 | 12/08 | B9 (ViT-L/16, 1×, 80 epochs), **batch 2** (number of updates 128000), `vitl_b2_e80_f4`. Epochs 48 / 56 / 64 / 72 (no flip): 0.8055 / 0.8095 / 0.8117 / 0.8121 | 80 | 298 min | **0.8152** | 0.8202 | 0.757 | 0.031 | 0.874 | 0.874 | – | −2.0% / −5.1% | `logs/train_vitl_b2_e80_f4.log`, `fig/vitl_b2_e80_f4_curves.png` |
| B26 | 12/08 | B25 (ViT-L, batch 2, 80 epochs) then fine-tuned for 12 epochs with ViT input 1.5×, batch 8 (`vitl_b2_s15ft_f4`; `--init runs/vitl_b2_e80_f4/ckpt.pt`, otherwise as B11). Epochs 4 / 8 (no flip): 0.8240 / 0.8261 | 80 + 12 | 99 min | **0.8297** | 0.8343 | 0.775 | 0.025 | 0.893 | 0.873 | – | −2.2% / −4.8% | `logs/train_vitl_b2_s15ft_f4.log`, `fig/vitl_b2_s15ft_f4_curves.png` |
| B27 | 12/08 | B26 with the 1.5× fine-tune changed to **batch 2** (`vitl_b2_s15ft_b2_f4`, number of updates 19200). Epochs 4 / 8 (no flip): 0.8239 / 0.8270 | 80 + 12 | 96 min | 0.8299 | 0.8343 | 0.775 | 0.025 | 0.894 | 0.872 | – | −2.1% / −4.9% | `logs/train_vitl_b2_s15ft_b2_f4.log`, `fig/vitl_b2_s15ft_b2_f4_curves.png` |
| B28 | 12/10 | Branch that uses no test images (the S11 design rerun on the validation split): B26 fine-tuned for 6 more epochs at 1.5×, batch 8, using only the 3200 labelled images, without pseudo-labels (`vitl_b2_nopl_f4`; `--init runs/vitl_b2_s15ft_f4/ckpt.pt`, lr 2.5e-4, enc lr 1.5e-5). Epochs 2 / 4 (no flip): 0.8259 / 0.8272 | 80 + 12 + 6 | 51 min | 0.8301 | 0.8347 | 0.775 | 0.025 | 0.893 | 0.876 | – | −2.2% / −5.0% | `logs/train_vitl_b2_nopl_f4.log`, `fig/vitl_b2_nopl_f4_curves.png` |
| B29 | 12/10 | B28 fine-tuned for 6 more epochs at ViT input 2×, batch 4, without pseudo-labels (`vitl_b2_s20nopl_f4`; `--init runs/vitl_b2_nopl_f4/ckpt.pt`). Epochs 2 / 4 (no flip): 0.8304 / 0.8309. Multi-scale TTA: 0.8349; plus expected-IoU decoding (threshold by 2-fold CV): **0.8386** | 80 + 12 + 6 + 6 | 102 min | **0.8341** | 0.8388 | 0.782 | 0.028 | 0.895 | 0.877 | – | −2.0% / −5.1% | `logs/train_vitl_b2_s20nopl_f4.log`, `fig/vitl_b2_s20nopl_f4_curves.png`, `logs/infer_vitl_b2_s20nopl_ms_f4.log`, `logs/postprocess_eiou_vitl_b2_s20nopl_ms_f4.log` |

Per-class IoU of B1 (when present): `[0.93, 0.862, 0.855, 0.716, 0.753, 0.612, 0.768, 0.541, 0.555, 0.529, 0.483, 0.568, 0.526, 0.713, 0.317, 0.291]`.

Error decomposition of B1 (`code/analysis/error_decomp.py`):

- Keeping only the "region majority class wrong" errors: 0.867; keeping only the "region right, pixel wrong" errors: 0.845. The loss is split roughly evenly between semantics and detail.
- Loss by target size (as a share of the total score): <50 px 0.040 (IoU 0.01), 50–200 px 0.033, 200–1000 px 0.046, 1000–5000 px 0.051, 5000–20000 px 0.040, >20000 px 0.032, false alarms 0.014.
- The training views (160 images, no augmentation) reach only 0.789, a gap of 0.04 to validation: the main problem at present is underfitting, not overfitting.

Error decomposition of B3: region-wrong errors only: 0.884 (0.867 for B1); region-right, pixel-wrong errors only: 0.850 (0.845 for B1). ViT-L improves semantics; detail is almost unchanged.

Error decomposition of B4: region-wrong errors only: 0.879; region-right, pixel-wrong errors only: 0.850. The high-resolution CNN branch improves the fit on the training views (0.789 → 0.823) and adds 0.014 on validation, but the "region right, pixel wrong" term stays at 0.85 (B1 0.845, B3 0.850, B4 0.850); the time per epoch is 3 times that of B1, a worse return than enlarging the ViT input by 1.5× (B2).

Ensemble (fold 4, B1 + B2 + B3 probability averaging + flip TTA, `code/infer.py --fold 4`): 0.7673 (0.7674 after the min-area rule), only 0.003 above the best single model B3. Ensembling is not the main lever.

How far the errors of B3 are from class boundaries (`code/analysis/boundary_errors.py`, `logs/boundary_errors_vitl_f4.log`):

| Distance to the GT boundary | Share of all pixels | Error rate within the band | Share of all errors |
|---|---|---|---|
| Adjacent to the boundary (1 px) | 20.0% | 15.4% | 61.7% |
| 2 px | 5.2% | 6.1% | 6.4% |
| 3–4 px | 8.5% | 4.2% | 7.2% |
| 5–16 px | 22.5% | 2.6% | 11.7% |
| > 16 px | 43.8% | 1.5% | 13.0% |

- Correcting only the pixels adjacent to the boundary: 0.764 → 0.904; correcting everything within 2 px: 0.941.
- Conversely, with the interior entirely correct and only the errors within 2 px kept: 0.797. In other words, **the errors on boundary pixels alone (gaps between leaves, patches in grass, thin elongated objects) are enough to push the score down to 0.80**.

What the very small targets are (`code/analysis/tiny_targets.py`, `logs/tiny_targets_vitl_f4.log`, validation predictions of B3):

| GT area | Share of all cells | Mean IoU | Loss | Connected components (median) | Bounding box (median) | Model predicts the class |
|---|---|---|---|---|---|---|
| < 50 px | 4.0% | 0.016 | 0.040 | 3 | 7 × 11 px | 31% (with overlap 9%) |
| 50–200 px | 3.8% | 0.175 | 0.032 | 8 | 25 × 81 px | 64% (with overlap 52%) |
| 200–1000 px | 7.9% | 0.460 | 0.043 | 14 | 52 × 194 px | 91% |

- These are not "small distant objects" but **objects that are occluded with only scattered fragments showing** (most are surrounded by class 1, e.g. roofs and cars behind gaps between leaves). Only 16–25% touch the image border.
- The < 50 px group (loss 0.040) is almost unpredictable and is treated as a fixed loss under this scoring; it is the same for every participant.
- The "predicted class presence rate" is the same on validation and test (0.659 vs 0.655), so the LB being 0.04 below validation is not due to a different class composition; the test views themselves are harder.

Multi-scale TTA (`code/infer.py --vit-scales`: only the input scale of the ViT branch changes, the output is still stride 1; B2, fold 4, with flip):

| ViT scale factor (relative to the 1.5× used in training) | Validation comp | X | FA |
|---|---|---|---|
| 1.0 (original) | 0.7606 | 0.686 | 0.041 |
| 1.2 (single scale) | 0.7636 | 0.689 | 0.038 |
| 1.0 + 1.33 | 0.7658 | 0.692 | 0.038 |
| 0.85 + 1.0 + 1.15 | 0.7652 | 0.691 | 0.037 |
| **1.0 + 1.15 + 1.3** | **0.7668** | 0.692 | 0.035 |
| 0.85 + 1.0 + 1.15 + 1.3 | 0.7666 | 0.692 | 0.036 |

- +0.006 for a single model, comparable to the gain from the three-model ensemble, with no retraining needed. Inference from here on defaults to 1.0 + 1.15 + 1.3.
- Scales larger than the training scale are actually better (1.2× alone gives +0.003), so training-time scale jitter `--vit-jitter` (the ViT input scale is changed randomly at every iteration, the mask is untouched) was added as a test.

B5: OHEM does not help (0.7426 vs 0.7458 for B1); not adopted.

**B6: training length is the biggest lever at present.** The same ViT-B, 30 epochs 0.7458 → 80 epochs 0.7835 (+0.038); a single model exceeds the 0.778 of the "four-model ensemble + multi-scale TTA".

- Progress within the 80-epoch schedule: ep 20 0.737, ep 40 0.769, ep 60 0.778, ep 80 0.7835 (the last one includes flip).
- Error decomposition: region-wrong errors only: 0.901 (B1 0.867, B3 0.884); region-right, pixel-wrong errors only: 0.859 (B1 0.845). Both terms improve, semantics more.
- Per-class IoU (when present): `[0.947, 0.883, 0.877, 0.763, 0.796, 0.663, 0.8, 0.584, 0.623, 0.605, 0.556, 0.626, 0.606, 0.754, 0.387, 0.4]`; classes 14 / 15 rise from 0.32 / 0.29 to 0.39 / 0.40.
- Training views 0.851, validation 0.784: the gap is starting to open, but validation is still rising.
- The earlier comparisons in which "B1–B5 are all 30 epochs" were therefore all made in an undertrained state; the relative order is usable, but the absolute numbers do not represent the ceiling of each configuration.

Ensemble + multi-scale TTA (fold 4; `logs/infer_ens4_f4.log`):

| Combination | Validation comp | X | FA | + min-area rule (2-fold CV) |
|---|---|---|---|---|
| B3 (ViT-L) single model, ViT scales 1.0 + 1.2 + 1.4 | 0.7716 | 0.696 | 0.029 | – |
| B3 single model, ViT scales 1.0 + 1.25 + 1.5 | 0.7724 | 0.697 | 0.028 | – |
| **B3 ×2 + B2 + B4 + B1, each with ViT scales 1.0 + 1.25 + 1.5** | **0.7777** | 0.703 | 0.023 | **0.7780** (FA 0.017) |

Per-class IoU after ensembling (when present): `[0.944, 0.878, 0.879, 0.749, 0.791, 0.64, 0.789, 0.562, 0.612, 0.588, 0.542, 0.605, 0.578, 0.755, 0.345, 0.343]`.

B7: training at 1× first and then fine-tuning briefly at 1.5× (progressive resizing) works: B3 0.7643 → 0.7869 (+0.023, only 12 more epochs). Error decomposition: region-wrong errors only: 0.906; region-right, pixel-wrong errors only: 0.856. The region mIoU of 0.866 is the highest so far.

B8: a higher encoder learning rate adds 0.007 at 30 epochs (0.7458 → 0.7524), far less than the +0.038 from longer training; the "undertraining" is not mainly caused by too small a learning rate.

B9: lengthening ViT-L from 30 to 80 epochs, 0.7643 → 0.7988 (+0.035), close to the +0.038 of ViT-B. The validation curve during training (without flip TTA) is almost flat after epoch 60 (0.7951 → 0.7958 → 0.7953 → 0.7956 → 0.7956), and only the final evaluation with flip TTA reaches 0.7988; at 1× input there is very little room left for longer training. Error decomposition: region-wrong errors only: 0.914; region-right, pixel-wrong errors only: 0.863 (B3: 0.884 / 0.850) - longer training mainly fixes semantic errors, while the loss from boundaries and tiny targets barely moves (the IoU of <50 px targets is still 0.044, loss 0.038).

B10: a fully trained ViT-B still gains 0.014 from the 1.5× fine-tune (0.7835 → 0.7974), almost catching up with the 1× ViT-L at 80 epochs (0.7988). The gain from progressive resizing is not just "12 more epochs of training": in the error decomposition, region-wrong errors only: 0.901 → 0.913; region-right, pixel-wrong errors only: 0.859 → 0.863.

B11: the 80-epoch ViT-L gains 0.015 from the 1.5× fine-tune (0.7988 → 0.8139), consistent with the +0.014 of B10; a single model without multi-scale TTA exceeds all earlier ensembles. Error decomposition: region-wrong errors only: 0.914 → 0.929; region-right, pixel-wrong errors only: 0.863 → 0.868.

**Where the detail error comes from (`code/analysis/detail_regions.py`, `logs/detail_regions_b11.log`, `logs/detail_regions_b11_trainview.log`).** Each image is split into three regions according to the ground truth: the speckle region (more than 40% of the pixels in a 7×7 window are adjacent to another class; mostly leaves interleaved with the class behind them), the boundary band (within 2 px of an ordinary boundary) and the interior. B11 + multi-scale TTA:

| Region | Share of pixels | Pixel error rate | Share of all error pixels | Only this region corrected | Only this region's errors kept |
|---|---|---|---|---|---|
| Validation (800 images, score 0.8168) | | | | | |
| Speckle region | 14.5% | 12.9% | 65.5% | **0.9406** | 0.8620 |
| Boundary band | 14.7% | 5.2% | 24.0% | 0.8507 | 0.9519 |
| Interior | 70.8% | 1.7% | 10.5% | 0.8265 | 0.9821 |
| Images seen in training (160 images, score 0.8574) | | | | | |
| Speckle region | 14.8% | 11.2% | 74.6% | 0.9685 | 0.8813 |
| Boundary band | 15.5% | 2.9% | 22.9% | 0.8797 | 0.9703 |
| Interior | 69.8% | 0.1% | 2.5% | 0.8586 | 0.9974 |

- Two thirds of the error pixels are in the speckle region; if the speckle region alone were entirely correct, validation would be 0.94.
- On images it has been trained on for 92 epochs, the model gets the interior almost entirely right (error rate 0.1%), yet the error rate in the speckle region is almost the same as on validation (11.2% vs 12.9%). This is not a generalisation problem: the speckle is not learned on the training images either.
- The speckle-region errors are spread evenly over all classes (correcting each class adds 0.004–0.011), so there is no single class to target.
- Zooming in: speckle that is sharp in the image (e.g. the per-pixel pattern produced by dithered transparency) is already predicted correctly pixel by pixel (error rate about 1%); the errors are where the image itself is blurred and leaves interleave with the background (error rate 14% or more).

B12: following the finding above, a test of the assumption of "insufficient capacity at native resolution". A native-resolution refinement head of 4 residual blocks is added on top of B10 and only the refinement head is trained. After 3 epochs validation is 0.7930 and images seen in training 0.850, exactly the same as without the refinement head (the weights of the refinement head were updated; it is not that it was left untrained). **More capacity at native resolution cannot learn the remaining speckle error**; the assumption does not hold; not adopted.

B13: random scale-and-crop is 0.004 below B6 (0.7799 vs 0.7835). The training-set score drops from 0.851 to 0.816 and the gap between training and validation shrinks from 0.067 to 0.036, but validation does not rise: the generalisation gap of this dataset cannot be closed by geometric augmentation (the planning stage reached the same conclusion on ResNet34). Not adopted.

B14: the ViT input is enlarged further from 1.5× to 2.0× and fine-tuned for 6 epochs, 0.8139 → 0.8201; the control that is likewise fine-tuned for 6 more epochs but stays at 1.5× gives 0.8150, so the net effect of 2× is +0.005 (epochs 2 / 4 / 6: 0.8156 / 0.8170 / 0.8201, control 0.8109 / 0.8124 / 0.8150). Relative drop under synthetic dust / fog: −2.1% / −5.4% (control −2.2% / −4.9%). The confound of changing the batch size from 8 to 4 (batch 8 does not fit at 2×) is checked separately with B14c: the 1.5×, batch 4 control gives 0.8152 (epochs 2 / 4 / 6: 0.8126 / 0.8132 / 0.8152), the same as the batch 8 control at 0.8150, so the +0.005 comes from the resolution, not the batch size. Limitation: each configuration was run only once (a single seed). Training time is about 16 minutes per epoch (about 9 minutes at 1.5×).

Inference scales of the 2× model (B14) (validation, with flip; `logs/infer_vitl_s20ft_tta_f4.log`):

| ViT scale factor (relative to the 2.0× used in training) | Validation comp | X | FA |
|---|---|---|---|
| 1.0 | 0.8201 | 0.761 | 0.024 |
| 1.0 + 1.15 | 0.8210 | 0.761 | 0.020 |
| 0.85 + 1.0 + 1.15 | 0.8204 | 0.761 | 0.022 |
| **1.0 + 1.15 + 1.3** | **0.8212** | 0.760 | 0.018 |

Multi-scale adds only 0.001 (+0.003 for B11 at 1.5×), and the whole gain comes from fewer false alarms; X even drops slightly as the scale grows: the benefit of resolution saturates around 2×, so no 2.5× fine-tune is done. Inference keeps 1.0 + 1.15 + 1.3. Like-for-like comparison (multi-scale TTA, argmax): B11 0.8168 → B14 0.8212, +0.004.

B15: lengthening the 2× fine-tune from 6 to 12 epochs, 0.8201 → 0.8216 (+0.0015), below the adoption threshold set in advance (≥ 0.8221; single-run noise is about ±0.003), while the all-data model would take 2.9 hours more; by the threshold it is judged an "unverified gain". Update 12/08: with the time limit lifted, cost is no longer a reason, and 12 epochs show no sign of getting worse (validation, training images and arrangement error are all slightly better); the default for the 2× stage stays at 6 epochs (the original judgement by the threshold); 12 epochs are used for the final all-data model only if the schedule has slack, and this +0.0015 is not counted as a verified gain. Within the same run, epochs 6 / 8 / 10 give 0.8189 / 0.8187 / 0.8191 (no flip); the second half is almost flat. For the speckle arrangement error see `logs/speckle_decompose_s20ft12.log`.

B16: lengthening training from 80 to 120 epochs, validation 0.7835 → **0.7937 (+0.0102)**, above the threshold set in advance (+0.008): **long training runs from here on use 120 epochs, and even longer ones are tested**. Speckle region (`logs/speckle_decompose_e120.log`):

| Model (ViT-B) | Speckle error rate | Class error | Arrangement error | Validation | Training images |
|---|---|---|---|---|---|
| 30 epochs (B1) | 18.1% | 3.3% | 14.8% | 0.7458 | – |
| 80 epochs (B6) | 14.8% | 2.6% | 12.2% | 0.7835 | 0.851 |
| 120 epochs (B16) | 13.8% | 2.3% | 11.5% | 0.7937 | 0.871 |

- The arrangement error drops another 0.7 percentage points (30 → 80 was 2.6 percentage points); the marginal return is diminishing but has not stopped.
- Training images +0.020, validation +0.010: half of what is additionally learned transfers to unseen images.
- In the low-learning-rate tail, validation is still flat (epochs 88 → 112: 0.7888 → 0.7893, training images 0.864 → 0.871); the gain comes from the longer high-learning-rate phase; the +0.004 at the last point is flip TTA (the intermediate evaluations do not use flip).

**Data-volume diagnostic (12/08): the speckle arrangement error is limited by the number of training steps, not by the amount of data.** The three runs have the same number of iterations (12000, batch 8, ViT-B, fold 4) and differ only in the number of training images (`--subset`, taking every N-th image); `logs/train_vitb_sub800_e120_f4.log`, `logs/train_vitb_sub1600_e60_f4.log`, `logs/speckle_decompose_subset.log`:

| Training data | Validation | Speckle arrangement error | Speckle class error | Training images | Synthetic dust / fog |
|---|---|---|---|---|---|
| 3200 images × 30 epochs (B1) | 0.7458 | 14.8% | 3.3% | 0.789 | −2.7% / −5.4% |
| 1600 images × 60 epochs | 0.7372 | 14.7% | 3.9% | 0.807 | −2.8% / −6.3% |
| 800 images × 120 epochs | 0.7199 | 14.7% | 4.5% | 0.829 | −2.8% / −5.8% |

- The arrangement error is the same in all three (14.7–14.8%): the per-pixel arrangement is a generic, image-independent skill, and how much of it is learned depends on how many steps were trained.
- What the data volume affects is semantics: class error 3.3% → 4.5%, and validation falls by 0.009 / 0.017 for each halving of the data. Extrapolating upwards, doubling the data gives about +0.004, so the data volume is not the main limit either.
- Inferences: (1) measures that amount to more data (flip and rotation augmentation, pseudo-labels) are expected to have no effect on the arrangement error; (2) what should be tested is "learning more in the same number of steps": learning rate, speckle weighting, full-resolution capacity; (3) longer training works but with logarithmically diminishing returns (30 → 80 → 120 epochs: 14.8% → 12.2% → 11.5%).

**Learning rate (12/08, `vitb_lr3_f4`): not the bottleneck.** Decoder learning rate 1e-3 → 3e-3 (ViT-B, 30 epochs): validation 0.7458 → 0.7465, speckle arrangement error 14.8% → 14.7% (`logs/speckle_decompose_lr3.log`); epochs 10 / 20 give 0.6915 / 0.7312 (original setting 0.6977 / 0.7331). The learning speed is insensitive to the decoder learning rate; the assumption that "progress depends on steps × learning rate" does not hold. Not adopted.

**Class pairs and colour contrast of the speckle errors (12/08, `code/analysis/speckle_pairs.py`, `logs/speckle_pairs_b14.log`; B14 model).** For every speckle pixel, the most frequent other class within the 7×7 window is taken as the "opponent", and the mean colour of the two classes within the window is computed from the ground truth (excluding the pixel itself):

| Colour difference between the true class and the opponent (RGB distance, 0–255) | Share of speckle pixels | Model error rate | Share of the model's speckle errors |
|---|---|---|---|
| 0–10 | 6.1% | 30–39% | 16% |
| 10–20 | 7.5% | 24.0% | 14% |
| 20–40 | 14.3% | 18.0% | 20% |
| 40–80 | 23.2% | 12.7% | 23% |
| > 80 | 48.8% | 7.1% | 27% |

- The error rate falls monotonically with colour contrast: the more alike the colours of the two interleaved classes, the more errors. Pixels with a colour difference < 40 are only 28% of the total but account for half of the errors.
- The main confusions: class 1 (tree) ↔ 5 accounts for 24% of the speckle errors (error rate 25% where 1/5 interleave), 1 ↔ 3 for 18% (error rate 10%), and 1 ↔ 7 and 1 ↔ 6 have an error rate of 32%. 0 ↔ 1 (tree and background, 20% of the speckle pixels) is only 5.4%.
- "Assigning the pixel to the class whose mean colour in the window is nearest" (the mean colours come from the ground truth, so this is an oracle) has an error rate of 17.9% on its own, worse than the model's 12.9%; both are wrong at the same time on only 5.2%.

**Correction with a local colour model built from the model's own predictions (no ground truth; `code/analysis/colour_refine.py`, `logs/colour_refine_pl1.log`): no effect.** The mean colour and variance of each class are estimated within a k×k window from the model's probability map, and the colour log-likelihood multiplied by β is added back to the logits (can be iterated). 200 validation images, with parameters selected on one half and results reported on the other: the best setting is the smallest β: speckle error rate 12.8% → 12.7%, score 0.8276 → 0.8273 (no increase); a larger β makes it worse (β = 0.5: 13.5%, 0.8168). In other words the model has already used up the information that local colour can provide; the "complementarity" of the oracle above is merely the errors of two individually noisy classifiers not overlapping completely, not recoverable information. **Ruled out: post-processing based on local colour, such as matting / CRF.**

**Loss weighting of the speckle region (12/08, `vitb_spw3_f4`): the speckle pixel error rate falls, but the score barely moves.** Pixels inside the speckle region get weight ×3 in the cross-entropy (ViT-B, 30 epochs):

| | Validation | Speckle pixel error rate | Arrangement error | Score with only speckle errors kept | Boundary band only | Interior only |
|---|---|---|---|---|---|---|
| B1 (30 epochs) | 0.7458 | 17.7% | 14.8% | 0.8180 | 0.9210 | 0.9560 |
| Speckle weighting ×3 (B18) | 0.7492 | 16.4% | 13.7% | 0.8211 | 0.9202 | 0.9553 |
| Learning rate ×3 (B17) | 0.7465 | 17.5% | 14.7% | 0.8179 | 0.9206 | 0.9560 |
| B6 (80 epochs) | 0.7835 | 14.4% | 12.2% | 0.8427 | 0.9366 | 0.9685 |
| B16 (120 epochs) | 0.7937 | 13.4% | 11.5% | 0.8497 | 0.9416 | 0.9707 |

(`logs/detail_regions_vitb_*.log`, `logs/speckle_decompose_spw3.log`)

- The weighting lowers the speckle pixel error rate by 1.3 percentage points (arrangement error −1.1), about as much as the high-resolution convolutional branch, but the "score with only speckle errors kept" rises by only 0.003: most of the pixels fixed belong to large classes and have little effect on the per-class IoU. With longer training, each reduction of 1 percentage point is worth 0.007.
- **Methodological correction**: the speckle "pixel error rate / arrangement error" is not a reliable proxy for the score. From here on experiments are judged by the "score with only speckle errors kept" and validation, with the arrangement error as a secondary indicator only.
- The gain from longer training is not only in the speckle: 30 → 80 epochs, the scores of the three regions speckle / boundary band / interior each rise (+0.025 / +0.016 / +0.013).
- Conclusion: +0.003 on validation is within the noise and does not count as a verified gain; not adopted on its own.

**Does each mask have its own sub-pixel offset (12/08, `code/analysis/subpixel_offset.py`, `logs/subpixel_offset.log`): no, ruled out.** Assumption: the renderer's temporal anti-aliasing jitters the camera by less than one pixel in every frame; if the labels keep the jitter while the image is the anti-aliased result, one-pixel-wide structures would look random. Check: for each image, on clean boundaries outside the speckle region, "the label changes between adjacent pixels" is cross-correlated with "the colour difference between adjacent pixels" at shifts of −2 to 2, and the peak position is interpolated with a parabola. 388 images: horizontal offset mean +0.001 px, standard deviation 0.012 px; vertical +0.007 px, standard deviation 0.018 px. Masks and images are aligned to within 0.02 px.

**Batch size (12/08, `vitb_b2_f4`): the number of updates is what matters; batch 2 gives +0.020 at the same number of passes over the data and the same compute.** The B1 configuration with only the batch size changed from 8 to 2 (same 30 epochs, number of updates 12000 → 48000; learning rate and schedule unchanged):

| ViT-B, 30 epochs | Number of updates | Time | Validation | Training images | Speckle errors only | Boundary band only | Interior only | Arrangement error |
|---|---|---|---|---|---|---|---|---|
| batch 8 (B1) | 12000 | 44 min | 0.7458 | 0.789 | 0.8180 | 0.9210 | 0.9560 | 14.8% |
| batch 2 (B19) | 48000 | 50 min | **0.7659** | 0.815 | 0.8295 | 0.9308 | 0.9642 | 13.6% |
| Reference: batch 8, 80 epochs (B6) | 32000 | 127 min | 0.7835 | 0.851 | 0.8427 | 0.9366 | 0.9685 | 12.2% |

(`logs/train_vitb_b2_f4.log`, `logs/detail_regions_vitb_b2_f4.log`, `logs/speckle_decompose_b2.log`)

- All three regions improve together, and training images and validation rise together (gap 0.043 → 0.049): this is faster fitting, not a regularisation effect.
- Consistent with the earlier results: the arrangement error is not affected by the amount of data (at the same number of updates), and learning rate ×3 has no effect (the number of updates is unchanged). "Amount of training" means the **number of updates**.
- At the same number of updates batch 8 is still better (48000 updates = 120 epochs of batch 8: 0.7937), so the gradient quality of each update also plays a part; but in terms of compute, batch 2 reaches in 50 minutes the level of batch 8 at about 55 epochs (about 85 minutes).
- B14c of 12/07 (2× fine-tune for 6 epochs, batch 4 vs batch 8: 0.8152 vs 0.8150) showed no difference because that was a short fine-tune at a low learning rate, not training from scratch.
- **batch 1 (B20, `vitb_b1_f4`, 96000 updates, 58 min): 0.7684**, only 0.0025 more than batch 2 (within noise), with 16% more time; the scores keeping only speckle / boundary-band / interior errors are 0.8325 / 0.9345 / 0.9680 (`logs/detail_regions_vitb_b1_f4.log`). The benefit of more updates saturates after batch 2: **batch 2 is adopted**; "smaller crops, more updates" is not tested further.
- **Under long training the gain is still there but smaller (B21, `vitb_b2_e80_f4`, 131 min): 0.7965**, 0.013 more than batch 8 × 80 epochs (B6, 0.7835, 127 min), and 0.003 more than batch 8 × 120 epochs (B16, 0.7937, 176 min) with 45 minutes less time.

| ViT-B | Time | Validation | Training images | Speckle errors only | Boundary band only | Interior only | Arrangement error |
|---|---|---|---|---|---|---|---|
| batch 8 × 80 epochs (B6) | 127 min | 0.7835 | 0.851 | 0.8427 | 0.9366 | 0.9685 | 12.2% |
| batch 8 × 120 epochs (B16) | 176 min | 0.7937 | 0.871 | 0.8497 | 0.9416 | 0.9707 | 11.5% |
| batch 2 × 80 epochs (B21) | 131 min | **0.7965** | 0.873 | 0.8509 | 0.9423 | 0.9721 | 11.3% |

(`logs/detail_regions_vitb_b2_e80.log`, `logs/speckle_decompose_b2_e80.log`)

- batch 2 × 80 epochs and batch 8 × 120 epochs land at almost the same point (training images 0.873 vs 0.871, validation 0.7965 vs 0.7937, the three region scores each differ by only 0.001). So far the six ViT-B settings (B1, B19, B20, B6, B16, B21) all lie on the same line: for every 0.01 rise on training images, validation rises by about 0.006. batch 2 reaches the same point on the line in less time; it does not move to a different line.
- The gap between training images and validation widens with the amount of training (30 epochs 0.043 → 0.076). Extrapolating along this line, ViT-B would need training images above 1.0 before validation reaches 0.90: **longer training alone cannot get there**; it takes approaches that change the line (backbone size, resolution, architecture, data augmentation).
- The low-learning-rate tail flattens in the same way (epoch 56 → 72: 0.7900 → 0.7923).
- ViT-B's B21 (0.7965, 131 min) is already close to ViT-L's B9 (batch 8 × 80 epochs, 0.7988, 275 min).
- Decision: from now on all training from scratch uses batch 2 × 80 epochs; batch 2 × 120 epochs is to be tested after the architecture screening (expected gain smaller than batch 8's +0.010).

**Architecture screening on the batch 2 baseline (afternoon of 12/08; baseline B19: validation 0.7659, training images 0.815, 50 min).** Each result is judged on both validation and its position relative to the "training images vs validation" line (B19 is +0.0045 above the line).

| ViT-B, batch 2, 30 epochs | Time | Validation | Training images | Relative to the line | Speckle errors only | Boundary band only | Interior only | Arrangement error |
|---|---|---|---|---|---|---|---|---|
| Baseline (B19) | 50 min | 0.7659 | 0.815 | +0.005 | 0.8295 | 0.9308 | 0.9642 | 13.6% |
| + ConvNeXt branch 2× (B23) | 102 min | 0.7774 | 0.844 | −0.001 | 0.8396 | 0.9364 | 0.9642 | 12.3% |
| + deeper full-resolution path, 6 blocks (B24) | 103 min | 0.7692 | 0.820 | +0.005 | 0.8324 | 0.9315 | 0.9638 | 13.0% |

- B23: validation +0.0115, with the gain in the speckle region and the boundary band and the interior unchanged; training images +0.029, on the line (fitting is faster, the generalisation gap does not shrink). The time is 2 times the baseline: in the same 102 minutes the baseline could train about 62 epochs, validation about 0.79 (B21 at epoch 56 / 64 without flip 0.7900 / 0.7917), higher than B23. **In terms of compute, the convolutional branch is worse than training the baseline longer**; whether it is worth using depends on whether higher-resolution convolutional features (the next item, stride-1, 3×) give a larger improvement in the speckle region, and on whether the gain is still there under long training. Provisional: not put into the main line; kept as a candidate design for the second member of an ensemble (different from the main-line model, slightly higher score).
- B24: validation +0.0033 (threshold +0.006), 2 times the time, the three region scores each only 0.000–0.003 higher. **Not passed, not adopted.** Training the full-resolution path jointly from scratch and deepening it did not clearly improve the speckle region either; consistent with the 12/07 results of attaching a refinement head afterwards (B12, +0.000) and of a dedicated full-resolution network trained across images (no gain): the limit is not the depth of the full-resolution path.

**ViT-L switched to batch 2 (12/08, B25, verification of the first stage of the main line): validation 0.7988 → 0.8152 (+0.0164), passed (threshold +0.006).**

| ViT-L, 1×, 80 epochs | Time | Validation | Training images | Gap | Speckle errors only | Boundary band only | Interior only | Speckle pixel error rate | Class error | Arrangement error |
|---|---|---|---|---|---|---|---|---|---|---|
| batch 8 (B9) | 275 min | 0.7988 | 0.853 | 0.054 | 0.8492 | 0.9439 | 0.9757 | 14.2% | 2.3% | 11.8% |
| batch 2 (B25) | 298 min | 0.8152 | 0.874 | 0.059 | 0.8609 | 0.9487 | 0.9789 | 12.9% | 2.1% | 10.8% |

- The gain is larger than for the same change on ViT-B (ViT-B: 0.7835 → 0.7965, +0.013), with only 8% more time. All three regions improve, the speckle region the most (+0.012).
- Training images +0.021, validation +0.016, ratio 0.78, higher than the 0.6 of the fitting changes on ViT-B: at batch 8 × 80 epochs ViT-L was underfitting to a greater degree than ViT-B.
- Lead at the same epoch (without flip): at epoch 8 / 16 / 24 / 32 / 40 / 48 / 56 / 64 / 72 it is +0.027 / +0.021 / +0.018 / +0.017 / +0.015 / +0.015 / +0.016 / +0.016 / +0.017, with no further narrowing in the second half.
- A single model with 1× input only already reaches 0.8152, close to B11 of 12/06 (ViT-L + 1.5× fine-tune + multi-scale TTA + min-area rule, 0.8177). How much the later 1.5× / 2× / pseudo-label stages can still add has to wait for the LB of the all-data model and the results of rerunning the later stages on fold 4.
- Decision: the first stage of the main-line all-data model adopts batch 2 (`vitl_b2_e80_all`, already queued). Records: `logs/detail_regions_vitl_b2_e80.log`, `logs/detail_regions_vitl_e80.log`, `logs/speckle_decompose_vitl_b2_e80.log`.

**Is the batch 2 gain still there after the 1.5× fine-tune (12/08, B26): yes.** Starting from B25, the same 1.5× fine-tune as B11 is applied (12 epochs, batch 8): validation 0.8139 → **0.8297** (+0.0158), almost the same as the gap at the first stage (+0.0164).

| ViT-L + 1.5× fine-tune | Validation | Training images | Speckle errors only | Boundary band only | Interior only | Speckle pixel error rate | Arrangement error |
|---|---|---|---|---|---|---|---|
| First stage batch 8 (B11) | 0.8139 | 0.855 | – | – | – | 13.3% | 11.3% |
| First stage batch 2 (B26) | 0.8297 | 0.873 | 0.8705 | 0.9544 | 0.9822 | 12.0% | 10.4% |

- Lead at the same epoch (without flip): at epoch 4 / 8 it is +0.015 / +0.015.
- This is the number for a single model, without multi-scale TTA and expected-IoU decoding, and it is already higher than the final value of the S8 pipeline on fold 4 (about 0.821).
- Records: `logs/detail_regions_vitl_b2_s15ft.log`, `logs/speckle_decompose_vitl_b2_s15ft.log`.

**Should the 1.5× fine-tune stage also switch to batch 2 (12/08, B27): no.** The batch 2 version gives 0.8299, the batch 8 version (B26) 0.8297, a difference of +0.0002 (threshold +0.003); training images 0.872 vs 0.873. What the first stage lacks is the number of updates; the fine-tune stage does not lack it. The 1.5× stage of the all-data model stays at batch 8.

**Multi-scale TTA and expected-IoU decoding on the new model (12/09, the fold 4 model of B26; `logs/infer_vitl_b2_s15ft_ms_f4.log`, `logs/postprocess_eiou_vitl_b2_s15ft_ms_f4.log`).**

| Decoding of B26 (ViT-L batch 2 + 1.5× fine-tune) | Validation | X | FA | Miss |
|---|---|---|---|---|
| Flip TTA, argmax | 0.8297 | 0.775 | 0.025 | 0.058 |
| + multi-scale TTA (1.0 / 1.15 / 1.3) | 0.8329 | 0.777 | 0.020 | 0.059 |
| + expected-IoU decoding, the gate used for S8 (`runs/vitl_pl1_ms_f4/eiou_gate.json`) | 0.8352 | 0.780 | 0.017 | 0.059 |
| + expected-IoU decoding, gate re-tuned on this model (2-fold CV) | 0.8359 | 0.779 | 0.013 | 0.062 |

- The S8 gate is still effective when applied to the new model (+0.0023); the re-tuned gate adds only 0.0007, within noise. S9 / S10 keep the S8 gate (it has already been used on the LB).
- Comparison at the same stage: B11 + multi-scale TTA + min-area rule is 0.8177, the new model is 0.8352 (+0.0175).

**Is validation overestimated because it sits right next to training frames (12/08, B22, `code/analysis/contig_val.py`, `logs/contig_val.log`): no.** B22 changes validation to the last 200 consecutive images of each weather segment, so that validation frames are 1–200 frames away from the nearest training frame (1–10 frames in the original split).

- 160 images belong to the validation set of both splits. On these 160 images, B1 (training frames within 20 frames) scores 0.7239 and B22 (training frames 81–200 frames away) scores 0.7243, a difference of +0.0004 (standard error 0.0026).
- By position within the 200-image segment (groups of 20 images): 0.679 / 0.699 / 0.736 / 0.734 / 0.692 / 0.717 / 0.808 / 0.740 / 0.724 / 0.756, with no downward trend with distance.
- B22's overall 0.7286 is lower than B1's 0.7458 because these 800 images are harder in themselves, not because they are far from the training frames.
- Conclusion: the original block-based validation is not overestimated because of adjacent frames and stays in use; consistent with the 12/07 result for 1–10 frames within a block. The gap between validation and LB (about 0.035) is not caused by this.

**Where the gap between training images and validation lies (12/08, `code/analysis/class_gap.py`, `logs/class_gap_vitb_b2_e80.log`, `logs/detail_regions_vitb_b2_e80_trainview.log`, `logs/speckle_decompose_b2_e80_trainview.log`).** The same model (B21) predicts 160 images seen in training (`infer.py --train-view`) and the 800 validation images, and the score loss (1 − score) is split into three mutually exclusive kinds of error:

| B21 | Training images | Validation | Gap |
|---|---|---|---|
| Score | 0.8758 | 0.7965 | 0.0793 |
| false alarm (class absent but predicted) | 0.0000 | 0.0098 | +0.0098 |
| miss (class present but no overlap at all) | 0.0230 | 0.0552 | +0.0321 |
| Some overlap but IoU < 1 | 0.1011 | 0.1385 | +0.0373 |
| Speckle-region pixel error rate | 10.2% | 13.3% | |
| of which class error / arrangement error | 0.4% / 10.1% | 2.4% / 11.3% | |
| Boundary-band pixel error rate | 2.5% | 6.0% | |
| Interior pixel error rate | 0.0% | 2.1% | |
| Score keeping only speckle / boundary-band / interior errors | 0.8959 / 0.9762 / 0.9981 | 0.8509 / 0.9423 / 0.9721 | |

By ground-truth region size (only cells where the class is present; loss: training images / validation): < 50 px 0.028 / 0.038; 50–200 px 0.019 / 0.028; 200–1000 px 0.023 / 0.036; 1000–5000 px 0.022 / 0.039; 5000–20000 px 0.018 / 0.030; > 20000 px 0.015 / 0.024.

- **Two different problems.** (1) Underfitting: the images seen in training still lose 0.124, almost all of it in the arrangement error of the speckle region (10.1%, about the same as validation's 11.3%) and in very small objects (< 200 px lose 0.047); the interior error is 0 and false alarm is 0. The arrangement of the speckle is not learned even on the training images, so this is not "memorised but does not generalise". (2) Generalisation gap 0.079: false alarm, miss, boundary band, interior and the class error of the speckle region are all recognition errors of the kind "which class is this patch", and they are 0 or close to 0 on the training images.
- The generalisation gap is spread evenly over the 16 classes and over all sizes; there is no single class or single size to target.
- This explains the positions of the earlier approaches on the "training images vs validation" plot (the ViT-B line: validation ≈ 0.7458 + 0.6 × (training images − 0.789)): the approaches that only increase fitting (longer training, batch 2, learning rate, speckle weighting, OHEM) all fall on the line (±0.005); ViT-L is +0.015 above the line, ViT input 1.5× +0.008 to +0.015, ViT-L + 1.5× +0.029, ViT-L + 2× +0.033; random scaling (B13) +0.018 (training images 0.816, validation 0.7799: fitting is slower but the gap shrinks from 0.068 to 0.036); the ConvNeXt branch (B4) −0.007 (fitting is faster but the gap grows).
- Impact on experiment design: the 30-epoch screening is biased towards approaches that "fit faster"; each result is judged on both validation and its position relative to the line, and approaches that narrow the gap (data augmentation) only show their net effect under long training.

`train.py --compile` (added 12/07, off by default): compiles the training forward and backward passes with torch.compile. With the same weights and the same batch of data, the relative difference of the logits before and after compiling is 6.5e-4, the relative difference of the gradients 1.7e-3, and the cosine of the gradient directions 0.999999, within the rounding range of bf16; for speed see the table below. Limitation: 2.0×, batch 4 with `--compile` runs out of memory at the first backward step (31.2 GB; it runs without compiling), and the speed test only measured 1.0× and 1.5× at batch 8 and did not cover this combination. The 2× experiments therefore all run without `--compile`.

**Measurement of the training performance settings (12/07, `scripts/bench_train_speed.py`, `logs/bench_train_speed.log`; measured with the GPU idle, ViT-L, batch 8, GPU compute only).** Each variant changes one item only:

| Variant | 1× input s/it | Relative speed | 1.5× input s/it | Relative speed | Peak memory |
|---|---|---|---|---|---|
| Current settings (channels_last, TF32, cuDNN benchmark, bf16, gradient checkpointing, SDPA) | 0.499 | 1.00 | 1.178 | 1.00 | 18.1 / 20.2 GB |
| fused AdamW | 0.493 | 1.01 | 1.175 | 1.00 | same |
| gradient checkpointing off | out of memory | – | out of memory | – | > 31 GB |
| channels_last off | 0.555 | 0.90 | – | – | 18.9 GB |
| TF32 off | 0.501 | 1.00 | – | – | same |
| cuDNN benchmark off | 0.501 | 1.00 | – | – | same |
| SDPA off (timm's hand-written attention) | 1.142 | 0.44 | – | – | same |
| torch.compile | 0.426 | 1.17 | 0.928 | 1.27 | 17.8 / 19.7 GB; first-step compilation 44–52 seconds |

Data loading (including augmentation): with 8 / 12 / 16 workers it is 418 / 271 / 234 img/s, far above the GPU's 16 img/s, so it is not the bottleneck. Time breakdown: backward 66–71%, forward 26%, loss 2–4%, optimiser 1–3%, EMA ≤ 1%. Conclusion: everything that should be on in the current settings is on (SDPA 2.3 times, channels_last 1.1 times); gradient checkpointing cannot be turned off; fused AdamW, TF32 and cuDNN benchmark make no measurable difference; the only thing left to gain is the 17–27% of torch.compile, which is not yet used in the production training runs.


**Memorisation test (`logs/train_vitb_refine4_overfit64.log`).** The same refinement head, with only 64 training images and no augmentation at all (`--subset 64 --no-aug`), trained for 80 epochs (each image seen 80 times):

| Epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 |
|---|---|---|---|---|---|---|---|---|
| Score on these 64 images | 0.845 | 0.851 | 0.854 | 0.859 | 0.865 | 0.870 | 0.875 | 0.878 |
| Validation (without flip) | 0.7930 | 0.7925 | 0.7920 | 0.7912 | 0.7907 | 0.7897 | 0.7881 | 0.7920 (with flip) |

Even with no augmentation and only 64 images, the refinement head memorises the speckle very slowly (only +0.033 after 80 passes), and validation goes down. To the model the speckle is close to noise: a little of it can be memorised by brute force, but there is no regularity that generalises.

**Expected-IoU decoding (`code/analysis/expected_iou_decode.py`, `logs/expected_iou_decode_b11.log`).** The competition score is a per-image, per-class IoU, so taking the maximum probability is not necessarily optimal; instead the expected IoU of each class is maximised (a pixel is included when its probability p is above J/(1+J), where J is the current expected IoU of that class). B11 + multi-scale TTA, 800 images; whether a class is kept is always decided by a gate tuned with 2-fold CV:

| Decoding | No gate | With gate (2-fold CV) |
|---|---|---|
| Maximum probability (current) | 0.8168 (FA 0.021) | 0.8177 |
| Expected IoU, one class per pixel | 0.7199 (FA 0.391) | 0.8196 |
| Expected IoU, each class thresholded independently (masks may overlap, for study only) | 0.7569 (FA 0.259) | 0.8202 |

Repeated on P1 (the model after pseudo-label fine-tuning, `logs/expected_iou_decode_pl1.log`, 12/07), the conclusion is the same: maximum probability 0.8191 → expected IoU (one class per pixel, whether a class is kept decided by its argmax area) 0.8209, overlapping version 0.8211, again only 0.002 more.

Only 0.002 more. The model is trained with the Lovász loss, so its output is already close to IoU-optimal; without a gate, classes that are not present get predicted as well. Temperature 1.5 gives the same result. This number is an approximation (the removed classes are simply left empty) and is not yet implemented in `infer.py`.

**Production implementation of expected-IoU decoding (12/07, `decode_expected_iou` in `code/postprocess.py`, `infer.py --eiou-gate`).** The numbers above are approximations; the production version makes every pixel belong to exactly one class (matching the submission format, in which the CSV is produced from a single mask), and replaces the min-area rule with "a class may be predicted only if its argmax area ≥ the gate"; the pixels of a blocked class are assigned to the other classes directly by the decoding. The gate is determined by 2-fold CV (`logs/eiou_gate_vitl_pl1_ms_f4.log`):

| P1 + multi-scale TTA, 800 validation images | Score | X | FA |
|---|---|---|---|
| argmax | 0.8191 | 0.755 | 0.010 |
| argmax + min-area rule (2-fold CV) | 0.8189 | 0.754 | 0.010 |
| Expected-IoU decoding, no gate | 0.7358 | 0.760 | 0.329 |
| Expected-IoU decoding + gate (2-fold CV) | **0.8214** | 0.757 | 0.007 |
| Same as above, gate tuned on all 800 images, `infer.py` end to end (`logs/infer_vitl_pl1_ms_eiou_f4.log`) | 0.8215 | 0.757 | 0.008 |

+0.0025, gate `[0, 0, 3, 3, 6, 3, 3, 12, 3, 3, 3, 3, 6, 3, 3, 3]` (`runs/vitl_pl1_ms_f4/eiou_gate.json`).

**Can the speckle labels be determined from the local image (12/07, `code/analysis/speckle_oracle.py`, `logs/speckle_oracle_pl1.log`).** 40 validation images; for each one a classifier (gradient boosting) is trained on half of its own speckle pixels (one colour of a 16 px checkerboard) paired with the true labels, and tested on the other half. This is an oracle, not a method: it directly sees the true labels of the same image, and it is told the true local class proportions (the share of each class within a 15×15 window, excluding the pixel itself).

| Information available to the classifier | Speckle pixel accuracy |
|---|---|
| Most frequent class in the image's speckle region | 34.5% |
| True local class proportions | 63.4% |
| True local class proportions + RGB of the pixel | 84.1% |
| True local class proportions + 7×7 RGB window | 87.2% |
| Prediction of the network (P1 + multi-scale TTA) | 87.6% |
| Network probabilities, recalibrated on the same image with the true labels | 88.4% |
| Network probabilities + 7×7 RGB window, same as above | 89.5% |

Even when the true class proportions are known and the classifier is trained on the true labels of the same image, the local image can only classify 87% of the speckle pixels correctly, the same as the network; enlarging the window from 1×1 to 7×7 adds only 3 percentage points. Recalibrating the network's output on the same image with the true labels also only reaches 89.5%. This supports the explanation that "the image itself is not sufficient to determine these pixels". Limitation: the classifier is boosted trees, with less capacity than a CNN, so this is supporting evidence, not a strict upper bound. (The settings of the first run diverged numerically and that result was discarded; it was rerun with small trees.)

**Do the speckle labels carry a screen-coordinate dither pattern (12/07, `code/analysis/speckle_pattern.py`, `logs/speckle_pattern.log`).** Unreal's masked materials can use screen-coordinate dithering to make soft edges; if the labels carried such a pattern, the class of a speckle pixel would depend on the pixel coordinates, which the model (with flip augmentation) cannot use. Speckle regions of 200 training masks: the fraction of pixel pairs with the same label decreases monotonically with distance (horizontal 1 / 2 / 3 / 4 px: 0.706 / 0.588 / 0.542 / 0.526, about 0.5 beyond 6 px), with no periodic peaks; the share of the dominant class at each phase (y mod k, x mod k) is almost identical (k = 2: maximum difference per image 0.005; pooled 0.337–0.338). **No dither pattern**; the speckle consists of real leaf shapes 1–2 px wide, with a correlation length of about 1.5 px.

**Image contrast and speckle error rate (400 images).** Inside the speckle region, pixels whose local image contrast (mean grey-level difference to the four neighbours) is < 4 have an error rate of 36.5%, those at 12–40 have 12–13%, and those at 40–60 have 8.2%. The blurrier the image, the more likely an error, but 12% remains even where the contrast is normal.

**Literature.** Boundary-refinement methods (SegFix, PointRend, Active Boundary Loss, MagNet) give gains on Cityscapes on the order of 0.3 to a few percentage points, and the literature notes that they cannot recover small objects that have been merged into large regions; we found no method that halves this kind of per-pixel speckle error.

### Re-investigation of the speckle-region bottleneck (evening of 12/07; re-examining the "irreducible error" claim)

The speckle-region error was previously described as "close to noise, cannot be corrected". The four groups of checks below show that this claim does not hold: the labels are not noise, and the model can represent them; what is established is that "the current approach does not learn a rule that generalises", and where the ceiling lies is still unknown.

**(1) Neighbouring frames and temporal information** (`code/analysis/temporal_overlap.py`, `temporal_presence.py`, `presence_oracle.py`; `logs/temporal_overlap.log`, `logs/temporal_presence.log`, `logs/presence_oracle_pl1.log`)

| Check | Result |
|---|---|
| Can neighbouring frames be registered (SIFT + RANSAC homography, 120 pairs) | 1 frame apart: 35% can be registered (median displacement 156 px, image width 800); 2 frames apart 9%; 5 frames apart 0%. test, 1 frame apart: 31%. |
| Class level: do neighbouring frames contain the same classes | Yes. When a class is present, 98.8% of the time it is also present in the frame before or after; when it is in neither, it appears only 4.3% of the time. 91% of targets smaller than 50 px appear in a neighbouring frame, and 27% are larger than 1000 px in a neighbouring frame. |
| Pixel level: after registration (homography + optical flow), the fraction of the neighbouring frame's **ground-truth labels** that equal this frame's | interior 0.905, boundary band 0.772, **speckle 0.568** (label 4 px away in the same image 0.549; 7×7 majority class 0.701; network 0.87). Even knowing the neighbouring frame's ground truth does not tell us the arrangement of the speckle in this frame. |
| Upper bound of class presence information: expected-IoU decoding allowed to use only the classes present in the ground truth (oracle) | 0.8215 → **0.8262** (+0.005). Using the neighbouring frames' predictions to decide presence: 0.8211 (no gain). |

Conclusion: neighbouring frames do capture the same objects, but the per-pixel arrangement of the speckle is completely different as soon as the viewpoint changes, so temporal information cannot fill it in; the information "is the class present or not" is worth only +0.005 even when it is entirely correct.

**(2) Per-layer features, before and after fusion** (`code/analysis/layer_probe.py`, `logs/layer_probe_b11.log`; B11 frozen, probes trained on the pixels of 240 validation images and tested on another 120, speckle / boundary band / interior accuracy of the MLP probe)

| Feature | Speckle | Boundary band | Interior |
|---|---|---|---|
| Pixel RGB / 7×7 RGB | 0.494 / 0.550 | 0.509 / 0.553 | 0.683 / 0.726 |
| Image convolutional pyramid s1 / s2 / s4 / s8 (each separately) | 0.559 / 0.522 / 0.500 / 0.464 | 0.528 / 0.580 / 0.614 / 0.606 | 0.693 / 0.732 / 0.756 / 0.744 |
| ViT feature v | 0.605 | 0.887 | 0.984 |
| Input to d8 (v + s8) → d8 | 0.620 → 0.632 | 0.894 → 0.908 | 0.983 → 0.984 |
| Input to d4 (d8 + s4) → d4 | 0.677 → 0.671 | 0.916 → 0.920 | 0.983 → 0.981 |
| Input to d2 (d4 + s2) → d2 | 0.753 → 0.748 | 0.927 → 0.930 | 0.981 → 0.979 |
| **Input to d1 (d2 + s1) → d1** | **0.869 → 0.875** | 0.943 → 0.945 | 0.980 → 0.977 |
| d1 + s1 + 7×7 RGB | 0.874 | 0.945 | 0.979 |
| The model itself | 0.873 | 0.945 | 0.980 |

Conclusion: the ViT and the features at stride 2 and above know "which classes are here" (speckle 0.60–0.75, close to the 0.70 of the 7×7 majority class); the per-pixel arrangement is brought in almost entirely at the last step by the stride-1 branch s1 (2 convolution layers, 32 channels). Fusion loses no information (output ≥ input; concatenating the raw input back onto d1 is no higher either). Limitation: the probe sees only a single pixel position.

**(3) End-to-end small-sample overfitting of the full model** (`code/analysis/overfit_e2e.py`; initialised from B11, all parameters trainable, no augmentation, no drop-path)

| Setting | Speckle error rate on memorised images | Score on memorised images | Speckle error rate on unseen images |
|---|---|---|---|
| 16 images, 150 passes, original loss and learning rate (`logs/overfit_e2e_n16.log`) | 11.1% → 6.0% | 0.874 → 0.953 | 13.9% → 15.3% |
| 4 images, 750 passes, cross-entropy, lr 1e-3 (`logs/overfit_e2e_n4_ce.log`) | 11.0% → **0.8%** | 0.837 → 0.984 | 8.2% → 18.6% |

Conclusion: the model **can represent** per-pixel-correct speckle (0.8%), so the architecture does not lack expressive capacity; but it takes several hundred passes to memorise it (the interior region is at 0 from the start), and the more it memorises, the worse the unseen images get.

**(4) Are the labels noise, and is there signal in the image** (`code/analysis/speckle_image_info.py`, `speckle_decompose.py`, `detail_specialist.py`; `logs/speckle_image_info.log`, `logs/speckle_decompose*.log`, `logs/pair_prob_*.log`, `logs/detail_specialist_b12w64.log`)

| Check | Result |
|---|---|
| Is there a registration offset between image and mask | No: the correlation between image gradient and label change is highest at shift 0 (0.495) and symmetric at ±1 px (0.180 / 0.179). |
| Is the image upsampled from a low resolution | No: the error of downsampling 2× and upsampling back is 5.4 grey levels over the whole image and 13.2 in the speckle region. |
| Can the colour difference between two adjacent pixels in the speckle region tell whether their labels differ | AUC 0.813 (mean colour difference 121 when the labels differ, 36 when they are the same). The image carries a considerable local signal. |
| **Nearly static neighbouring frames** (1000 / 1001 / 1002, camera displacement 0.3–0.45 px) | 14.8% / 20.7% of the speckle labels differ between the two frames; for speckle pixels whose colour barely changed (difference ≤ 6 in all three channels), only **2.3% / 4.1%** of the labels differ, and 94% of the label changes occur at pixels whose colour changed. When the colour does not change the label does not change either, so **the labels are not random noise**; at the same time a displacement of 0.3 px flips 15–20% of the speckle labels. Limitation (added 12/08): the "2–4%" was measured only on the 36–48% of pixels whose colour did not change, which are the easy pixels to begin with; how accurately the pixels whose colour changed can be predicted was not measured, so this is **not** a learnable lower bound. |
| Same-scene test: a small full-resolution network (12 residual blocks, input RGB + B11's probabilities) trained on frame 1001 only, tested on 1002 / 1000 | 1002: B11 8.9% → **5.4%** (copying the mask of 1001: 14.7%); 1000: 8.8% → 6.4% (copying: 20.7%). On the training frame itself 0.6–1.9%. |
| Same as above, tested on same-scene frames with more camera motion, 1003 / 1005 / 1010 | 14.9% → 16.0%, 10.4% → 11.1%, 15.9% → 24.8%: **no improvement**. The same-scene gain holds only within sub-pixel displacement; it is memorising pixel patterns, not learning a scene-level rule. |
| Across images: the same full-resolution network trained on 600 validation images (8000 iterations, about 8 passes), tested on another 200 | training images 14.6% → 15.1%, held-out images 14.0% → 14.4%: **no improvement even on the training images**. |
| Is the speckle error rate fixed (validation of each model; errors split into "class not within the 7×7 neighbourhood" and "class present, wrong position") | No. Arrangement error: B1 14.8% → B6 (80 epochs) 12.2% → B9 (ViT-L 80 epochs) 11.8% → B11 (1.5×) 11.3% → B14 (2×) 11.0%; class error 3.3% → 1.9%. |
| At the same 30 epochs, which change reduces the arrangement error | B1 14.8%; ViT input 1.5× (B2) 14.3%; **high-resolution ConvNeXt branch (B4) 13.6%**; OHEM 14.6%. |

**Ruled out**: the labels are random noise; the labels carry a dither pattern; image and mask are misaligned; the image is upsampled from a low resolution; the model cannot represent it; fusion loses information; temporal information (pixel level); class presence information (upper bound +0.005); the test content is harder.

**Earlier claims that were overturned**: "the speckle error has not moved" is wrong, the arrangement error fell from 14.8% to 11.0%; "the image itself is not sufficient to determine the label" is also wrong, the labels are 96–98% identical when the image does not change. The earlier oracle (gradient boosting, 7×7) and the refinement head (frozen body, 3 epochs) were both weak evidence.

**Not yet verified**: (a) whether the gains from the high-resolution convolutional branch and from long training add up (B4 ran only 30 epochs and only with ViT-B) - now queued as `vitb_cnn_e80_f4`, for a direct comparison with B6; (b) still longer training (30 → 80 epochs lowered the arrangement error by 2.6 percentage points; beyond 80 was not tested); (c) deepening the full-resolution path end-to-end from scratch (rather than attaching a refinement head afterwards); (d) where the learnable lower bound lies: not measured, we only know it is below the current 11% (the models are still improving).


Inference and ensembles of B6 and B7 (fold 4; `logs/infer_e80_ms_f4.log`, `logs/infer_ens5_f4.log`, `logs/infer_ens6_f4.log`):

| Combination | Validation comp | X | FA | + min-area rule (2-fold CV) |
|---|---|---|---|---|
| B6 single model, ViT scales 1.0 + 1.25 + 1.5 | 0.7889 | 0.721 | 0.030 | – |
| B6 ×3 + B3 ×1.5 + B2 + B4, ViT scales 1.0 + 1.25 + 1.5 | **0.7915** | 0.721 | 0.021 | 0.7915 (FA 0.017) |
| B7 single model, ViT scale factors 1.0 + 1.15 + 1.3 (i.e. 1.5× / 1.73× / 1.95×) | 0.7919 | 0.722 | 0.024 | – |
| **B6 + B7 (each with its own multi-scale TTA)** | **0.7984** | 0.731 | 0.023 | **0.7991** (FA 0.016) |
| B9 single model (ViT-L 80 epochs), ViT scales 1.0 + 1.25 + 1.5 (`logs/infer_vitl_e80_ms_f4.log`) | **0.8061** | 0.741 | 0.022 | – |
| B9 + B7 + B6 (each with its own multi-scale TTA, equal-weight; `logs/infer_ens7_f4.log`) | 0.8057 | 0.740 | 0.020 | 0.8062 (FA 0.013) |
| B10 single model (ViT-B 80 epochs + 1.5× fine-tune), ViT scale factors 1.0 + 1.15 + 1.3 (`logs/infer_vitb_e80_s15ft_ms_f4.log`) | 0.7989 | 0.735 | 0.031 | – |
| **B9 + B10 (each with its own multi-scale TTA; `logs/infer_ens8_f4.log`)** | **0.8090** | 0.745 | 0.021 | **0.8091** (FA 0.016) |
| **B11 single model (ViT-L 80 epochs + 1.5× fine-tune), ViT scale factors 1.0 + 1.15 + 1.3 (`logs/infer_vitl_e80_s15ft_ms_f4.log`)** | **0.8168** | 0.756 | 0.021 | **0.8177** (FA 0.014) |
| B11 + B10 (each with its own multi-scale TTA; `logs/infer_ens9_f4.log`) | 0.8150 | 0.753 | 0.020 | 0.8153 (FA 0.016) |
| B11 ×2 + B9 + B10 (each with its own multi-scale TTA; `logs/infer_ens10_f4.log`) | 0.8163 | 0.754 | 0.018 | 0.8170 (FA 0.013) |

B9 as a single model with multi-scale TTA (0.8061) is already as high as the three-model ensemble (0.8057): adding the weaker models (B6 0.789, B7 0.792) with equal weight does not help. Later ensembles include only models of similar strength.

B9 + B10 confirms this: with two models of similar strength (0.806, 0.799) and different backbones, the ensemble is 0.003 above the stronger one. Multi-scale TTA adds only 0.0015 for B10 (+0.005 for B7); a model already trained at 1.5× benefits less from further upscaling.

B11 with multi-scale TTA and the min-area rule is the current best (0.8177). Adding B10 (0.799) or B9 (0.806) lowers it slightly in both cases (0.8153, 0.8170): when a member is weaker than the strongest model by 0.01 or more, the ensemble does not help.

**A larger backbone, ViT-H+/16 (DINOv3, 840M parameters): out of memory.** The smoke test at 12/06 21:54 (`logs/smoke_vith.log`, batch 8, 1× input, gradient checkpointing) ran out of memory on the 32 GB GPU (ViT-L with the same settings uses 22 GB). Running it would require lowering the batch size to 4 and re-tuning the settings, an estimated 18 hours or more for 80 epochs, and the 1.5× fine-tune stage could run out of memory again; the expected gain (ViT-B → ViT-L was +0.015) does not justify this cost, so it is not done.

### Kaggle submission record

| # | Time | File | Commit | Model | Local validation | Public LB |
|---|---|---|---|---|---|---|
| S1 | 12/06 00:15 | `submissions/sub01_vitb_f4.csv` | f7b2eb6 | B1 (ViT-B, fold 4 model) + flip TTA + min-area rule | 0.749 | **0.7097** |
| S2 (generated, **not submitted**) | generated 12/06 04:49 | `submissions/sub02_ens4_ms.csv` | f7feb3c | B3 ×2 + B2 + B4 + B1 (all fold 4 models), flip + ViT multi-scale TTA (1.0 / 1.25 / 1.5) + min-area rule | 0.778 | – |
| S3 (generated, **not submitted**) | generated 12/06 09:02 | `submissions/sub03_e80_vitl15.csv` | eba6133 | B6 (ViT-B 80 epochs) + B7 (ViT-L, 1.5× fine-tune), both fold 4 models; flip + each model's own multi-scale TTA + min-area rule | 0.799 | – |
| S4 | 12/06 17:34 | `submissions/sub04_vitl_e80_s15ft.csv` | a3fe5de | B11 (ViT-L 80 epochs + 1.5× fine-tune, fold 4 model), single model; flip + multi-scale TTA (1.0 / 1.15 / 1.3) + min-area rule | 0.8177 | **0.78181** (1st place at the time of submission; 2nd place 0.75565) |
| S5 | 12/06 21:16 | `submissions/sub05_vitl_pl1.csv` | 741b829 | P1: B11 fine-tuned for a further 6 epochs with pseudo-labels (800 validation images + 1000 test images, pixels with confidence ≥ 0.9), fold 4 model; flip + multi-scale TTA (1.0 / 1.15 / 1.3) + min-area rule | 0.8189 | **0.78433** (1st place; 2nd place 0.75565) |
| S5e | 12/07 10:53 | `submissions/sub05e_vitl_pl1_eiou.csv` | f379083 | Same model as S5 (P1); decoding changed from argmax + min-area rule to expected-IoU decoding + class gate (`--eiou-gate`); flip + multi-scale TTA | 0.8214 | **0.78707** (1st place; 2nd place 0.75565) |
| S6 | 12/07 13:54 | `submissions/sub06_vitl_pl_all.csv` | 367324a | **All-data model**: ViT-L/16 trained on all 4000 images (80 epochs → 1.5× fine-tune 12 epochs → test pseudo-label fine-tune 6 epochs), hyperparameters carried over from the fold 4 settings; flip + multi-scale TTA + expected-IoU decoding (gate reused from P1's `eiou_gate.json`) | none (no held-out validation) | **0.79515** (1st place; 2nd place 0.75565) |
| S7 | 12/07 13:58 | `submissions/sub07_ens_pl_all_f4.csv` | 8747c5c | The S6 model + the S5 model (fold 4), equal-weight ensemble; TTA and decoding as in S6 | none | 0.79475 (0.0004 lower than S6) |
| S8 | 12/07 19:54 | `submissions/sub08_vitl_s20pl_all.csv` | 2b73c7d | The S6 model fine-tuned for a further 6 epochs at ViT input 2.0× (batch 4; 4000 images + test pseudo-labels); flip + multi-scale TTA (1.0 / 1.15 / 1.3 of 2.0×) + expected-IoU decoding | none | **0.79695** (1st place; 2nd place 0.76876) |
| S9 | 12/09 12:26 | `submissions/sub09_vitl_b2_s20pl_all.csv` | da2ffea | The same four stages as S8, with the first stage changed to batch 2 (80 epochs, 4 times the number of updates); 1.5× fine-tune 12 epochs (batch 8) → test pseudo-labels (ensemble of the S8 model + this model, confidence ≥ 0.9) → 1.5× 6 epochs → 2× 6 epochs (batch 4); flip + multi-scale TTA (1.0 / 1.15 / 1.3) + expected-IoU decoding (gate reused from S5e) | none (fold 4 validated up to the 1.5× stage: 0.8352) | **0.80691** (1st place; 2nd place 0.77173) |
| S9b | 12/09 12:49 | `submissions/sub09b_ens_m_s8.csv` | 26e8a77 | The S9 model + the S8 model, equal-weight ensemble; TTA and decoding as in S9 | none | 0.80582 (0.0011 lower than S9) |
| S10 | 12/10 01:24 | `submissions/sub10_ens_m_m2.csv` | 3808169 | The S9 model + a second model from the same pipeline with seed 1, equal-weight ensemble; TTA and decoding as in S9 | none | **0.81013** (1st place; 2nd place 0.77173) |
| S11 (ablation) | 12/10 04:39 | `submissions/sub11_vitl_b2_notest.csv` | 3c5fba7 | **No test images at all**: the S9 pipeline with the pseudo-labels removed. The first two stages reuse the S9 checkpoints (only the 4000 labelled images), and the following 1.5× 6 epochs and 2× 6 epochs (batch 4) also use only labelled images; flip + multi-scale TTA + expected-IoU decoding, with the gate `runs/vitl_b2_s15ft_ms_f4/eiou_gate.json` tuned on validation with B26, which has never seen test | none | 0.80810 (0.0012 higher than S9, 0.0020 lower than S10) |
| S12 | 12/10 06:04 | `submissions/sub12_ens_m_m2_nopl.csv` | 7114c5a | The two S10 models + the S11 model (the version without pseudo-labels), equal-weight ensemble of three models; TTA and decoding as in S10 (gate reused from S5e) | none | **0.81210** (1st place; 2nd place 0.77173) |

The full provenance of each submission file (the models' training arguments, post-processing thresholds, commands, commit, file SHA-256) is written automatically by `code/infer.py` to `docs/submissions/<file name>.json`.

Steps to reproduce S1 (commit f7b2eb6; the random seed is fixed at 0, but GPU computation and multi-worker data loading are not guaranteed to be bit-identical, so the score varies by about ±0.003):

    python code/data.py                                   # decode the PNGs into a cache
    python code/analysis/precompute_depth.py              # monocular depth for the dust / fog synthesis
    python code/train.py --name vitb_f4 --backbone vit_base_patch16_dinov3.lvd1689m --fold 4 --epochs 30
    python code/postprocess.py --pred runs/vitb_f4/val_pred --out runs/vitb_f4/min_area.json
    python code/infer.py --ckpts runs/vitb_f4/ckpt.pt --min-area runs/vitb_f4/min_area.json --out runs/sub_vitb_f4/masks --csv submissions/sub01_vitb_f4.csv

Steps to reproduce S2 (after the first two steps of S1; the training commands of the models are the B1–B4 settings, full arguments in `docs/submissions/sub02_ens4_ms.json`):

    python code/train.py --name vitb_s15_f4 --backbone vit_base_patch16_dinov3.lvd1689m --fold 4 --epochs 30 --vit-scale 1.5
    python code/train.py --name vitl_f4 --backbone vit_large_patch16_dinov3.lvd1689m --fold 4 --epochs 30 --enc-lr 6e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt
    python code/train.py --name vitb_cnn_f4 --backbone vit_base_patch16_dinov3.lvd1689m --cnn convnext_tiny.dinov3_lvd1689m --fold 4 --epochs 30 --grad-ckpt
    python code/infer.py --ckpts runs/vitl_f4/ckpt.pt runs/vitb_s15_f4/ckpt.pt runs/vitb_cnn_f4/ckpt.pt runs/vitb_f4/ckpt.pt --weights 2 1 1 1 --fold 4 --out runs/ens4_f4/val_pred --batch 2 --vit-scales 1.0 1.25 1.5
    python code/postprocess.py --pred runs/ens4_f4/val_pred --out runs/ens4_f4/min_area.json
    python code/infer.py --ckpts runs/vitl_f4/ckpt.pt runs/vitb_s15_f4/ckpt.pt runs/vitb_cnn_f4/ckpt.pt runs/vitb_f4/ckpt.pt --weights 2 1 1 1 --vit-scales 1.0 1.25 1.5 --min-area runs/ens4_f4/min_area.json --out runs/sub02_ens4/masks --csv submissions/sub02_ens4_ms.csv --batch 2

Steps to reproduce S3 (after the first two steps of S1; full arguments in `docs/submissions/sub03_e80_vitl15.json`):

    python code/train.py --name vitb_e80_f4 --backbone vit_base_patch16_dinov3.lvd1689m --fold 4 --epochs 80 --eval-every 4
    python code/train.py --name vitl_f4 --backbone vit_large_patch16_dinov3.lvd1689m --fold 4 --epochs 30 --enc-lr 6e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt
    python code/train.py --name vitl_s15ft_f4 --backbone vit_large_patch16_dinov3.lvd1689m --fold 4 --epochs 12 --init runs/vitl_f4/ckpt.pt --lr 5e-4 --enc-lr 3e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt
    python code/infer.py --ckpts runs/vitb_e80_f4/ckpt.pt runs/vitl_s15ft_f4/ckpt.pt --fold 4 --out runs/ens6_f4/val_pred --batch 1 --vit-scales 1,1.25,1.5 1,1.15,1.3
    python code/postprocess.py --pred runs/ens6_f4/val_pred --out runs/ens6_f4/min_area.json
    python code/infer.py --ckpts runs/vitb_e80_f4/ckpt.pt runs/vitl_s15ft_f4/ckpt.pt --vit-scales 1,1.25,1.5 1,1.15,1.3 --min-area runs/ens6_f4/min_area.json --out runs/sub03_ens2/masks --csv submissions/sub03_e80_vitl15.csv --batch 1

Steps to reproduce S4 (after the first two steps of S1; full arguments in `docs/submissions/sub04_vitl_e80_s15ft.json`, file SHA-256 begins with 496f109dbcdb):

    python code/train.py --name vitl_e80_f4 --backbone vit_large_patch16_dinov3.lvd1689m --fold 4 --epochs 80 --eval-every 4 --enc-lr 6e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt
    python code/train.py --name vitl_e80_s15ft_f4 --backbone vit_large_patch16_dinov3.lvd1689m --fold 4 --epochs 12 --init runs/vitl_e80_f4/ckpt.pt --lr 5e-4 --enc-lr 3e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt
    python code/infer.py --ckpts runs/vitl_e80_s15ft_f4/ckpt.pt --fold 4 --out runs/vitl_e80_s15ft_ms_f4/val_pred --batch 1 --vit-scales 1.0 1.15 1.3
    python code/postprocess.py --pred runs/vitl_e80_s15ft_ms_f4/val_pred --out runs/vitl_e80_s15ft_ms_f4/min_area.json
    python code/infer.py --ckpts runs/vitl_e80_s15ft_f4/ckpt.pt --vit-scales 1.0 1.15 1.3 --min-area runs/vitl_e80_s15ft_ms_f4/min_area.json --out runs/sub04_vitl_e80_s15ft/masks --csv submissions/sub04_vitl_e80_s15ft.csv --batch 1
(In the actual run the output of the third step was first written to `runs/tta_test/val_pred` and then copied to `runs/vitl_e80_s15ft_ms_f4/val_pred`; the contents are identical.)

Second calibration point (S4): validation 0.8177 → public LB 0.7818, a gap of −0.036; consistent with the −0.039 of S1. Mean of the two points −0.0375.

Steps to reproduce S5 (after the steps of S4; full parameters in `docs/submissions/sub05_vitl_pl1.json`, snapshot in `releases/sub05_vitl_pl1/`):

    python code/infer.py --ckpts runs/vitl_e80_s15ft_f4/ckpt.pt --fold 4 --out runs/tta_test/val_pred --batch 1 --vit-scales 1.0 1.15 1.3 --save-pseudo runs/pseudo/b11_val_t90
    python code/infer.py --ckpts runs/vitl_e80_s15ft_f4/ckpt.pt --out runs/tta_test/test_pred --batch 1 --vit-scales 1.0 1.15 1.3 --save-pseudo runs/pseudo/b11_test_t90
    python code/train.py --name vitl_pl1_f4 --backbone vit_large_patch16_dinov3.lvd1689m --fold 4 --epochs 6 --eval-every 2 --init runs/vitl_e80_s15ft_f4/ckpt.pt --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt --pseudo-val runs/pseudo/b11_val_t90 --pseudo-test runs/pseudo/b11_test_t90
    python code/infer.py --ckpts runs/vitl_pl1_f4/ckpt.pt --fold 4 --out runs/vitl_pl1_ms_f4/val_pred --batch 1 --vit-scales 1.0 1.15 1.3
    python code/postprocess.py --pred runs/vitl_pl1_ms_f4/val_pred --out runs/vitl_pl1_ms_f4/min_area.json
    python code/infer.py --ckpts runs/vitl_pl1_f4/ckpt.pt --vit-scales 1.0 1.15 1.3 --min-area runs/vitl_pl1_ms_f4/min_area.json --out runs/sub05_vitl_pl1/masks --csv submissions/sub05_vitl_pl1.csv --batch 1

Steps to reproduce S5e (after the steps of S5; `docs/submissions/sub05e_vitl_pl1_eiou.json`, snapshot `releases/sub05e_vitl_pl1_eiou/`):

    python code/infer.py --ckpts runs/vitl_pl1_f4/ckpt.pt --fold 4 --out runs/tta_test/val_pred --batch 1 --vit-scales 1.0 1.15 1.3 --save-prob runs/vitl_pl1_ms_f4/val_prob
    python code/postprocess.py --prob runs/vitl_pl1_ms_f4/val_prob --out runs/vitl_pl1_ms_f4/eiou_gate.json
    python code/infer.py --ckpts runs/vitl_pl1_f4/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub05e_vitl_pl1_eiou/masks --csv submissions/sub05e_vitl_pl1_eiou.csv --batch 1

Steps to reproduce S6 (`docs/submissions/sub06_vitl_pl_all.json`, snapshot `releases/sub06_vitl_pl_all/`; the pseudo-labels use the S5 model `runs/vitl_pl1_f4/ckpt.pt`, and the gate file comes from the steps of S5e):

    python code/train.py --name vitl_e80_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 80 --eval-every 8 --enc-lr 6e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt
    python code/train.py --name vitl_e80_s15ft_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 12 --eval-every 4 --init runs/vitl_e80_all/ckpt.pt --lr 5e-4 --enc-lr 3e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt
    python code/infer.py --ckpts runs/vitl_pl1_f4/ckpt.pt runs/vitl_e80_s15ft_all/ckpt.pt --vit-scales 1,1.15,1.3 1,1.15,1.3 --out runs/tta_test/test_pred_ens --batch 1 --save-pseudo runs/pseudo/ens_all_test_t90
    python code/train.py --name vitl_pl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --eval-every 2 --init runs/vitl_e80_s15ft_all/ckpt.pt --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt --pseudo-test runs/pseudo/ens_all_test_t90
    python code/infer.py --ckpts runs/vitl_pl_all/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub06_vitl_pl_all/masks --csv submissions/sub06_vitl_pl_all.csv --batch 1

All-data model (S6) vs the fold 4 model (S5e): LB 0.78707 → 0.79515, +0.0081. The two follow exactly the same procedure; the only differences are the 800 additional labelled training images (3200 → 4000) and that the pseudo-labels are produced by an ensemble of two models. Scores on the training set (sample of 160 images): first stage 0.857, second stage 0.859, after the pseudo-label fine-tune 0.860 (`logs/train_vitl_e80_all.log`, `logs/train_vitl_e80_s15ft_all.log`, `logs/train_vitl_pl_all.log`).

Command for S7 (after S6):

    python code/infer.py --ckpts runs/vitl_pl_all/ckpt.pt runs/vitl_pl1_f4/ckpt.pt --vit-scales 1,1.15,1.3 1,1.15,1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub07_ens_pl_all_f4/masks --csv submissions/sub07_ens_pl_all_f4.csv --batch 1

S7 vs S6: adding the fold 4 model, which is 0.008 lower on the LB, to the ensemble lowered the score instead of raising it (0.79515 → 0.79475). This agrees with the conclusion on validation: an ensemble only helps when its members are of similar strength. Later ensembles use only all-data models (different seeds).

Commands for S8 (after S6; `docs/submissions/sub08_vitl_s20pl_all.json`, snapshot `releases/sub08_vitl_s20pl_all/`):

    python code/train.py --name vitl_s20pl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --eval-every 2 --batch 4 --init runs/vitl_pl_all/ckpt.pt --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 2.0 --grad-ckpt --pseudo-test runs/pseudo/ens_all_test_t90
    python code/infer.py --ckpts runs/vitl_s20pl_all/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub08_vitl_s20pl_all/masks --csv submissions/sub08_vitl_s20pl_all.csv --batch 1

S8 vs S6: LB 0.79515 → 0.79695, +0.0018. On fold 4 the net effect of 2× is +0.005 (single scale) / +0.004 (multi-scale TTA); the gain on the LB is less than half of that. Training-set score 0.8601 → 0.8617 (`logs/train_vitl_s20pl_all.log`).

Commands for S9 (`docs/submissions/sub09_vitl_b2_s20pl_all.json`, snapshot `releases/sub09_vitl_b2_s20pl_all/`; the pseudo-labels use the S8 model `runs/vitl_s20pl_all/ckpt.pt`, and the gate file comes from the steps of S5e):

    python code/train.py --name vitl_b2_e80_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 80 --eval-every 8 --enc-lr 6e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt --batch 2
    python code/train.py --name vitl_b2_s15ft_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 12 --eval-every 4 --init runs/vitl_b2_e80_all/ckpt.pt --lr 5e-4 --enc-lr 3e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt
    python code/infer.py --ckpts runs/vitl_s20pl_all/ckpt.pt runs/vitl_b2_s15ft_all/ckpt.pt --vit-scales 1,1.15,1.3 1,1.15,1.3 --out runs/tta_test/test_pred_ens_b2 --batch 1 --save-pseudo runs/pseudo/ens_b2_all_test_t90
    python code/train.py --name vitl_b2_pl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --eval-every 2 --init runs/vitl_b2_s15ft_all/ckpt.pt --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt --pseudo-test runs/pseudo/ens_b2_all_test_t90
    python code/train.py --name vitl_b2_s20pl_all --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --eval-every 2 --batch 4 --init runs/vitl_b2_pl_all/ckpt.pt --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 2.0 --grad-ckpt --pseudo-test runs/pseudo/ens_b2_all_test_t90
    python code/infer.py --ckpts runs/vitl_b2_s20pl_all/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub09_vitl_b2_s20pl_all/masks --csv submissions/sub09_vitl_b2_s20pl_all.csv --batch 1

S9 vs S8: LB 0.79695 → 0.80691, +0.0100. The two differ only in the batch size of the first stage (8 → 2) and in the source model of the pseudo-labels. On fold 4 the same change gives +0.0158 (single scale) / +0.0175 (multi-scale TTA + expected-IoU decoding) at the 1.5× stage; the gain on the LB is about 60% of that, in line with the earlier cases where the LB gain was smaller than the validation gain. Scores on the training images (four stages): 0.8800 / 0.8789 / 0.8799 / 0.8820 (the S8 model ended at 0.8617). Training time: 369.7 + 119.9 + 75.0 + 151.3 minutes, about 11.9 hours in total. The pseudo-labels cover 93.4% of the test pixels (92.9% for S8). Pre-submission checks: 1000 rows, 17 columns, `img` identical to `sample_submission.csv`, RLE decodes back to the original mask; pixel-wise agreement with the S8 predictions 98.6%.

Command for S9b (after S9; `docs/submissions/sub09b_ens_m_s8.json`, snapshot `releases/sub09b_ens_m_s8/`):

    python code/infer.py --ckpts runs/vitl_b2_s20pl_all/ckpt.pt runs/vitl_s20pl_all/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub09b_ens_m_s8/masks --csv submissions/sub09b_ens_m_s8.csv --batch 1

S9b vs S9: LB 0.80691 → 0.80582, −0.0011. The S8 model is 0.010 lower on the LB than the S9 model, and adding it to the ensemble lowered the score, the same as with S7 (members 0.008 apart, −0.0004). Both cases support the same conclusion: the members of an ensemble must be of similar strength. Pixel-wise agreement with the S9 predictions 99.3%.

Commands for S10 (after S9; `docs/submissions/sub10_ens_m_m2.json`, snapshot `releases/sub10_ens_m_m2/`):

    python code/train.py --name vitl_b2_e80_all_s1 --seed 1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 80 --eval-every 8 --enc-lr 6e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt --batch 2
    python code/train.py --name vitl_b2_s15ft_all_s1 --seed 1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 12 --eval-every 4 --init runs/vitl_b2_e80_all_s1/ckpt.pt --lr 5e-4 --enc-lr 3e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt
    python code/infer.py --ckpts runs/vitl_b2_s20pl_all/ckpt.pt runs/vitl_b2_s15ft_all_s1/ckpt.pt --vit-scales 1,1.15,1.3 1,1.15,1.3 --out runs/tta_test/test_pred_ens_b2s1 --batch 1 --save-pseudo runs/pseudo/ens_b2s1_all_test_t90
    python code/train.py --name vitl_b2_pl_all_s1 --seed 1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --eval-every 2 --init runs/vitl_b2_s15ft_all_s1/ckpt.pt --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 1.5 --grad-ckpt --pseudo-test runs/pseudo/ens_b2s1_all_test_t90
    python code/train.py --name vitl_b2_s20pl_all_s1 --seed 1 --backbone vit_large_patch16_dinov3.lvd1689m --fold -1 --epochs 6 --eval-every 2 --batch 4 --init runs/vitl_b2_pl_all_s1/ckpt.pt --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --vit-scale 2.0 --grad-ckpt --pseudo-test runs/pseudo/ens_b2s1_all_test_t90
    python code/infer.py --ckpts runs/vitl_b2_s20pl_all/ckpt.pt runs/vitl_b2_s20pl_all_s1/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub10_ens_m_m2/masks --csv submissions/sub10_ens_m_m2.csv --batch 1

S10 vs S9: LB 0.80691 → 0.81013, +0.0032. The two members are all-data models from the same pipeline with different seeds, and their scores on the training images (four stages) are almost identical: seed 0 is 0.8800 / 0.8789 / 0.8799 / 0.8820, seed 1 is 0.8798 / 0.8790 / 0.8799 / 0.8800. An ensemble works when its members are of similar strength (on validation the ensemble of two similar models gives +0.003–0.007) and does not work when the members are 0.01 apart (S7, S9b). Training time of the second model: 369.9 + 119.5 + 74.9 + 151.3 minutes; the pseudo-labels cover 93.8% of the test pixels. All pre-submission checks passed; pixel-wise agreement with the S9 predictions 99.4%. The result of the second model on its own was not submitted.

Commands for S11 (ablation) (after the first two stages of S9; `docs/submissions/sub11_vitl_b2_notest.json`, snapshot `releases/sub11_vitl_b2_notest/`; the gate file comes from the decoding check of B26):

    python code/train.py --name vitl_b2_nopl_all --backbone vit_large_patch16_dinov3.lvd1689m --epochs 6 --eval-every 2 --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt --fold -1 --init runs/vitl_b2_s15ft_all/ckpt.pt --vit-scale 1.5
    python code/train.py --name vitl_b2_s20nopl_all --backbone vit_large_patch16_dinov3.lvd1689m --epochs 6 --eval-every 2 --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt --fold -1 --batch 4 --init runs/vitl_b2_nopl_all/ckpt.pt --vit-scale 2.0
    python code/infer.py --ckpts runs/vitl_b2_s20nopl_all/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_b2_s15ft_ms_f4/eiou_gate.json --out runs/sub11_vitl_b2_notest/masks --csv submissions/sub11_vitl_b2_notest.csv --batch 1

S11 vs S9 (ablation: no test images used): LB 0.80810 vs 0.80691; the version without test is in fact 0.0012 higher. The two differ in (a) whether the last two stages have pseudo-labels on test, and (b) the source of the decoding gate (the two gate files differ by 0.0007 on validation). Scores on the training images: S11 is 0.8820 / 0.8838 (1.5× / 2×), S9 is 0.8799 / 0.8820. Predicted class presence rate: S11 is 0.704, S9 is 0.683 (validation ground truth 0.726); pixel-wise agreement with the S9 predictions 99.0%. Conclusion: in the new batch 2 pipeline, test pseudo-labels show no visible gain on the public LB (in the old pipeline S4 → S5 was +0.0025); a gap of 0.001 is smaller than the variation between repeated training runs (about ±0.003), so it cannot be said that removing them is better, only that they do not help. This submission was made to obtain a number for the report (scheduled on 12/09), not as a best score.

Score of the S11 design on the validation split (B28, B29, 12/10): S11 was trained on all 4000 images and has no local validation score, so the same branch (1× 80 epochs → 1.5× 12 epochs → 1.5× 6 more epochs → 2× 6 epochs, no pseudo-labels throughout and no test images touched) was rerun once on fold 4. Commands:

    python code/train.py --name vitl_b2_nopl_f4 --backbone vit_large_patch16_dinov3.lvd1689m --epochs 6 --eval-every 2 --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt --fold 4 --batch 8 --init runs/vitl_b2_s15ft_f4/ckpt.pt --vit-scale 1.5
    python code/train.py --name vitl_b2_s20nopl_f4 --backbone vit_large_patch16_dinov3.lvd1689m --epochs 6 --eval-every 2 --lr 2.5e-4 --enc-lr 1.5e-5 --layer-decay 0.9 --drop-path 0.2 --grad-ckpt --fold 4 --batch 4 --init runs/vitl_b2_nopl_f4/ckpt.pt --vit-scale 2.0
    python code/infer.py --ckpts runs/vitl_b2_s20nopl_f4/ckpt.pt --fold 4 --out runs/vitl_b2_s20nopl_ms_f4/val_pred --batch 1 --vit-scales 1.0 1.15 1.3 --save-prob runs/vitl_b2_s20nopl_ms_f4/val_prob
    python code/postprocess.py --prob runs/vitl_b2_s20nopl_ms_f4/val_prob --out runs/vitl_b2_s20nopl_ms_f4/eiou_gate.json

| Stage | Validation | X | FA | Miss |
|---|---|---|---|---|
| B26 (1.5×, 12 epochs) | 0.8297 | 0.775 | 0.025 | – |
| B28 (1.5×, 6 more epochs, no pseudo-labels) | 0.8301 | 0.7752 | 0.0248 | 0.0579 |
| B29 (2×, 6 epochs, no pseudo-labels) | 0.8341 | 0.7819 | 0.0276 | 0.0559 |
| B29 + multi-scale TTA (1.0 / 1.15 / 1.3) | 0.8349 | 0.7810 | 0.0222 | 0.0590 |
| B29 + multi-scale TTA + expected-IoU decoding (gate from 2-fold CV) | **0.8386** | 0.7823 | 0.0123 | 0.0616 |

How to read it: (1) 6 more epochs at 1.5× change almost nothing (+0.0004), while the 2× stage gives +0.0040, so the gain of the last two stages comes from the higher resolution, not from the extra epochs of training. (2) The complete design with TTA and decoding is 0.8386, which is 0.0027 higher than the 0.8359 reached up to the 1.5× stage (B26 + TTA + decoding, also with a gate from 2-fold CV). (3) Multi-scale TTA at the 2× stage gives only +0.0008 (on B26 it is +0.003): the model has already been fine-tuned on 2× inputs, so the larger scales have less left to add. (4) The public LB corresponding to this score is the 0.8081 of S11, a gap of −0.031; S11 used 800 more training images, so this gap can only be compared roughly with the earlier −0.034 – −0.039 and is not a strict calibration point. (5) The last two stages with pseudo-labels were not run on the validation split of the new pipeline, so the only pseudo-label comparison for the new pipeline is the one on the LB (S9 vs S11). The gate obtained from this rerun (`runs/vitl_b2_s20nopl_ms_f4/eiou_gate.json`: `[0, 0, 25, 3, 25, 6, 3, 6, 3, 6, 25, 6, 12, 6, 3, 3]`) is used only to compute this validation score and was not used in any submission.

Command for S12 (after S10 and S11; `docs/submissions/sub12_ens_m_m2_nopl.json`, snapshot `releases/sub12_ens_m_m2_nopl/`):

    python code/infer.py --ckpts runs/vitl_b2_s20pl_all/ckpt.pt runs/vitl_b2_s20pl_all_s1/ckpt.pt runs/vitl_b2_s20nopl_all/ckpt.pt --vit-scales 1.0 1.15 1.3 --eiou-gate runs/vitl_pl1_ms_f4/eiou_gate.json --out runs/sub12_ens_m_m2_nopl/masks --csv submissions/sub12_ens_m_m2_nopl.csv --batch 1

S12 vs S10: LB 0.81013 → 0.81210, +0.0020. The third member is the S11 model (0.80810 on its own, similar in strength to the 0.80691 of S9); it shares the weights of the first two stages with the seed 0 model, and only the last two stages differ (no pseudo-labels). Reason for scheduling this submission: once the S11 score was known, the three members were of similar strength, and from validation and the experience with S10 the ensemble was expected to be slightly higher again; the estimate before submission was 0.810–0.812. Pixel-wise agreement with the S10 predictions 99.7%. All pre-submission checks passed. Between 12/09 08:00 and 12/10 08:00 (one UTC day) 5 submissions were used in total: S9, S9b, S10, S11, S12.

Fourth calibration point (S5e): validation 0.8214 → public LB 0.7871, a gap of −0.034. Decoding gives +0.0025 on validation and +0.0027 on the LB.

Class presence rate of the test set and of validation (12/07, estimated from predictions): fraction of classes predicted per image, test 0.683, validation 0.678 (validation ground truth 0.726). The two are the same, so the LB is lower than validation not because the class presence rate differs, but because the IoU-when-present is lower on test.

Third calibration point (S5): validation 0.8189 → public LB 0.7843, a gap of −0.035.

### Self-training (pseudo-labelling, enabled on 12/06)

Method (Lee, 2013): the current best model (B11 + multi-scale TTA) predicts the unlabelled images; pixels with mean probability ≥ 0.9 are taken as labels, and the remaining pixels are excluded from the loss (marked as 255); these images are added to the training set and the model is fine-tuned again. In the experiment the 800 validation images are also treated as unlabelled images (their true labels never enter training and are used only for scoring), so the validation score measures exactly the effect of this method on "images that were pseudo-labelled", which is the same situation as test.

- Pseudo-label quality (validation, `runs/vitl_e80_s15ft_ms_f4/val_prob`): threshold 0.9 keeps 94.2% of the pixels, and the accuracy of the kept pixels is 98.3% (threshold 0.7: 97.6% / 97.4%; 0.98: 88.9% / 98.8%). On test 92.6% are kept (dust 93.6%, fog 90.0%).
- P1 (`vitl_pl1_f4`, `logs/train_vitl_pl1_f4.log`): 3200 labelled images + 800 pseudo-labelled validation images + 1000 pseudo-labelled test images, fine-tuned from B11 for 6 epochs (lr 2.5e-4, enc lr 1.5e-5).

| | Validation | X | FA | + multi-scale TTA | + min-area rule | Synthetic dust / fog | Public LB |
|---|---|---|---|---|---|---|---|
| B11 (before the fine-tune) | 0.8139 | 0.753 | 0.025 | 0.8168 | 0.8177 | −2.4% / −5.0% | 0.7818 |
| P1 (pseudo-label fine-tune) | 0.8175 | 0.753 | 0.011 | 0.8191 | 0.8189 | −2.0% / −4.4% | **0.7843** |
| Control: the same 6-epoch fine-tune without pseudo-labels (`vitl_ft2ctrl_f4`, `logs/train_vitl_ft2ctrl_f4.log`) | 0.8150 | 0.754 | 0.025 | – | 0.8149 (no TTA; P1 under the same condition 0.8174) | −2.2% / −4.9% | – |

The control shows that 6 more epochs of fine-tuning by themselves give only +0.001; the net effect of the pseudo-labels is +0.0025 (0.8150 → 0.8175), consistent with the +0.0025 on the LB. Almost all of the gain comes from fewer false alarms (FA 0.025 → 0.011); the IoU-when-present is unchanged, and the error rate in the speckle region is still 13.0% (`detail_regions.py`). The min-area rule no longer gives a gain on P1, because the false alarms it was meant to fix have already been fixed by training. LB +0.0025.

### Calibration (S1): local validation and public LB differ by −0.039

- Within validation, the "distance to the nearest training frame" has no effect on the score (edge 0.759, block centre 0.749); the block-based split has no leakage between adjacent frames.
- Label-free diagnostic (`code/analysis/confidence_shift.py`, `logs/confidence_shift_vitb_f4.log`): fraction of low-confidence pixels (max-prob < 0.7)

| Group | Low-confidence fraction | Validation score |
|---|---|---|
| validation weather segments 0 / 1 / 2 / 3 | 0.029 / 0.045 / 0.051 / 0.033 | 0.781 / 0.726 / 0.681 / 0.795 |
| test 4000– / 4200– / 4400– / 4600– | 0.032 / 0.056 / 0.043 / 0.050 | – |
| validation + synthetic dust / fog | 0.046 / 0.058 | relative −2.7% / −5.4% |
| test dust / fog | 0.043 / 0.062 | – |

- A rough regression over the 4 weather segments (score ≈ 0.90 − 4.2 × low-confidence fraction) gives an estimate of about 0.706 for test, which matches the LB 0.710. The gap comes mainly from the 2nd and 4th test segments being harder than the same weather in train; real dust / fog and synthetic dust / fog have similar confidence.

**Is the gap between validation and the LB caused by image content (12/07, `code/analysis/content_gap.py`, `val_distance.py`, `frame_continuity.py`; `logs/content_gap_pl1.log`, `logs/val_distance_pl1.log`, `logs/frame_continuity.log`).** No test labels are used: all features are computed from the predicted masks.

| Test | Result |
|---|---|
| Fit "per-image score ~ predicted speckle fraction, boundary fraction, number of classes, number of small classes" on validation (cross-validated R² 0.38; correlation between the predicted and ground-truth speckle fraction 0.96), then apply it to the test predictions (P1 model, S5) | validation 0.8191, test estimate **0.8188** (per segment: 0.776 / 0.832 / 0.832 / 0.816 / dust 0.842 / fog 0.835). Speckle fraction on test 0.127 (validation 0.124), number of classes smaller than 200 px 0.64 (0.70). |
| Are the training images a continuous flight | Yes. The L1 distance between the class-area histograms of two images rises smoothly with their separation: 1 / 5 / 10 / 20 / 60 frames = 0.51 / 0.77 / 0.85 / 0.92 / 0.99 (random pairs 0.98); there is no jump at the boundaries of the 20-frame blocks, only at every 1000 frames (weather). |
| Relation between the validation score and "how many frames away the nearest training image is" (position within the block) | Distance 1–2 frames 0.822 ± 0.010, 3–5 frames 0.817 ± 0.008, 6–10 frames 0.819 ± 0.006; slope +0.0005 / frame (95% interval −0.003 to +0.004). There is no sign that adjacent images inflate validation. |

Conclusion: the content difficulty of test (the amount of speckle and small objects) is the same as that of validation, so the LB being 0.035 lower is **not** caused by more speckle or more small objects; together with the confidence analysis above (the low-confidence fraction can explain the gap), the gap comes from the model being less familiar with the test scenes (generalisation over scene / appearance), which is a semantic error that can in principle be improved, not a fixed loss like speckle. Limitations: the content model explains only 38% of the variance, and the features come from predictions rather than ground truth.

- Working assumption: **LB ≈ validation − 0.04**. For LB > 0.80, fold 4 validation needs to be about 0.84.

## C. After the competition (read on 2026-12-26)

The competition closed on 2026-12-13. The figures below were read from Kaggle afterwards and played no part in any decision recorded above.

- Final public leaderboard: 72 teams; S12 (0.81210) is in 1st place and the runner-up is at 0.80009. (When S12 was submitted on 12/10 the runner-up was at 0.77173.)
- Private scores (the 200 test images that are not part of the public leaderboard) of the twelve submissions:

| Submission | Public LB | Private LB | Public − private |
|---|---|---|---|
| S1 | 0.70970 | 0.68301 | 0.0267 |
| S4 | 0.78181 | 0.76790 | 0.0139 |
| S5 | 0.78433 | 0.77486 | 0.0095 |
| S5e | 0.78707 | 0.77708 | 0.0100 |
| S6 | 0.79515 | 0.78601 | 0.0091 |
| S7 | 0.79475 | 0.78459 | 0.0102 |
| S8 | 0.79695 | 0.78742 | 0.0095 |
| S9 | 0.80691 | 0.79786 | 0.0091 |
| S9b | 0.80582 | 0.79644 | 0.0094 |
| S10 | 0.81013 | 0.80073 | 0.0094 |
| S11 | 0.80810 | 0.79589 | 0.0122 |
| S12 | 0.81210 | 0.80088 | 0.0112 |

- The private split ranks the submissions in the same order as the public leaderboard except for S11, which falls below S9b and S9.
- With and without pseudo-labels on the final pipeline (S9 against S11): +0.0012 for the version without on the public leaderboard, −0.0020 on the private split. Both differences are below the run-to-run noise, which agrees with the conclusion that self-training has no visible effect on the final pipeline.
- The private scores of the other teams are not available to participants, so no private ranking is recorded here.
