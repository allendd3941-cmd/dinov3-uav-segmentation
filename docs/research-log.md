# Research log: reaching public LB mIoU > 0.8

> **About this document.** This is the working log of the project, kept as it was written and translated into
> English. Sections 0-6 are the feasibility study completed on 2026-12-04, before any GPU training; sections 7-9
> are dated updates written as results came in, including estimates that later measurements overturned (each
> correction is marked where it happens). The project was a course competition, so the log also contains the
> schedule and hand-in constraints that shaped the decisions; "the report" refers to the course report, whose
> content is now in `paper/`. Dates are in 2026, times are local (UTC+8). Commit ids refer to the private
> development history. The consolidated account is the paper; the numbers are in `docs/experiments.md`.

Status when section 7 was written, 2026-12-06 (the final outcome is in §9.19 and §9.20; about 20 GPU hours used; best validation so far 0.818, public LB 0.7818 (S4, 1st place at the time of submission), 2 Kaggle submissions). **Sections 0–6 are the planning content of 12/04, kept as a record; the measured results and the revised estimates are in section 7, and where the two disagree section 7 takes precedence.**
The source of every number is in `docs/experiments.md`; the confidence calculation is in `code/analysis/monte_carlo.py` and `plan/mc_params_*.json`.

## 0. Conclusion

- **The current estimate of the probability of reaching the target is about one quarter to one third, far from a confidence of 95%.** Two independent estimates: bottom-up 23% (pessimistic 6%, optimistic 56%); anchored on the leaderboard leader 32% (19%–58%).
- This figure is lower than in the previous version (65%), because new CPU experiments measured a quantity that could previously only be assumed: **the semantic generalisation of a real model**. A fine-tuned ResNet34 reaches a region mIoU of 0.82 on the training views but only 0.585 on the validation views; a fine-tuned DINOv2 gives 0.663. With the detail network attached, the end-to-end scores are 0.62 and 0.66 respectively, in the middle of the leaderboard (median 0.658, 1st place 0.752).
- There are two bottlenecks, in order of importance: (1) semantic generalisation, especially for the "specific object" classes (class 15 is the roofs of a few specific houses, class 14 is specific trees); (2) pixel-level detail.
- A confidence of 95% cannot be demonstrated without running the GPU. A checkable condition: **when the validation score of the final ensemble model is ≥ 0.84, the probability of reaching the target is 91–98%**; the prior estimate of the probability of getting that far is only about 3%.
- A pragmatic target: the probability of exceeding the current leader (0.752) is about 71–89%.

## 1. The nature of this problem (measured in the planning stage)

### 1.1 Scoring

IoU is computed once per image and per class; when neither GT nor the prediction contains the class it counts as 1.0; finally the mean is taken over 1000 images × 16 classes.
(Kaggle Evaluation page and Rules 4c; the organisers' code is not public, this is a version reproduced from the text, `code/metric.py`.)

This computation decomposes exactly into three quantities:

    score = (1 − p)·(1 − FA) + p·X

- p: the fraction of (image, class) entries in which the class is "present". 0.736 over the whole training set; it differs a lot between flight segments (the mean over each 100 images lies in the range 0.47–0.87).
- X: the mean IoU when the class is present (a miss counts as 0).
- FA: the fraction of entries where the class is absent but at least 1 pixel of it is predicted (that entry goes from 1 to 0).

### 1.2 Labels are fine down to the single pixel

| Ground truth processed as follows and used as the prediction | Score |
|---|---|
| Shifted by 1 px | 0.814 |
| 3×3 majority-vote smoothing | 0.878 |
| Downscaled to 1/4 resolution and upsampled again | 0.823 |
| Downscaled to 1/8 resolution and upsampled again | 0.767 |

16.4% of pixels have a different class within 1 px. **Any approach that "trains on downscaled images" or "outputs at 1/4 resolution and upsamples" cannot reach 0.83 even with perfectly correct semantics.**
The current leader on the leaderboard at 0.752 and the UNet baseline at 0.516 are consistent with this observation.

### 1.3 Measured anchors

A small network with 0.48M parameters is **given the correct region semantics** (which a real model cannot have, see 1.6), to look only at "how much detail can be recovered".
The two right-hand columns are converted to the class composition of the whole training set (p = 0.736) and are the numbers used in the simulation.

| Information given / amount of training | Raw score | After post-processing | X | FA after post-processing |
|---|---|---|---|---|
| Majority class of each 8×8 cell, 0.6 epochs | 0.762 | 0.785 | 0.712 | 0.015 |
| Same as above, 2.4 epochs | 0.741 | 0.798 | 0.735 | 0.027 |
| Same as above, 3.6 epochs | 0.744 | 0.802 | 0.740 | 0.026 |
| Same as above, 3.6 epochs, Lovász loss added in the later part | **0.810** | **0.810** | 0.742 | 0.000 |
| Per-class proportions within each 4×4 cell (sub-pixel information), 0.6 epochs | 0.891 | 0.891 | 0.852 | 0.000 |

- "Perfect semantics, ordinary detail" gives 0.80–0.81, **right at the edge of the target**; a real model additionally incurs the semantic errors and the dust / fog loss.
- To pass 0.8, X has to rise from 0.74 to about 0.76 or more. This depends on the model learning sub-pixel detail from the image by itself (denoted ψ below: the fraction recovered of the gap between 0.74 and 0.85–0.90), and on the semantic errors being small.
- With 4 times the amount of training, X rises only from 0.712 to 0.735, while the false-alarm rate rises from 10% to 25%; another 50% only reaches 0.740, so this small network has saturated.
- Where the score is lost: objects smaller than 50 px (5% of the total) have an IoU of only 0.01 and are effectively out of reach; the gain has to come from medium-sized objects of 200–20000 px, 0.02–0.05 more on each.

### 1.4 Post-processing (what was measured to work and not to work)

- **Effective: a "minimum predicted area" per class**; below the threshold the class is removed from that image. 2-fold cross-validation: 0.767 → 0.799, 0.740 → 0.812.
- **Effective: Lovász loss**. At the same detail quality it reaches 0.810 without post-processing (cross-entropy needs post-processing to get 0.802). The drop of the false-alarm rate to 0 is partly an artefact of the probe design (the input already reveals which classes are present), so the simulation does not credit it in full.
- **Not effective: per-class logit offsets**. Under cross-validation the score drops instead (0.788 → 0.774); not adopted.
- **Unconfirmed: ensemble**. Averaging two probe models gives 0.788 after post-processing, the better single model gives 0.787; the simulation only grants an assumed gain of 0–0.025.

### 1.5 Structure of the test set and dust / fog

- 4000–4799: 200 images for each of the four seen weather types; **4800–4899 are dust, 4900–4999 are fog** (200 images in total, 20%).
- Test images in seen weather are as close to train as train images are to each other.
- Physically based dust / fog synthesis from monocular depth (I = J·t + A·(1 − t)), with parameters fitted to the statistics of the test images (images only, no labels).
- Relative loss on the synthetic dust / fog validation: without dust / fog training, dust −6.9%, fog −10.1%; with dust / fog augmentation **−2.8%, −5.8%**, normal weather unaffected. The detail-recovery step itself is almost unaffected (−1.1%, −0.4%).

### 1.6 Semantic generalisation (the most important new finding)

- **Some classes are "specific objects" rather than object types.** Class 15 is the roofs of a few specific houses: of two roof sections of the same material on the same building, one is class 15 and the other is class 0. Class 14 is specific trees; the remaining trees are class 1. Local appearance cannot tell them apart; the surrounding scene is needed to recognise "which object it is".
- Balanced linear probe on frozen features: the recall of classes 14, 15 is 0.87, 0.92 on the training set but only 0.53, 0.47 on the validation set.
- Fine-tuned ResNet34 (half resolution, 30 epochs, predicting the class of each 8×8 cell):

| | Region accuracy | Region mIoU | Class 14 | Class 15 | Class 10 | Class 8 |
|---|---|---|---|---|---|---|
| Training views | 0.948 | 0.820 | 0.885 | 0.668 | 0.903 | 0.760 |
| Validation views | 0.881 | 0.585 | 0.206 | 0.058 | 0.391 | 0.410 |

- The validation score rises by only 0.013 after epoch 14 (0.570 → 0.583 at epoch 30) while the training loss keeps falling: this is mainly a generalisation problem, not insufficient training.
- **Which levers work (also measured on CPU):**

| Semantic stage | Validation region mIoU | Training views | Class 14 / 15 | End-to-end score |
|---|---|---|---|---|
| ResNet34 | 0.585 | 0.820 | 0.21 / 0.06 | 0.619 |
| ResNet34 + strong augmentation (random scaling) | 0.585 | 0.773 | 0.20 / 0.07 | – |
| Fine-tuned DINOv2 ViT-S + strong augmentation | **0.663** | 0.816 | 0.29 / 0.12 | **0.662** |
| Frozen DINOv2 + retrieval-based label transfer (no training) | 0.425 (patch) | – | 0.08 / 0.07 | – |

  Augmentation does not help; switching to a backbone with stronger pre-training and global attention helps; retrieval does not help.
- The three measured points lie almost on a line: **end-to-end X ≈ 0.74 − 0.65 × (1 − validation region mIoU)**. For the semantic loss to be below 0.07, the validation region mIoU of the semantic stage has to reach 0.89.
- **The true end-to-end score (no oracle input of any kind): 0.62 (ResNet34), 0.66 (DINOv2)**; converted to the training-set composition, 0.60, 0.64. With correct semantics the same detail network gives 0.81, so the gap comes entirely from semantics.
- This also explains the leaderboard: 1st place, with 45 submissions, is at 0.752.
- The scene has no repeated views to exploit (the median agreement between each mask and its most similar other mask is only 68%).

### 1.7 Other facts that affect the approach

- The R and B channels of the files are swapped; the array returned by `cv2.imread`, used directly as RGB, gives the natural colours.
- The classes are "scene object types" rather than high-level semantics (e.g. some roofs are class 15, the rest fall under class 0), so the whole backbone has to be fine-tuned; frozen DINOv2 features only reach 0.563.
- The original validation split has p = 0.689, which is easier than the training set as a whole (0.736); the score is overestimated by about 0.014.
- The API reports a daily submission limit of 10 (the screenshot in the assignment handout shows 5; 5 is taken as the limit).

## 2. Method (v4: semantics first)

### 2.1 Data and validation

- No downscaling. The semantic branch sees the **whole image** (recognising a specific object needs the context of the full scene; small crops cut the cues away); the detail branch works at native resolution. Validation and inference use the full 800×600 image.
- **5-fold block-wise cross-validation** (each block is 20 consecutive frames, stratified by weather). All 4000 images get out-of-fold predictions, the class composition of the score matches the training set, and the post-processing thresholds are tuned on these as well.
- Recorded at every evaluation: score, X, FA, miss rate, per-class IoU, and the score on the synthetic dust / fog validation.
- Augmentation: horizontal flip, brightness / gamma / per-channel gain, depth-based dust / fog synthesis (probability 0.3–0.4). The semantic branch additionally uses random scale-and-crop against overfitting; the detail branch uses no operation that resamples the mask.
- The gap between training and validation is checked at every evaluation, especially for classes 4, 5, 8, 10, 14, 15.

### 2.2 Model (two stages: semantics + detail)

1. **Semantic stage**: whole image (half resolution or full resolution) → class of each 8×8 cell. First choice is a fine-tuned DINOv2 / DINOv3 ViT-B/L (measured on CPU, ViT-S is already clearly better than ResNet34), second choice ConvNeXt-B/L IN-22k; combined with drop-path, weight decay, EMA. This stage is cheap (low-resolution output), so several backbones can be tried.
2. **Detail stage**: full-resolution image + output of the semantic stage → pixel-level result. A small U-Net with stride 1, trained on the out-of-fold predictions of the semantic stage so that it learns to correct the errors of the semantic stage.
3. Ensemble: 3–5 models for the semantic stage (different backbones / folds), 2 for the detail stage.

Fallback: a single full-resolution model (input upscaled 2 times + stride-1 branch), i.e. the main design of the previous version.

### 2.3 Loss and training

- Cross-entropy + per-image Lovász-softmax (computed over all 16 classes, matching the competition score, and also penalising false alarms; `code/losses.py`). Rare classes are up-weighted in the semantic stage.
- AdamW, a smaller learning rate for the encoder, cosine schedule, weight EMA, mixed precision.
- A short schedule (about 40 epochs) is used first to pass the gates, then the full schedule (about 150 epochs) is run.

### 2.4 Inference and decoding

- Horizontal-flip test-time augmentation (TTA); probabilities averaged over 4–5 models.
- Per-class min-area threshold (tuned on the out-of-fold predictions).
- Masks are output at the original resolution; `code/submission.py` uses the `rle_encode` of the competition's reference script unchanged and runs the pre-submission checks (1000 rows, 17 columns, matching file names, RLE decodable back to the mask, size equal to the original image). Unit tests exist.

### 2.5 Options requiring an explicit decision (off by default)

- Pseudo-labelling the test images and then fine-tuning. The test set is another 1000 views of the same scene, which could help materially with "recognising the specific object", but the effect has not been measured.

## 3. Timeline and gates

Total GPU requirement is about 45 hours. **Precondition: the GPU is currently fully occupied by another process (100%, 30.4 / 32.6 GB) and has to be freed first.**

| Date | Work | GPU | Gate (all scores at training-set composition, after post-processing) |
|---|---|---|---|
| 12/5 | Build the data / model / train / evaluate / infer modules; run the semantic stage on a short schedule with one strong backbone | 2 h | **Gate 0**: pipeline correct, CSV passes the self-check. **Gate 1 (semantic generalisation)**: only a validation region mIoU ≥ 0.85 makes going for 0.8 worthwhile (on CPU ResNet34 is 0.585, DINOv2 ViT-S is 0.663); at < 0.75 the target changes to ranking |
| 12/6 | Attach the detail stage; first end-to-end score; 1 submission for calibration | 4 h | **Gate 2**: end-to-end ≥ 0.76, and gap between LB and the local estimate ≤ 0.03 |
| 12/7–12/8 | Comparison of backbones and augmentations, synthetic dust / fog validation | 10 h | **Gate 3**: ≥ 0.80, relative loss on synthetic dust / fog ≤ 4% / 7%. 2nd submission |
| 12/9–12/11 | Remaining folds, retraining on all data, ensemble | 28 h | **Gate 4**: ensemble ≥ 0.84 → probability of reaching the target ≥ 91%. 2–3 submissions |
| 12/12 | The report, figures, code clean-up, packaging | – | – |
| 12/13 | Buffer; choose the final submission before 23:59 | 1 h | – |

The thresholds of gates 1, 2 are a judgement based on the probe results, not a simulation result. Every experiment is recorded in `docs/experiments.md`; every submission records time, file, commit, local score, LB score; at least 1 submission of the daily quota is kept in reserve.

## 4. Confidence estimate

### 4.1 Model

    X      = X_L + ψ·(X_U − X_L) − c_sem + d_ens
    V      = (1 − p)·(1 − FA) + p·X                     (score on seen weather)
    LB     = V + shift − (dust images·P_dust + fog images·P_fog) / 800 + sampling error
             then apply: public-split scenario, scoring-algorithm scenario, execution failure

| Source of error | Distribution (v3 baseline) | Basis |
|---|---|---|
| p | Normal(0.736, 0.02) | Measured (4000 images); the standard deviation comes from the differences between flight segments |
| X_L | Normal(0.741, 0.008) | Measured (table 1.3, third and fourth rows) |
| X_U | Uniform(0.852, 0.902) | Measured 0.852 + assumed a further 0–0.05 from long training |
| ψ | Beta(2.5, 2.5), mean 0.5 | **Assumed**. The small 0.48M network saturates at X ≈ 0.74 and cannot represent a large model |
| c_sem (semantic error of a real model) | Tri(0.04, 0.09, 0.18) | **Measured relation** c_sem = 0.65 × (1 − validation region mIoU); **assumed** region mIoU of a GPU-scale semantic stage of 0.72 / 0.86 / 0.94 (low / mode / high); measured on CPU 0.585, 0.663 |
| d_ens (ensemble / TTA) | Tri(0, 0.010, 0.025) | **Assumed**; no gain seen in the CPU tests |
| FA (after post-processing) | Tri(0.015, 0.035, 0.06) | Measured: 0.015–0.027 with correct semantics, 0.041 end-to-end |
| shift (seen weather validation→test) | Normal(−0.005, 0.008) | Measured similarity + a small loss kept in reserve |
| P_dust, P_fog | Tri(0.01, 0.03, 0.10), Tri(0.02, 0.06, 0.18) | Measured on synthetic dust / fog, then widened (synthetic and real differ) |
| public split | random 50%, private = dust / fog 40%, private = first 200 images 10% | Assumed |
| Scoring algorithm | per-image 90%; if dataset-level, +0.04–0.10 | Rule text + measured gap between the two algorithms |
| Execution failure | 8%, loss Tri(0.01, 0.03, 0.08) | Assumed |

### 4.2 Results (400,000 simulation runs)

Bottom-up model:

| Version | P(LB > 0.8) | LB median | 5%–95% |
|---|---|---|---|
| v1: single strong full-resolution model, argmax | 4% | 0.718 | 0.651–0.794 |
| v2: + dust / fog augmentation + min-area rule | 11% | 0.750 | 0.687–0.823 |
| **v3 / v4: + detail design + Lovász + ensemble** | **23%** | 0.771 | 0.708–0.844 |
| Pessimistic (ψ mean 0.36, mode of the semantic region mIoU 0.82) | 6% | 0.730 | 0.665–0.805 |
| Optimistic (ψ mean 0.58, mode of the semantic region mIoU 0.91) | 56% | 0.805 | 0.753–0.873 |

v4 shifts the emphasis to semantics, but its effect has not been measured, so it is not given a separate, higher probability.

Second estimate, leaderboard-anchored (`code/analysis/monte_carlo_lb.py`): LB = the current leader's 0.752 + the advantage of this plan over an "unknown but strong student approach".

| Source of advantage | Mean | Basis |
|---|---|---|
| False-alarm control (Lovász + min-area rule) | +0.024 | Measured false-alarm rate: argmax 0.07–0.26, after post-processing 0.015–0.04 |
| Dust / fog augmentation | +0.003 | Measured on synthetic dust / fog; assumed a 30% chance that the leader did it too |
| Model quality (X higher by 0.015 ± 0.03) | +0.011 | **Judgement** |

| Assumption on the model-quality advantage | P(LB > 0.8) | LB median |
|---|---|---|
| X higher by 0.015 (baseline) | **32%** | 0.787 |
| Same as 1st place | 19% | 0.776 |
| X higher by 0.04 | 58% | 0.806 |

Other thresholds: P(LB > 0.752) is 71% (bottom-up) and 89% (leaderboard-anchored); P(LB > 0.78) is 41% and 60%. Figure: `fig/mc_plan_v3.png`.

### 4.3 What decides success or failure

- Rank correlation with LB: X +0.77; dust / fog and false alarms are all within ±0.07. **The uncertainty lies almost entirely in the X of seen weather**, and X depends mainly on semantic generalisation.
- Grouped by the final validation score (which is exactly what the gates measure):

| Final validation score | Prior probability | P(LB > 0.8) |
|---|---|---|
| < 0.80 | 71% | 8% |
| ≥ 0.82 | 11% | 87% |
| ≥ 0.83 | 6% | 93% |
| **≥ 0.84** | 3% | **96%** (pessimistic 91%, optimistic 98%) |

### 4.4 Limitations of this estimate

- How high the validation region mIoU of a GPU-scale semantic stage can go is a judgement, not a measurement; the conclusion is very sensitive to it (6%–56%). The leaderboard-anchored estimate does not need this assumption and gives 32%. Taken together, one quarter to one third is currently the most defensible range.
- The anchors come from 400 validation images (20 blocks), with large differences between blocks; the actual error of X_L may be larger than 0.008.
- The organisers' scoring code is not public; if its implementation details differ from the reproduced version, the calibration submission of gate 0 will show it.

## 5. Risks and open decisions

| Risk | Handling |
|---|---|
| GPU occupied | Must be freed first; the schedule assumes it is available from 12/5. Alternative: the free GPU of Kaggle Notebooks can run gates 0–1 (off by default; requires an explicit decision; it uses the account's weekly GPU quota) |
| Insufficient semantic generalisation (specific object classes) | Detectable at gate 1 (about 2 GPU hours); the countermeasures are whole-image context, a strong backbone, strong augmentation, ensemble, pseudo-labelling (off by default; requires an explicit decision) |
| Detail cannot be learned | Gates 2–3; ablation of the detail stage |
| Real dust / fog is more severe than the synthetic version | The synthesis parameter ranges have already been widened; optional pseudo-labelling (off by default; requires an explicit decision) |
| The competition score is misunderstood | Gate 0 calibration |
| Rules §8 says the final grade is based on private, the assignment handout says 0.8 × public + 0.2 × private | If private is exactly the 200 dust / fog images, dust / fog becomes far more important; to be confirmed with the teaching assistants |

Open decisions:

1. When the GPU is available.
2. Whether gate 0 may use 1 submission for calibration.
3. Whether pseudo-labelling of the test images is allowed. In addition, the current dust / fog synthesis parameters were fitted to statistics of the test images (no labels); this needs to be confirmed as acceptable.

## 6. Mapping of deliverables

| Grading item | Source |
|---|---|
| The report: data analysis and preprocessing (15%) | `docs/experiments.md` A1, A2, A4; figures produced by `code/analysis/eda_stats.py` |
| The report: model and training (20%) | Section 2 of this document; training logs and curves saved in `fig/` |
| The report: experiment comparison and error analysis (15%) | Experiment record table; decomposition into X / FA / per-class IoU; dust / fog ablation |
| Code (30%) | `code/` is modular (data / model / train / evaluate / infer / submission); figures are produced at run time |
| Ranking (20%) | Valid submission + above the baseline + top 20 + top 10 |

## 7. Execution-stage update (2026-12-06 14:30)

Source of the numbers: section B of `docs/experiments.md`; estimates: `code/analysis/monte_carlo_exec.py`, `plan/mc_params_exec.json`, `logs/mc_exec_1206c.log`, `fig/mc_exec.png`.

### 7.1 Measured results (fold 4 validation, 800 images)

| Model | validation | + min-area rule |
|---|---|---|
| B1: ViT-B/16 (DINOv3), 30 epochs | 0.746 | 0.749 |
| B5: B1 + OHEM | 0.743 | – (not adopted) |
| B2: ViT-B, ViT input scale 1.5× | 0.761 | 0.761 |
| B4: ViT-B + ConvNeXt-T high-resolution branch | 0.760 | 0.762 |
| B3: ViT-L/16, 30 epochs | 0.764 | 0.765 |
| B3 + multi-scale TTA | 0.772 | – |
| **B6: ViT-B, 80 epochs** | **0.784** | 0.786 |
| B6 + multi-scale TTA | 0.789 | – |
| B6 ×3 + B3 ×1.5 + B2 + B4, multi-scale TTA | 0.792 | 0.792 |
| B7: B3 fine-tuned for 12 more epochs at ViT input scale 1.5× | 0.787 | 0.788 |
| B7 + multi-scale TTA | 0.792 | – |
| B6 + B7, each with its own multi-scale TTA (submission file S3, not yet submitted) | 0.798 | 0.799 |
| B8: B1 with the encoder learning rate doubled | 0.752 | 0.755 |
| **B9: ViT-L/16, 80 epochs** | **0.799** | 0.800 |
| **B9 + multi-scale TTA** | **0.806** | – |
| B9 + B7 + B6, each with its own multi-scale TTA | 0.806 | 0.806 |

- The two-stage design of the planning stage was replaced by a single end-to-end model (ViT semantic branch + full-resolution detail branch + stride-1 decoder).
- **Training length is the largest lever**: the same model going from 30 → 80 epochs gains 0.038, more than a larger backbone (+0.018), an enlarged input (+0.015) or an ensemble (+0.003).
- Multi-scale TTA (changing only the input scale of the ViT branch) gives +0.005 to +0.008 on a single model, with no retraining.
- Extending ViT-L to 80 epochs likewise gains 0.035; but the validation curve is flat after epoch 60, so there is little room for further lengthening at 1× input.
- Training at 1× first, then fine-tuning for 12 epochs at ViT input scale 1.5× (progressive enlargement): +0.023 on the ViT-L 30-epoch model.
- An ensemble helps only when its members are of similar strength: B6 + B7 gains 0.007; adding B6 and B7 to the stronger B9 gives +0.000.
- **Calibration submission S1: validation 0.749 → public LB 0.7097, a gap of −0.039.** The gap assumed at the planning stage was −0.005 ± 0.008. The class presence rate is the same on validation and test; the gap comes from the test views themselves being harder.
- Gate check: gate 0 passed; gate 1 close (region mIoU 0.847, threshold 0.85); gate 2 meets the score, but the LB gap is 0.039 > 0.03.

### 7.2 Where the loss is

- B3: 61.7% of the wrong pixels lie right next to a class boundary; keeping only the errors within 2 px of a boundary, the score is already down to 0.797.
- Targets with area < 50 px make up 4% of the cells, with IoU 0.02–0.04 and a loss of about 0.04. They are occluded objects of which only fragments are visible, and are almost impossible to predict.
- B6 relative to B1: keeping only the semantic errors 0.867 → 0.901, keeping only the detail errors 0.845 → 0.859. Long training mainly improves the semantics.

### 7.3 Revised estimate (400,000 simulations)

    LB = current validation 0.806 + overlap discount × Σ(gains not yet realised) + gains that act only on test + (validation→LB gap −0.039 ± 0.010)

| Scenario | Median final validation | Median LB | 5%–95% | P(LB > 0.80) | P(LB > 0.78) | P(above the current leader 0.752) |
|---|---|---|---|---|---|---|
| Current route (1.5× fine-tune, random-scale augmentation, longer schedule, ensemble, all data) | 0.822 | 0.789 | 0.769–0.809 | **19%** | 77% | 99.9% |
| Same as above + test pseudo-labelling (off by default; requires an explicit decision; the effect is assumed) | 0.822 | 0.800 | 0.778–0.822 | **50%** | 93% | 100% |

- Evolution of the estimate: at 07:10, with 0.792 as the baseline, it was 8% / 29%; after B9 pushed the baseline to 0.806 it is 19% / 50%. Among the gains not yet realised, only the "1.5× fine-tune" has measured support (+0.020 on an under-trained model); the rest are assumed.
- Within two hours this estimate went from "about 0%" to 8%, because we had originally assumed the gain from "longer training" to be +0.005, while the measured value is +0.038. This also shows that the items marked "assumed" in the simulation can be far off; the table above has to be read the same way.
- The three items not yet measured that affect the conclusion most: how much B9 gains from the 1.5× fine-tune (queued); whether random-scale augmentation works under long training (queued); whether the validation→LB gap is still 0.039 for a strong model (there is currently only one calibration point, and it was measured with a weaker model).
- LB > 0.80 requires a final validation ≥ about 0.84.

### 7.4 Next

1. Running / queued (fold 4): B6 with the 1.5× fine-tune (running), B9 with the 1.5× fine-tune, ViT-B 80 epochs + random-scale augmentation, B6 with the 1.5× fine-tune plus scale jitter, ViT-B 160 epochs.
2. Fix the final configuration from the results and train the final model (all 4000 images + at least one fold for validation), with ensemble + multi-scale TTA + min-area rule.
3. Every submission is decided explicitly beforehand; at least 1 submission of the daily quota is kept in reserve. Next: submit once more with a strong model as soon as possible to obtain a second calibration point.
4. Open decision: whether pseudo-labelling of the test images is allowed (the effect has not been measured and is not guaranteed).


## 8. Update (2026-12-06 17:40): the result of S4, and an assessment of the 0.90 target

Source of the numbers: `docs/experiments.md` (B9–B11, S4), `logs/mc_exec_1206d.log`.

### 8.1 Current best

- B11: ViT-L/16 (DINOv3) trained at 1× for 80 epochs, then fine-tuned for 12 epochs at ViT input scale 1.5×. Validation 0.8139; with multi-scale TTA 0.8168; with the min-area rule 0.8177.
- **Submission S4: public LB 0.78181** (1st place at the time of submission, 2nd place 0.75565). The validation → LB gap is −0.036, consistent with the −0.039 of S1.
- Ensemble: no help when a member is weaker than the strongest model by 0.01 or more (B11 + B10 0.8153, B11 ×2 + B9 + B10 0.8170).

### 8.2 Revised estimate (400,000 simulations, baseline 0.8177, gap −0.0365 ± 0.005)

| Scenario | Median LB | 5%–95% | P(LB > 0.80) | P(LB > 0.85) | P(LB > 0.90) |
|---|---|---|---|---|---|
| Current route (random-scale augmentation, longer schedule, ensemble of equal-strength models, all data) | 0.796 | 0.784–0.808 | 28% | 0% | 0% |
| Same as above + test pseudo-labelling (off by default; requires an explicit decision; the effect is assumed) | 0.807 | 0.792–0.822 | 77% | 0% | 0% |

### 8.3 The 0.90 target: currently no route with measured support

- LB 0.90 requires a validation of about 0.94. It is now 0.818.
- Using the ground truth shifted by 1 px as the prediction gives only 0.814; smoothing the ground truth with a 3×3 majority vote gives only 0.878 (section 1.2). 0.90 amounts to requiring almost every boundary to be pixel-accurate while the semantics are entirely correct.
- Error decomposition of B11: 0.870 with the semantics entirely correct, 0.931 with the detail entirely correct. From B1 to B11, the "semantics entirely correct" column rose only from 0.845 to 0.870; almost all the improvements made so far improved only the semantics, and the detail error has not moved.
- Even the training-set images themselves (which the model has been trained on for 92 epochs) reach only 0.855.
- Targets with area < 200 px cost 0.064, with IoU 0.06 and 0.32; they are occluded objects of which only fragments are visible.
- The best of the other teams on the leaderboard is 0.756.

### 8.4 Results of the checks (2026-12-06 18:15)

Five checks were run on the question "can the detail error be reduced substantially" (the paragraphs after B11 in `docs/experiments.md`):

| Check | Result |
|---|---|
| Where the error is (`code/analysis/detail_regions.py`) | 65% of the wrong pixels are in the "speckle region" (leaves interleaved pixel by pixel with the class behind them, 14.5% of the pixels). Speckle region entirely correct → validation 0.94; everything else entirely correct, keeping only the speckle-region errors → 0.862. |
| Can it be learned on images seen in training | No. After 92 epochs of training, the interior error rate on training images is 0.1%, while the speckle region is still at 11.2% (validation 12.9%). |
| More capacity at native resolution (B12: frozen trunk + a refinement head of 4 residual blocks) | +0.000, and the training-set score does not move either. |
| Expected-IoU decoding (no retraining) | +0.002. |
| Memorisation test: the refinement head on only 64 images, no augmentation, each image seen 80 times | The score on these 64 images goes only from 0.845 to 0.878, and validation drops slightly. Speckle can only be memorised by rote; no generalisable regularity is learned. |

In addition: the speckle error rate rises as the local image contrast falls (36% in blurred areas, 12% in ordinary areas); random-scale augmentation is still 0.010 behind at epoch 36 (training in progress); the boundary-correction methods in the literature gain around 1 percentage point.

### 8.5 Conclusion

- **Reaching 0.90 requires the error rate of the speckle region to fall from 13% to about 3% or less** (LB 0.90 ≈ validation 0.94 ≈ speckle region almost entirely correct). No experiment so far has moved this number: not a larger backbone, longer training, an enlarged input, more capacity at native resolution, or a different decoding. The model cannot learn these pixels even on images seen in training; the most likely explanation is that a single image (after blur and weather effects) does not carry enough information to determine them. This point is an inference, not something measured directly.
- Therefore **there is no plan that can reach 0.90**; the simulated probability is 0%. This is a conclusion drawn from measurements, not a conservative estimate.
- The routes that still have measured support, and their upper bounds:

| Step | Basis | Expected LB |
|---|---|---|
| Current (S4) | Measured | 0.782 |
| Ensemble of a second ViT-L of equal strength (validation fold 0) with the S4 model | Equal-strength ensemble measured at +0.003 to +0.007; it also sees 800 more images | +0.005 to +0.012 |
| Expected-IoU decoding | validation +0.002 | +0.002 |
| Retrain on all 4000 images | Assumed | +0 to +0.01 |
| Larger backbone (DINOv3 ViT-H+, weights available in timm) | ViT-B → ViT-L measured at +0.015; not measured beyond that | +0 to +0.01 |
| Test pseudo-labelling (off by default; requires an explicit decision) | Assumed | +0 to +0.025 |

  Combined median about 0.80, optimistic about 0.82. **0.80–0.82 is the upper bound on this dataset that we can support with evidence.**

## 9. Update (2026-12-07 11:00): self-training, expected-IoU decoding, and a re-check of 0.90

### 9.1 Current best

- **S5e: public LB 0.78707** (1st place; 2nd place 0.75565), validation 0.8214. The model is ViT-L/16 (80 epochs → 1.5× fine-tune for 12 epochs → pseudo-label fine-tune for 6 epochs); inference uses flip + multi-scale TTA + expected-IoU decoding.
- The gain of every step is consistent between validation and LB:

| Step | validation | public LB |
|---|---|---|
| S4: B11 + multi-scale TTA + min-area rule | 0.8177 | 0.78181 |
| S5: + self-training (pseudo-labels of the test and validation images) | 0.8189 | 0.78433 |
| S5e: + expected-IoU decoding (replacing the min-area rule) | 0.8214 | 0.78707 |

### 9.2 Re-check of 0.90 (two items added on 12/07)

1. **Oracle test of the speckle labels** (`code/analysis/speckle_oracle.py`): the classifier is told the true local class proportions and is then trained on the true labels of half of the same image; even so, from the local 7×7 image it classifies only 87.2% of the speckle pixels in the other half correctly, the same as the network's 87.6%; recalibrating the network output on the same image with the true labels reaches only 89.5%. This is the most direct evidence so far: the class of a speckle pixel cannot be determined from the local appearance of the image.
2. **Source of the gap between validation and LB**: the fraction of classes predicted per image on test (0.683) is the same as on validation (0.678), so the gap is not caused by the class presence rate; model confidence is lower in three segments of test - 4200–4399, 4600–4799 and fog - while the dust segment is on a par with validation.

Together with the five in §8.4, all seven checks point the same way. **The conclusion is unchanged: there is no plan that can reach 0.90.** Reaching 0.90 requires the speckle-region error rate to fall from 13% to about 3%, while even an oracle that can see the true labels only gets to 10–13%.

### 9.3 Steps still running that have measured support

| Step | Basis | Expected LB |
|---|---|---|
| Current (S5e) | Measured | 0.787 |
| Retrain on all 4000 images + pseudo-label fine-tune (running, finishes in the afternoon of 12/07) | 25% more labelled data; cannot be validated locally, can only be confirmed by the LB | +0 to +0.008 |
| All-data model × 2 (different seeds) + fold 4 model ensemble (queued, finishes in the early hours of 12/08) | Equal-strength ensemble measured at +0.003 to +0.007 | +0.003 to +0.007 |

Combined median about 0.795, optimistic about 0.80. Ruled out: the larger backbone ViT-H+ (32 GB of memory is not enough), random-scale augmentation (−0.004), a native-resolution refinement head (+0.000), repeated views of the same scene (they do not exist).

### 9.4 Result of the all-data model (2026-12-07 14:05)

| Submission | Method | public LB |
|---|---|---|
| S5e | fold 4 model (3200 images) + self-training + expected-IoU decoding | 0.78707 |
| **S6** | **Same method, trained on all 4000 images** | **0.79515** |
| S7 | Ensemble of the S6 model + the S5e model | 0.79475 |

- 800 more labelled images give +0.008, the largest single-step gain since 12/06; an ensemble with the weaker fold 4 model does not help.
- The all-data model with a second seed (`vitl_e80_all_s1`) was cancelled in the afternoon of 12/07, and the GPU time was given to the 2× resolution experiments instead (§9.5); the +0.003 to +0.007 of an equal-strength ensemble was therefore not measured.
- Revised expectation: around 0.80. The conclusion on 0.90 is unchanged (§9.2).

### 9.5 2× resolution fine-tune (2026-12-07 21:45)

| Submission / experiment | Method | validation | public LB |
|---|---|---|---|
| B14 | fold 4: B11 → fine-tuned for 6 more epochs at ViT input scale 2.0× (batch size 4) | 0.8201 (multi-scale 0.8212) | – |
| Control (batch size 8) | Likewise fine-tuned for 6 more epochs, staying at 1.5× | 0.8150 | – |
| Control (batch size 4, B14c) | Same as above, batch size 4 | 0.8152 | – |
| **S8** | **The S6 model → fine-tuned for 6 more epochs at 2.0× + pseudo-labels** | none (all data) | **0.79695** |

- The net effect of 2× is +0.005 on validation (the two controls agree; the batch size has no effect) and +0.0018 on the LB (S6 → S8). The gain on the LB is smaller; a possible reason: S6 had already been through one round of pseudo-label fine-tuning, so the marginal benefit of fine-tuning again is lower. This point was not verified separately.
- The inference scales add only +0.001 on the 2× model (+0.003 on the 1.5× model); the benefit of resolution saturates around 2×, so 2.5× is not run.
- Running: 2× fine-tune for 12 epochs on fold 4 (`vitl_s20ft12_f4`, finishes around 1 a.m. on 12/08). The 6-epoch curve was still rising when it ended (0.8156 → 0.8170 → 0.8201). If 12 epochs is clearly better than 0.8201, the 2× stage of the all-data model is redone with 12 epochs and submitted.
- `--compile` runs out of memory at 2×, batch size 4; the 2× experiments do not use it.

Current best: **S8, public LB 0.79695** (1st place; 2nd place 0.76876). The final result is expected to land around 0.80. **The conclusion on 0.90 is unchanged (§9.2): there is no route with measured support.**

### 9.6 Correction: speckle is not irreducible error; the final design is decided in stages (2026-12-08 00:20)

**Correction.** §8.4 and §9.2 called the speckle region "uncorrectable". The investigation on the evening of 12/07 (`docs/experiments.md`, "Re-investigation of the speckle-region bottleneck") shows: the labels are a deterministic function of the image (noise floor ≤ 2–4%, currently 11–13%), the model can represent them (4 images can be memorised down to 0.8%), the fusion does not lose information, and temporal information does not help. The "arrangement error" has already fallen from 14.8% to 11.0%; the means that worked are long training (−2.6 percentage points), a high-resolution convolutional branch (−1.2) and a higher resolution (−0.5 / −0.3). So speckle is "not yet solved", and the learnable floor is unknown.

**Staged plan.** The result of each stage decides the settings of the next; the adoption thresholds are fixed in advance (the noise of a single experiment is about ±0.003).

| Stage | Experiment (fold 4) | Compared with | Adoption condition | Affects the next step |
|---|---|---|---|---|
| 0 (running) | ViT-L 2× fine-tune, 12 epochs | 6 epochs: 0.8201 | ≥ 0.8221 | Decides the length of the 2× stage of the final pipeline |
| 1 | ViT-B + high-resolution ConvNeXt branch, 80 epochs (`vitb_cnn_e80_f4`, about 4.3 hours) | B6 (no branch, 80 epochs): 0.7835, arrangement error 12.2% | ≥ 0.7885 | Which architecture stage 2 uses |
| 2 | The architecture chosen in stage 1 trained for 120 epochs (`scripts/stage2_epochs.sh` selects automatically from the stage 1 result; 3.2 or 6.5 hours) | 80 epochs of the same architecture | Gain ≥ 0.004 | Number of epochs in stage 3 |
| 3 | Move the adopted changes to ViT-L (80 or 120 epochs → 1.5× → 2×; at most about 15 hours). Skipped if neither stage 1 nor stage 2 is adopted | B9 0.7988 / B11 0.8139 / B14 0.8201 | The later fine-tuning continues only if the 1× stage is ≥ 0.004 above B9 | Final design |
| 4 | Train the all-data model with the final design and submit | S8: LB 0.79695 | – | – |
| 5 | Second seed of the same design, submitted as an ensemble with the stage 4 model | LB of stage 4 | – | – |

- The second-seed all-data model moves to stage 5: find the best design first and then train, rather than running the old settings first.
- Epochs are tested up to 120 first (160 is not tested).
- If stage 3 shows that the arrangement error still falls with high-resolution capacity, then consider deepening the full-resolution path from scratch (currently only a stride-1 branch with 2 convolution layers).
- Time: stages 1–3 finish by the morning of 12/09 at the latest, stage 4 around 12/10, stage 5 around 12/11; deadline 12/13.

**Status of 0.90**: still no route supported by measurements. What differs from before is that the largest piece of the loss (speckle, about 0.12) is no longer judged impossible, but is pending verification.

### 9.7 Adjustment for the GPU deadline (2026-12-08 00:30)

The GPU is available only until the early hours of 12/10. With 12/10 00:00 as the hard stop, about 47 hours remain from now; stage 3 of §9.6 (confirmation of ViT-L on fold 4, at most 15 hours) does not fit and is cancelled. After the adjustment:

| Stage | Experiment | Time | Expected completion | Adoption condition / decision |
|---|---|---|---|---|
| 0 (running) | ViT-L 2× fine-tune, 12 epochs (fold 4) | – | 12/08 01:10 | The 2× stage of the final pipeline is lengthened (2.9 hours more) only if ≥ 0.8221 |
| 1 | ViT-B + high-resolution ConvNeXt branch, 80 epochs (fold 4) | 4.3 h | 12/08 05:30 | Adopt if ≥ 0.7885 (B6: 0.7835); also measure the speckle arrangement error (B6: 12.2%) |
| 1b | Ensemble of B6 + the stage 1 model (fold 4, inference only) | 0.3 h | 12/08 06:00 | Whether an ensemble of two models of different design and similar strength gives a gain → decides the approach of stage 4 |
| 2 | The architecture chosen in stage 1 trained for 120 epochs (fold 4) | 3.2 / 6.5 h | 12/08 09:00 / 12:30 | Adopt if ≥ 0.004 above 80 epochs of the same architecture |
| 3 | **Train the all-data ViT-L directly with the final design** (80 or 120 epochs → 1.5× 12 epochs → pseudo-label 6 epochs → 2× pseudo-label 6 or 12 epochs), submit | 12–21 h | 12/08 21:00 – 12/09 09:30 | No local validation; compared with S8 (0.79695) by LB; S8 is kept as the fallback |
| 4 | Remaining time ≥ one training run of the final design + 4 hours: second seed of the same design, ensembled with the stage 3 and S8 models. Not enough: only the "stage 3 model + S8 model" ensemble (0.5 h inference) | 0.5–15 h | ≤ 12/09 20:00 | Whether the ensemble is submitted depends on the stage 1b result |
| 5 | Finalise the report and the zip (no GPU needed) | – | 12/09 evening | – |

Time to train one all-data model for each design (extrapolated from the measured 12.0 hours of S8): original design 80 epochs 12 h; 120 epochs about 15 h; with the convolutional branch about 16.5 h; with both about 21 h. Enabling `--compile` in the 1× and 1.5× stages (verified to give identical output, 17–27% faster) saves another 1.5–2 hours; the combination with the convolutional branch needs a trial run first to confirm memory.

Differences from §9.6 and their cost:
- The confirmation of ViT-L on fold 4 is cancelled. The conclusions of stages 1 and 2 come from ViT-B, and whether they hold when moved to ViT-L can only be judged by LB; if the LB of the new model is below S8, S8 is the final submission.
- "Deepening the full-resolution path from scratch" is not done (not enough time for another round of diagnostics plus training); it is written into the report as an unfinished direction for improvement.
- A 4-hour buffer is kept; all GPU work ends before 12/09 20:00.

### 9.8 Plan after the time limit was lifted: aim at the stretch target (0.90) and advance stage by stage against the bottleneck (2026-12-08 00:40)

The GPU deadline of §9.7 no longer applies. The only thing that cannot move is the course deadline (Kaggle and the course hand-in, 12/13 23:59); S8 has been submitted and is the fallback at any time.

**What reaching 0.90 requires.** LB 0.90 is roughly equal to validation 0.935. The loss at the current 0.82 splits into three pieces: speckle arrangement error (0.94 if all correct), the validation-to-LB gap of 0.035, and rare-class semantics. So both of the following are needed at once: bring the speckle arrangement error from 11% down to about 3%, and recover most of the test gap. How far we can go between the lower bound of the former (2–4%) and the current state (11%) has not been measured; this is the first question the plan has to answer.

**Track A: speckle arrangement error (the largest piece).** The metric is the "arrangement error" fraction in the validation speckle region (`code/analysis/speckle_decompose.py`), not the total score alone.

| Step | Experiment | Compared with | Judgement |
|---|---|---|---|
| A0 | ViT-B + high-resolution ConvNeXt branch, 80 epochs (`vitb_cnn_e80_f4`) | B6: 0.7835, arrangement error 12.2%; B4 (30 epochs) relative to B1 is −1.2 percentage points | Whether the gain seen at 30 epochs is still there at 80 epochs → decides whether the later screening can be done at 30 epochs |
| A1 | 30-epoch screening (ViT-B, 1–2.5 hours each), one change at a time: (a) deepen the full-resolution path from scratch and train end-to-end; (b) stride-1 pre-trained features (convolutional branch input upscaled 4×); (c) augmentation without resampling (vertical flip, 90° rotation; random scaling breaks the correspondence between pixels and labels, which is why B13 got worse); (d) loss weighted on the speckle region | B1: arrangement error 14.8%; B4: 13.6% | For each item, how much the arrangement error falls; a drop < 0.3 percentage points counts as ineffective |
| A2 | Combine the effective items of A1, 80 epochs | B6: 12.2% | Target ≤ 10%. If the combination does not bring a drop of 1 percentage point, this direction is close to its lower bound; Track A stops and is reported as it is |
| A3 | The A2 design trained for 120 epochs | A2 | Adopted only if the gain is ≥ 0.004 |
| A4 | Data-size curve: the A2 design with 25% / 50% / 100% of the training data | – | Slope of the arrangement error against data size → estimate of the learnable lower bound, and of how much "more data" is worth |
| A5 | Move the final design to ViT-L (1× → 1.5× → 2×), fold 4 | B9 / B11 / B14: 0.7988 / 0.8139 / 0.8201 | Confirm that the ViT-B conclusions hold on ViT-L |

**Track B: the validation-to-LB gap (0.035, fixable in principle).**

| Step | Experiment | Judgement |
|---|---|---|
| B1 | A different split: for each weather, hold out one whole contiguous segment as validation (the model has seen no neighbouring frame of that segment), ViT-B 30 epochs | If the score is about 0.03 below the interleaved split (0.7458), the gap comes from "unseen segments", and we then have a validation that reflects test |
| B2 | Compare generalisation methods on the B1 split: a second round of self-training, masked consistency, the augmentation of (c) | Done only if B1 reproduces the gap |

**Track C: final model.** Train the all-data model with the design adopted by Tracks A and B and submit; afterwards a second seed of the same design and an ensemble. Every milestone is submitted whenever it is a new best.

**Order.** A0 (already queued) → B1 and the A1 screening (all short experiments of 1–2.5 hours, independent of each other; their results together decide A2) → A2 → A3 → A4 / A5 → C.

**Honest expectation.** 0.80 is almost certain; if Track A lowers the arrangement error by 2–3 percentage points, about 0.82–0.83; if Track B holds, another 0.01–0.02. Reaching 0.90 needs the arrangement error down to about 3%, and no experiment so far shows that this is achievable; A2 and A4 are there to answer this, and the results are reported as they are, good or bad.

### 9.9 Experiment plan after re-examining the analysis results (2026-12-08 00:45; replaces the order of §9.6–§9.8)

**1. Where the loss is (ViT-L 2× model, validation 0.8201; `logs/detail_regions_models.log`, `logs/speckle_decompose.log`)**

| Region | Share of pixels | Pixel error rate | Score if this region were all correct | Recoverable score |
|---|---|---|---|---|
| Speckle | 14.5% | 12.6% (arrangement error 11.0%, class error 1.9%) | 0.941 | 0.121 |
| Boundary band | 14.7% | 5.1% | 0.853 | 0.033 |
| Interior | 70.8% | 1.8% | 0.830 | 0.010 |
| validation → LB | – | – | – | 0.035 |

Conversion: every 1 percentage point drop in the speckle error rate gives about +0.009 validation (B1 → B14: error rate 18.1% → 12.9%, score with only the speckle errors kept 0.818 → 0.864).

**2. Which changes actually lowered the arrangement error (measured)**

| Change | Change in arrangement error | Change in validation |
|---|---|---|
| Training 30 → 80 epochs (ViT-B / ViT-L) | −2.6 / −2.6 percentage points | +0.038 / +0.035 |
| High-resolution convolutional branch (ViT-B, 30 epochs) | −1.2 | +0.014 |
| ViT input scale 1.5× (30 epochs from scratch / fine-tune after 80 epochs) | −0.6 / −0.5 | +0.015 / +0.015 |
| ViT input scale 2× fine-tune | −0.3 | +0.005 |
| ViT-B → ViT-L | −0.4 | +0.015 to +0.018 |
| OHEM | −0.2 | −0.003 |
| Random-scaling augmentation (80 epochs) | **+1.4 (worse)** | −0.004 |
| Full-resolution network attached afterwards (refinement head on a frozen main model; dedicated network on 600 images) | 0 | 0 |

**3. What is established (investigation on the evening of 12/07)**

- The labels are not random noise (when the image is unchanged the labels are 96–98% identical), but they are determined by sub-pixel geometry (a camera shift of 0.3 px flips 15–20%). The learnable lower bound was not measured.
- The model can represent pixel-exact speckle (4 images memorised down to 0.8%), but this takes several hundred passes; under normal training even images seen in training are at 11%. This is underfitting, not overfitting.
- Per-pixel information enters only at the last step through the stride-1 branch (2 convolution layers); the fusion does not lose information.
- Data from the same scene does not help: the validation score is the same at 1–2 frames and at 6–10 frames away from a training image; a small network trained on a single image fails on same-scene frames where the camera has moved more.
- Temporal information (pixel level) is ineffective; the upper bound from class-presence information is +0.005; the content difficulty of test is the same as validation.

**4. The judgement that follows**

The speckle arrangement error is "underfitting that is learned very slowly": every effective change is one that "lets the model learn more of the per-pixel correspondence" (longer training, more high-resolution capacity), while augmentation that breaks the per-pixel correspondence makes it worse. What is not yet known is whether it is limited by the **number of training iterations** or by the **amount of data**: the former can be addressed directly by training longer, the latter only by augmentation that does not break the pixel correspondence. This question decides the direction of all later experiments and is cheap to answer, so it goes into the very first group.

**5. Candidate items, ordered by expected gain** (the expected values are extrapolated from the table above, not measured)

| # | Item | Basis | Expected validation gain | Cost (ViT-B) |
|---|---|---|---|---|
| 1 | Longer training, 80 → 120 epochs | 30 → 80 is the largest gain so far; training images are still improving | +0.008 to +0.015 | 3.2 h |
| 2 | High-resolution convolutional branch with long training | +0.014 at 30 epochs | +0.005 to +0.012 | 4.3 h |
| 3 | Augmentation without resampling (vertical flip, 90° rotation) | If limited by the amount of data, this equals several times the local data; the failure of scaling augmentation points to "must not resample" | 0 to +0.02 (most uncertain) | 0.8 h |
| 4 | Stride-1 pre-trained convolutional features | Extension of item 2; the entry point for per-pixel information is currently only 2 convolution layers | +0.003 to +0.010 on top of item 2 | 3–4 h |
| 5 | Recover the validation → LB gap | The gap is not caused by content difficulty | LB +0.003 to +0.010 | Diagnostic first, 0.8 h |
| 6 | Second-seed ensemble | General experience with ensembles of equal strength; not measured in this project | LB +0.003 to +0.007 | Done last |
| 7 | Deepen the full-resolution path from scratch | Attaching it afterwards is ineffective; training from scratch is untested | 0 to +0.008 | 1.5 h |
| 8 | Loss weighting on the speckle region | OHEM gives only −0.2 percentage points | 0 to +0.004 | 0.8 h |

**6. Experiment order and what each step decides** (all ViT-B, fold 4; every experiment measures the arrangement error)

| Step | Experiment | Compared with | What this step decides |
|---|---|---|---|
| 0 (running) | ViT-L 2× fine-tune, 12 epochs | 6 epochs: 0.8201 | Length of the 2× stage of the final pipeline (lengthened only if ≥ 0.8221) |
| 1 | 120 epochs (`vitb_e120_f4`) | B6 (80 epochs): 0.7835, arrangement error 12.2% | Whether all later long training uses 80 or 120; if the gain is still large (≥ 0.008), test longer still |
| 2 | Data-size diagnostic: 25% data × 120 epochs, 50% data × 60 epochs (same number of training iterations as the 100% × 30 epochs of B1) | B1: 0.7458, arrangement error 14.8% | Whether the arrangement error is limited by the number of training iterations or by the amount of data → limited by data: item 3 gets priority and is expanded; limited by training iterations: keep lengthening the training |
| 3 | Convolutional branch, 80 epochs (`vitb_cnn_e80_f4`) | B6 | Whether the convolutional branch is adopted (≥ 0.7885); whether the 30-epoch gain is still there at 80 epochs (decides whether the later 30-epoch screening can be trusted) |
| 4 | Vertical flip + 90° rotation augmentation, 30 epochs | B1 | Adopted or not; interpreted together with the conclusion of step 2 |
| 5 | Contiguous segments as validation, 30 epochs | B1 | Whether the validation → LB gap comes from unseen segments; item 5 is pursued only if this holds |
| 6 | Stride-1 convolutional features, deeper full-resolution path, speckle weighting (30 epochs each) | B1, B4 | Each adopted or not (arrangement error down by ≥ 0.3 percentage points) |
| 7 | Combine the adopted items and train for the length chosen in step 1 | Result of step 1 | Final design; arrangement error target ≤ 10% |
| 8 | Move the final design to ViT-L (fold 4) | B9 / B11 / B14 | Confirm that the conclusions hold on ViT-L |
| 9 | All-data model → submission → second seed of the same design → ensemble → submission | S8: 0.79695 | – |

Steps 1–6 take about 16.5 hours (ending in the early evening of 12/08); steps 7–9 take about 2–3 days depending on the results.

**7. How far from the stretch target (stated plainly)**

If items 1–4 all hold and stack, the arrangement error falls from 11% to roughly 7–8%, validation is about 0.85 and LB about 0.82. Reaching LB 0.90 needs an arrangement error of about 3% and recovery of most of the test gap; no experiment so far shows that this is achievable. The data-size diagnostic of step 2 will give the first quantitative estimate of "how much further it can fall".

### 9.10 Results of steps 1 and 2 and change of order (2026-12-08 06:00)

- **Step 1 (120 epochs)**: 0.7835 → 0.7937 (+0.0102), arrangement error 12.2% → 11.5%. Long training switches to 120 epochs; the gain exceeds +0.008, so longer training is to be tested.
- **Step 2 (data-size diagnostic)**: the arrangement error is 14.7–14.8% at 100% / 50% / 25% of the data (same number of iterations) → **limited by the number of training iterations, not by the amount of data**. The amount of data only affects semantics (class error 3.3% → 4.5%).
- **The order of §9.9 is therefore adjusted**:
  1. New: "decoder learning rate ×3, 30 epochs" (`vitb_lr3_f4`): the 120-epoch curve shows that all the progress happens in the high-learning-rate phase and that the tail is flat; if the arrangement error depends on "number of steps × learning rate", raising the learning rate lets the model learn more in the same time. Adopted if the arrangement error is below 14.8% − 0.3, and the new learning rate is then used to test longer training.
  2. Loss weighting on the speckle region is moved earlier (it also belongs to "learning more in the same number of steps").
  3. Convolutional branch 80 epochs, contiguous-segment validation, stride-1 convolutional features, deeper full-resolution path: order unchanged.
  4. Flip and rotation augmentation moves to the end (it amounts to adding data and is expected to have no effect on the arrangement error; still tested, because it may help semantics).
  5. "Longer training" (160–200 epochs) is scheduled once the learning-rate experiment has a result, and is run with the best settings at that time.

### 9.11 "Amount of training" = number of updates; order adjusted again (2026-12-08 08:30)

- **Learning rate ×3**: ineffective (0.7465 versus 0.7458). **Speckle weighting ×3**: arrangement error −1.1 percentage points but the score only +0.003, which does not count as a verified gain; the arrangement error is not a reliable proxy for the score, so from here on decisions rest on validation and on the "score with only the speckle errors kept".
- **Ruled out**: post-processing that corrects by local colour (matting / CRF type); a sub-pixel offset of the masks relative to the images (< 0.02 px).
- **Batch size 2 (same 30 epochs, same amount of computation): 0.7458 → 0.7659 (+0.020)**, with all three regions improving together. So far the largest single change, and one that costs no extra time.
- **Adjusted order** (the 80-epoch convolutional-branch run, started 1 minute earlier, has been stopped; it is rescheduled after the batch-size conclusion and will be compared using the new batch-size setting):
  1. Batch size 1 × 30 epochs (`vitb_b1_f4`) → decides the batch size.
  2. Batch size 2 × 80 epochs (`vitb_b2_e80_f4`) → whether the gain is still there under long training (against B6 0.7835 and B16 0.7937). If it holds, the training settings of the final model are changed, and 120 epochs is tested as well.
  3. Contiguous-segment validation (the Track B diagnostic, not affected by batch size).
  4. Redo the architecture screening with batch size 2 as the new baseline (0.7659): convolutional branch, stride-1 convolutional features, deeper full-resolution path, flip and rotation augmentation.
  5. Combine → ViT-L → all-data model → submission → second seed.
- If batch size 1 is again clearly better, also test "small crops, more updates" (each update is cheaper).

### 9.12 Conclusions on batch size; underfitting and the generalisation gap are two separate problems (2026-12-08 12:00)

- **Batch size 1**: 0.7684, only 0.0025 above batch size 2 (16% more time) → batch size 2 is adopted; no smaller batch or smaller crop is tested.
- **Batch size 2 × 80 epochs (B21): 0.7965**, 0.013 above batch size 8 × 80 epochs and 0.003 above batch size 8 × 120 epochs while taking 45 minutes less. From here on, every training run from scratch uses batch size 2 × 80 epochs.
- **New reading (`docs/experiments.md`, "Where the gap between training images and validation lies")**:
  - Every approach that "only increases fitting" falls on the same line: for each 0.01 gained on training images, validation gains about 0.006; the gap widens with the amount of training, up to 0.077. Extrapolating along this line does not reach 0.90.
  - Images seen in training still lose 0.124: arrangement error in speckle (10.1%) and very small objects. This is **underfitting** (needs resolution / capacity / architecture).
  - Generalisation gap 0.079: false alarm +0.010, miss +0.032, IoU +0.037, spread evenly over all classes and sizes. These are errors in **recognising the class** (needs backbone, data augmentation, more data, ensemble).
  - Approaches that move the point above the line (measured): ViT-L +0.015, ViT input scale 1.5× +0.008 to 0.015, both together +0.029, 2× +0.033, random scaling +0.018 (but fitting becomes slower).
- **Order of the next steps** (the result of each step decides the next):
  1. Contiguous-segment validation (running) → whether validation is overestimated because of adjacent frames.
  2. Four screenings at batch size 2 × 30 epochs (baseline B19: validation 0.7659, training images 0.815): convolutional branch, stride-1 convolutional features, full-resolution deepening (these three target underfitting), flip / rotation augmentation (targets the generalisation gap). Reading: validation gain ≥ 0.006, or ≥ 0.008 above the line → go on to the next step.
  3. The selected approaches are merged and verified at batch size 2 × 80 epochs (against B21 0.7965); the same step measures the net effect of random scaling at batch size 2 × 80 epochs (approaches that narrow the gap only give a net gain once fitting is sufficient).
  4. ViT-L, fold 4, batch size 2 × 80 epochs, with the designs that passed (against B9 0.7988) → only the first stage is verified; the later 1.5× / 2× / pseudo-label stages reuse the settings already verified.
  5. All-data model (full pipeline) → verify the CSV → submission (submitted only with fold 4 evidence).
  6. Second all-data model (different seed or different design) → ensemble → submission.
- Status of 0.90: no route supported by measurements. With every verified approach stacked, the estimate is validation 0.83–0.85, public LB 0.80–0.82.

### 9.13 The main line and the second model are decided separately (2026-12-08 14:10)

Decision after re-examination: **the main-line model only takes changes already verified at 80 epochs; the other changes go through a separate verification route and, if they pass, are used in the second model.**

- Reasons:
  - What the 30-epoch screening measures is mostly "faster fitting"; this kind of gain shrinks under long training (batch size 2: +0.020 → +0.013) and cannot be taken directly as the gain of the final model.
  - Whatever the other changes turn out to give, the model "S8 pipeline + batch size 2" is needed anyway (submitted on its own, or as an ensemble member), so doing it first is not wasted.
  - The convolutional branch would turn the whole pipeline from about 13 hours into about 25 hours, and its memory use in the 2× stage has not been measured; putting it on the critical path is high risk.
- **Main line M** = the S8 pipeline with the first stage changed to batch size 2. Steps: ViT-L fold 4 verification (`vitl_b2_e80_f4`, against B9 0.7988, threshold +0.006) → if it passes, train the all-data model directly (three stages, settings as in S6 / S8) → verify the CSV → submission. If it does not pass: the main line stays at S8 and the all-data model is not retrained.
- **Design of the second model** (candidates: convolutional branch, full-resolution deepening, flip / rotation augmentation, random scaling, stride-1 convolutional features):
  1. 30-epoch screening (running): validation gain ≥ 0.006, or ≥ 0.008 above the line.
  2. Verification on ViT-B at batch size 2 × 80 epochs (against B21 0.7965): only a gain ≥ 0.006 counts as a pass. The convolutional branch has passed step 1, and `vitb_cnn_b2_e80_f4` is queued.
  3. The changes that pass are merged and verified on ViT-L fold 4 against `vitl_b2_e80_f4`.
  4. The second all-data model is trained with this design and ensembled with M (whether the ensemble is adopted is decided by the fold 4 ensemble score).
  - If no candidate passes step 2: second model = M with a different seed.
- Queue order: full-resolution deepening (running) → `vitl_b2_e80_f4` → flip / rotation augmentation → `vitb_cnn_b2_e80_f4` → stride-1 convolutional features. When `vitl_b2_e80_f4` passes, the all-data model is inserted at the front.
- Estimated time (about 125 GPU hours until the evening of 12/13): verification of M 5.5 + all data 13; verification chain of the second model at most about 20 + all data 13–25; re-running the later stages on fold 4 (validation numbers for the report and the decoding gate) 5.5; screening about 9. About 65–80 hours in total.

### 9.14 Main-line verification close to passing; ordering of the remaining work and reopening ViT-H+ (2026-12-08 18:50)

- `vitl_b2_e80_f4` (ViT-L, batch size 2) at epoch 48: validation 0.8055 (no flip); B9 with batch size 8 is at 0.7909 at the same epoch, and B9's final value is 0.7988. The pass threshold is 0.8048, already exceeded at epoch 48, so the all-data model (the six commands in `runs/queue_M_alldata.txt`) is placed at the front of the queue first, so that the queue does not move on to other items when this training ends. If the final value falls below the threshold, the all-data model is aborted.
- **Reopening ViT-H+**: the reason for excluding it on 12/06 was that batch size 8 runs out of memory on 32 GB. The first stage now uses batch size 2 (ViT-L uses only 14 GB), so that reason no longer holds. Backbone size is one of the two approaches measured to move the point above the line (ViT-B → ViT-L +0.015).
  - Uncertainty: ADE20k linear mIoU from the DINOv3 model card: ViT-B 51.8, ViT-L 54.9, ViT-H+ 54.8, ViT-7B 55.9 (looked up on 12/08 in the model card table on Hugging Face; paper arXiv 2508.10104). ViT-H+ is no better than ViT-L on the linear probe for segmentation, so the gain may be 0.
  - Approach: first a smoke test (`scripts/smoke_vith.sh`: memory and time per iteration for 1× batch size 2, 1.5× batch size 2, 2× batch size 1), placed before the all-data model, about 6 minutes. It only goes ahead if it fits in memory and 80 epochs takes no more than about 16 hours.
  - Verification method: fold 4, batch size 2, the 80-epoch schedule, compared with `vitl_b2_e80_f4` at the same epoch (epoch 16 0.7643, epoch 24 0.7822, epoch 32 0.7936, and the training-image score is checked to compute the position relative to the line). If it is not ahead by 0.006 or more at epoch 24 it is aborted, which costs at most about 5 hours.
- **Queue order**:
  1. ViT-H+ smoke test (about 6 minutes).
  2. Main line M all-data model (about 13 hours) → verify the CSV → submission (S9).
  3. Flip / rotation augmentation, 30-epoch screening (about 50 minutes).
  4. Random scaling at batch size 2 × 80 epochs (about 2.3 hours, against B21 0.7965). It was previously measured above the line and also costs less than the convolutional branch, so it comes first.
  5. ViT-H+ verification (queued only if the smoke test passes; at most 5 hours to the keep-or-drop decision, about 14 hours to run in full if it passes).
  6. Convolutional branch at batch size 2 × 80 epochs (about 4.5 hours).
  7. Stride-1 convolutional features, 30-epoch screening.
  8. Re-run of the later stages of M on fold 4 (about 5.5 hours; for the validation numbers in the report, the decoding gate and the ensemble decision).
- The decision rule for the second model is unchanged (9.13): the changes that pass the 80-epoch verification are merged and verified on ViT-L; if ViT-H+ passes, the second model uses ViT-H+ (a different backbone from M, so the ensemble diversity is also larger than with a different seed); if nothing passes, it is M with a different seed.

### 9.15 Main-line verification passed; the batch size of the 1.5× fine-tune stage is decided on fold 4 first (2026-12-08 20:40)

- `vitl_b2_e80_f4` (B25): validation **0.8152** (B9 with batch size 8: 0.7988, +0.0164), passed. The lead at the same epoch stays at +0.015 to +0.017 in the second half and does not shrink. Training images 0.874 (B9: 0.853).
- This result shows that ViT-L has too few updates at batch size 8. The later 1.5× fine-tune stage (12 epochs, batch size 8, only 4800 updates) may have the same problem, and re-running this stage on fold 4 was already in the plan (9.14, item 8), so it is brought forward and one more version with batch size 2 is run; the result decides the batch size of the second stage of the all-data model:
  - `vitl_b2_s15ft_f4`: starting from `vitl_b2_e80_f4`, 1.5× fine-tune for 12 epochs, batch size 8 (the S8 setting). Reference: B11 (starting from B9) 0.8139.
  - `vitl_b2_s15ft_b2_f4`: same as above, batch size 2.
  - Criterion: if batch size 2 is 0.003 or more above batch size 8, the second stage of the all-data model switches to batch size 2; otherwise it stays at batch size 8.
- Order: the two fold 4 tests (about 4 hours) → first stage of the all-data model (about 6.2 hours, during which the setting of the second stage is decided) → remaining stages → S9. The time of S9 moves from the morning of 12/09 to around 2 p.m.

### 9.16 Deadline moved to 12/10 (Thu) 06:00: only work that affects the final submission (2026-12-08 21:00)

The best result has to be handed in before 6 a.m. on 12/10 (Thu). That is about 33 hours from now; after subtracting the wrap-up, about 28 hours of GPU time are usable. Re-planned accordingly:

- **Kept**
  1. `vitl_b2_s15ft_f4` (running, ends at 22:30): confirms that the batch size 2 gain is still there after the 1.5× fine-tune; if it is not, there is still time to adjust before the main line reaches the 1.5× stage (about 04:45).
  2. Main line M all-data model (about 13 hours, around 12/09 11:30) → **S9**.
  3. Inference of the ensemble of M and S8 (about 25 minutes) → **S9b**. Both models already exist; it only costs one more inference.
  4. Second model M2 = M with a different seed (`--seed 1`, about 12.8 hours, around 12/10 00:45); the pseudo-labels are produced by the final model of M and the 1.5× model of M2.
  5. Inference of the ensemble of M and M2 → **S10** (around 12/10 01:15).
- **Cancelled**
  - `vitl_b2_s15ft_b2_f4` (the test of batch size 2 in the 1.5× stage): it takes 2.2 hours, and if it passes each all-data model needs about 0.5 hours more, which would push S10 past 04:00 with no buffer. The evidence is also weaker: doubling the epochs in the 2× stage only gave 0.0015 more, and the fine-tune stages are not as short of updates as the first stage.
  - Flip / rotation augmentation, random scaling, ViT-H+, ConvNeXt branch, stride-1 convolutional features: the results would come too late to be used in the final model (verification plus all-data training takes more than 20 hours). The original queue is saved in `runs/queue_before_deadline_change.txt`.
  - Re-run of the later main-line stages on fold 4: the decoding gate reuses `runs/vitl_pl1_ms_f4/eiou_gate.json` (S8 also uses it).
- **Why the second model is a different seed**: it is the only approach that needs no prior verification (the same pipeline, already verified), and it just fits in the time. Earlier measurements gave about +0.003 for an ensemble of two models of similar strength; a member that is 0.01 or more weaker than the strongest model does not help, so S9b (M + S8) may give no gain, while S10 (M + M2) is the more confident one.
- **Cut-off**: no new submission is produced after 12/10 04:00; at that point the version with the highest public LB is final, and the report and the zip correspond to that version.
- **Deliverables**: as soon as S9 is out (noon on 12/09) the report and the zip are updated, and they are rebuilt after every new best; at any point in time the hand-in archive is a complete version that can be handed in.
- Number of submissions: S9, S9b and S10, 3 in total, plus 1 kept for M2 alone or a three-model ensemble (depending on the result of S9b); at least 1 is kept in reserve every day.
- Expectation: S9 public LB 0.80–0.81; S10 0.805–0.815. There is no route to 0.90 supported by measurements, and there will not be one within this deadline.

### 9.17 Scheduled right up to 12/10 06:00, with no extra buffer (2026-12-08 21:05)

The 06:00 time already includes a buffer, so the schedule runs right up to that point. The roughly 4 hours gained go to the item cancelled in 9.16:

- **`vitl_b2_s15ft_b2_f4` restored** (1.5× fine-tune changed to batch size 2, fold 4, about 2.2 hours), queued after the running batch size 8 version. It is the only test that fits into this time and whose result can be used in both all-data models.
  - Criterion unchanged: if it is 0.003 or more above the batch size 8 version, the 1.5× stage of both M and M2 switches to batch size 2 (about 0.3–0.5 hours more each); otherwise it stays at batch size 8.
  - Decision time: the test ends around 12/09 00:45 and the 1.5× stage of M only starts at about 07:00, so there is time to change the queue.
- Timeline: the two fold 4 tests until 00:45 → M until 13:50–14:20 (S9) → S9b until 14:45 → M2 until 12/10 03:35–03:50 → S10 inference until 04:15 → submission, the report and the zip until around 05:15.
- Everything else as in 9.16. The last submission is no later than 12/10 05:15.

### 9.18 Ablation: a version that uses no test images at all (queued 12/09 13:00, finalised 13:25)

A design that "uses no test data at all" is compared as an ablation experiment, placed last and done only if there is time. At 13:10 the plan was not to submit the ablation; revised at 13:20: a leaderboard score for it is worth one submission, so it is submitted. The GPU is available until 12/10 (Thu) 09:00, buffer included.

- Existing numbers (reported in the paper, section 6.3): S4 → S5 (fold 4 model, without / with pseudo-labels) public LB 0.7818 → 0.7843; single-scale control 0.8149 → 0.8174; B26 + multi-scale TTA + expected-IoU decoding (gate from validation only) 0.836.
- **S11 (all data, no test, will be submitted)**: starting from `vitl_b2_s15ft_all`, without pseudo-labels, 1.5× for 6 epochs (`vitl_b2_nopl_all`, about 60 minutes) → 2× for 6 epochs, batch size 4 (`vitl_b2_s20nopl_all`, about 2 hours) → inference → `submissions/sub11_vitl_b2_notest.csv`. The decoding gate uses `runs/vitl_b2_s15ft_ms_f4/eiou_gate.json` (from B26, which has never seen test). It differs from S9 only in "with or without pseudo-labels" and in the source of the gate (the two gates differ by 0.0007 on validation). It follows S10, starting at about 01:25 and producing output at 04:45.
- **The same branch on fold 4 (run only if there is time, not submitted)**: `vitl_b2_nopl_f4` → `vitl_b2_s20nopl_f4` → multi-scale TTA saving probabilities → `postprocess.py --prob`, about 2.8 hours, to give this design a validation score.
- The time limits are written on every line of the queue (latest start time with 09:00 as the limit); steps that would be too late are skipped automatically. S10 has priority, and the ablation must not delay S10.
- Submissions: S10 (expected to be the new best) and S11 (the ablation); the result of the second seed alone is not submitted.

### 9.19 Results of the run (2026-12-10 08:00, GPU released)

All the work scheduled in §9.16–9.18 ran to completion, with no skipped steps (`runs/queue_alert.txt` is empty).

| Submission | Content | Public LB |
|---|---|---|
| S9 | New pipeline (first stage batch size 2), single model | 0.80691 |
| S9b | Model of S9 + model of S8 | 0.80582 |
| S10 | Ensemble of two random seeds | 0.81013 |
| S11 | Ablation: no test images used | 0.80810 |
| **S12** | **The two models of S10 + the model of S11** | **0.81210** (best) |

- **The hard target (public LB > 0.8) is reached**: 0.81210, 1st place at the time of submission.
- **Ablation**: S11 without test images (0.8081) and S9 with pseudo-labels (0.8069) differ by only 0.001, less than the variation between repeated training runs; self-training gives no visible gain on the final pipeline. The same design on fold 4 has validation 0.8341 (single scale) / 0.8349 (multi-scale TTA) / 0.8386 (with expected-IoU decoding, 2-fold CV).
- **0.90 was not reached, and the conclusion is the same as in §8.4 and §9.2: there is no plan that can reach 0.90.** All the changes of this round that are backed by measurements (batch size 2, 1.5× and 2× fine-tune, second seed, three-model ensemble) together take public LB from 0.797 to 0.812 and validation from 0.821 to 0.839; each step is of the order of 0.002–0.01, and 0.90 is still 0.088 away. The error rate in the speckle region is still around 10% (10.4% for B26); reaching 0.90 requires bringing it down to about 3%, and so far no experiment points to a method that can do this.
- Deliverables: the hand-in archive (corresponding to S12; the code is the version after commit 8c33fc3); the snapshot of every submission is in `releases/`, and the records are in `docs/experiments.md` and `docs/submissions/index.json`.

### 9.20 Status of the stretch target (0.90) and the remaining options (2026-12-10 08:05)

**There is no plan that can reach 0.90, and this has not changed after this round.** Evidence:

- Even on images seen in training the model only reaches 0.877–0.884 (the fold 4 and all-data models of §9.19), below 0.90; on test the generalisation gap comes off as well (validation is about 0.04–0.05 below training images, and public LB about another 0.03 below validation).
- Reaching 0.90 requires another 0.088 on public LB. Every change measured so far is worth 0.002–0.015, and they do not fully add up (the line of §9.12).

**Candidates left unfinished because of the deadline (12/10 06:00)** (items 3–7 of §9.13 and §9.14), ordered by measured evidence:

| Candidate | Existing evidence | Expected (validation) | GPU time |
|---|---|---|---|
| Random scaling, batch size 2 × 80 epochs | At batch size 8 it narrows the gap from 0.068 to 0.036, but fitting becomes slower | 0 to +0.01 | 2.3 hours (ViT-B verification) |
| ViT-H+ backbone | The smoke test fits (peak 26 GB, 2.2 times the time per iteration); the ADE20k linear probe is no better than ViT-L | 0 to +0.01 | 5 hours to the keep-or-drop decision, about 14 hours in full |
| Convolutional branch, batch size 2 × 80 epochs | 30-epoch screening +0.011 (0.766 → 0.777) | 0 to +0.008 | 4.5 hours |
| Flip + 90° rotation, stride-1 convolutional features | None (only the screening configuration) | Unknown | About 50 minutes each |
| Merging the changes that pass into a fourth model added to the ensemble | S10 and S12, +0.002–0.003 each | LB +0.002–0.005 | 13–25 hours |

With all of them done and all of them effective, the estimate is public LB about 0.815–0.825, still short of 0.90; these steps are only carried out if the GPU remains available after 09:00 (the course deadline is 12/13 23:59, and it takes about 30–45 hours from the start to a new submission). Approaches that need externally annotated data were not confirmed as permitted by the competition rules and are not listed.
