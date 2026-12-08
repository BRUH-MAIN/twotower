# Paper pack: two-tower WLE + EUS classification of colorectal subepithelial lesions (CAD-SEL)

Written for: the CAD-SEL team drafting the research paper. Compiled 2026-10-22 from the experiment outputs in this repository (branch `external-datasets`, commit 8cf29b0 or later).

**Revised 2026-11-21 with Phase 1 batch 2 (§5.8)**: lesion-free retraining, eight EUS fusion strategies, external late fusion and a site-shift analysis.

**Revised 2026-11-11 with the Phase 1 batch 1 cluster runs (§5.7).** Batch 1 overturns two earlier claims. Late fusion's advantage over the two-tower does not survive 3 seeds, and full-frame training matches lesion crops on the binary task.

**Revised 2026-11-07 after a journal-readiness review.** New: clinical baselines and rectal analysis (§5.4–5.6, exp. 49 and 50). Corrected: §1, §3.1, §6.1, §9, §11. The planned reframing is a benchmark of what EUS adds, not a new-model paper; sections not listed still reflect the earlier framing.

Every number here comes from a script output, with its source path given. Numbers that will change when pending runs land are marked **[pending]**. This file has two companions:
- `LITERATURE_REVIEW.md`: related work, verified citations and the research-gap matrix.
- `EXPLAINABILITY_INFERENCE.md`: a plot-by-plot interpretation of the explainability figures.

---

## 1. One-paragraph summary (draft abstract material)

We study patient-level classification of colorectal subepithelial lesions from white-light endoscopy (WLE) and endoscopic ultrasound (EUS) on the public CAD-SEL dataset (641 patients, 6 centres). The model is a two-tower network: one image encoder per modality, attention pooling over each patient's frames, and a gated fusion head. Our protocol avoids selection leakage: nested, patient-level 5-fold cross-validation in which the checkpoint, LR schedule and early stop are chosen on an inner split, and the outer fold is only scored.

Across seven tower backbones and three seeds, DINOv3 ViT-S/16 towers perform best:
- **binary NET vs non-NET:** balanced accuracy 0.774 (3-seed ensemble 0.806, 95% CI 0.769–0.838)
- **5-way subtype:** 0.455 (ensemble 0.479; the MobileViT-S ensemble reaches 0.509, not significantly different)

EUS adds little or nothing within the training hospitals. As 3-seed ensembles on patients with EUS, none of eight ways of adding it beats a separately trained WLE model after correction: end-to-end, symmetric, auxiliary-loss, OGM-GE (two strengths), warm-started, paired-only, and late fusion (§5.8). Its value shows at unseen hospitals instead. WLE-only models lose 0.08–0.14 balanced accuracy at a held-out centre, EUS-only models lose none, and the DINOv3 two-tower beats the WLE model there (Center-3 +0.152, Holm p = 0.016). This is exploratory (104 and 68 patients) but consistent across both backbones and both sites.

Location explains most of the binary task. 454 of the 455 NETs are rectal, so the rule "rectum means NET" scores 0.816, and a logistic model on age, sex, size and location scores 0.826 (AUROC 0.868). That is level with the best image ensemble (0.806, AUROC 0.881). Inside the rectum, where location cannot help, the clinical model is close to chance (AUROC 0.640) while DINOv3 images keep AUROC 0.784. Combining images with clinical data is the best overall result (balanced accuracy 0.851, AUROC 0.914).

Ground-truth boxes are not needed for the binary task: two-towers trained on full frames under the same nested protocol match lesion crops (DINOv3 ensemble 0.811 vs 0.797, AUROC 0.895 vs 0.883). Lesion crops still help on subtype and inside the rectum. On held-out centres, binary AUROC holds (DINOv3 0.886 on Centres 2–6, 0.864 on Center-3), and images still beat the clinical model inside the rectum; subtype does not transfer. LIMUC is a separately retrained task on another disease, not external validation. Models retrained on lesion-free background still reach 0.71 binary over all patients, but inside the rectum they fall to AUROC 0.59 (0.79 with the lesion). The lesion-free signal is mostly location; inside the rectum the images need the lesion.

---

## 2. Dataset: CAD-SEL

Source: Xu L, Chen S, Li C, et al. *Sci Data* 2026;13:1007, doi:10.1038/s41597-026-07331-y, CC BY 4.0.

| Item | Value |
|---|---|
| Patients | 641; 421 have EUS; there are no EUS-only patients, so 220 are WLE-only |
| Images | 4,912 (WLE 2,817, EUS 2,095); median about 4 frames per modality per patient |
| Centres | 6. Center-1 has 537 patients, Center-3 68, Center-2 25, Centers 4/5/6 have 4/4/3 |
| Subtype counts (all 641) | NET G1 411, NET G2 44, lipoma 96, leiomyoma 24, non-neoplasm 66 |
| Binary | NET (G1 + G2) 455 vs non-NET 186 |
| Pairing | WLE and EUS frames are linked by patient only, with no frame correspondence |
| Annotations | YOLO lesion boxes on every frame (used for the lesion crop) |
| Metadata | `metadata.xlsx`: age, sex, size (cm; "/" for 2 patients), location. How size was measured is not stated in the dataset paper |
| Location | 522 of 641 rectal (81%). 454 of 455 NETs are rectal; 68 of 186 non-NETs are |
| EUS availability | Linked to the label: 325/455 NETs (71%) vs 96/186 non-NETs (52%). The flag alone gives balanced accuracy 0.599, and it is an input to the fusion gate |
| Splits | patient-level only. Patient keys are globally unique pseudonyms (`cadsel/data.py`) |

Sources: `README.md`, `FINDINGS.md` §5b, `experiments/data/patient_centre.csv`.

Correction for the old report: `report/main.tex` line 101 says "NET_G1 alone is 299 of 641". 299 is the paired-subset count; the full count is 411.

---

## 3. Methods

### 3.1 Model (`cadsel/joint_fusion_model.py`, `cadsel/fusion.py`)

- **Towers:** one encoder per modality, with the same architecture for both and no weight sharing.
  - Only real frames are encoded; absent or padded frames get a zero descriptor.
  - Each tower outputs a pooled descriptor per frame: the CLS token for the ViTs, global pooling for the CNNs.
- **Per-modality attention pooling** over a patient's frames: Linear(D→128) → tanh → Linear(128→1), then a masked softmax.
  - A plain mean over the real frames performs the same when fine-tuned (round 8, §5.11).
- **Per-modality encoder:** Linear(D→256) → ReLU → Dropout(0.3); multiplied by the modality's presence flag.
- **Gated fusion** (`GatedFusion`): `g = σ(MLP([w, e, avail]))` and `h = g·proj([w, e]) + (1−g)·w`.
  - It falls back to WLE when EUS is absent.
  - `avail` is the two presence flags.
- **Classifier:** Linear(256→256) → ReLU → Dropout(0.3) → Linear(256→C).
- **Modality dropout 0.3** in training: a stream is zeroed at random.
  - In all 42 reported runs, the check against dropping the last stream read the original masks, so both streams were dropped together for 9% of paired training samples.
  - Fixed in commit 1f2b89c, with identical evaluation output. Retraining under the `__keep1` tag is **[pending]**.
- **Single-backbone variant** (§6.6): the same code with one modality. The pooled, encoded stream goes straight to the classifier.

### 3.2 Backbones (towers)

| Backbone | Source / pretraining | Fine-tuning | Normalisation |
|---|---|---|---|
| EfficientNet-B0 | torchvision ImageNet | full | per-modality dataset stats |
| ResNet-50 | torchvision ImageNet | full | per-modality dataset stats |
| ConvNeXt-Tiny | torchvision ImageNet | full | per-modality dataset stats |
| MobileNetV3-Large | torchvision ImageNet | full | per-modality dataset stats |
| MobileViT-S | HF `apple/mobilevit-small` | full | raw [0, 1], BGR |
| DeiT-S | HF `facebook/deit-small-patch16-224` | last 4 blocks + final norm | ImageNet |
| DINOv3 ViT-S/16 | HF `facebook/dinov3-vits16-pretrain-lvd1689m` (LVD-1689M, self-supervised) | last 4 blocks + final norm | ImageNet |

Per-modality stats (whole dataset, `cadsel/config.py` `MODALITY_STATS`): WLE mean (0.489, 0.290, 0.224), std (0.295, 0.216, 0.176); EUS mean 0.116, std 0.136 (grey).

### 3.3 Input

- **Lesion crop:** the largest ground-truth box plus 10% context padding on each side, resized to 224×224 without keeping the aspect ratio (`cadsel/joint_fusion_data.py`).
- **Frames:** 4 per modality per patient, sampled with replacement. The draw is deterministic per patient at evaluation.
- **Augmentation** (training only): RandomResizedCrop(224, scale 0.7–1.0), horizontal flip, ColorJitter(0.2, 0.2, 0.2), RandomRotation(10°). Each frame and modality is augmented independently.

### 3.4 Training (`experiments/src/34_joint_fusion_train.py`)

- **Optimisation:** AdamW, lr 1e-4, weight decay 1e-4, batch 8 patients, fp16 autocast.
- **Loss:** class-weighted cross-entropy. Weights are inverse class frequency on the fit split, normalised to sum to C.
- **Schedule:** ReduceLROnPlateau on select-split balanced accuracy (mode max, patience 5, factor 0.5); at most 100 epochs; early stop with patience 20.
- **Checkpoint:** the epoch with the best select-split balanced accuracy.

### 3.5 Evaluation protocol: nested, patient-level, leak-free

1. **Outer folds:** 5-fold patient-level CV, stratified on (subtype, has-EUS) (`patient_level_folds`). Fold sizes are 132 / 131 / 129 / 126 / 123 patients.
2. **Inner split:** within each outer-train fold, 20% of patients form a select split (stratified the same way, seed + 1000 + k). The checkpoint, LR plateau and early stop use the select split only. **The outer fold is only scored.**
3. **Seeds:** 42, 123 and 7. The split depends on the seed, and is identical across backbones and tasks for a given seed.
4. **Masked-inference views** of the same trained model, with the other modality's mask zeroed at test time:
   - WLE-only, on all 641 patients
   - EUS-only, on the 421 with EUS
   - fused, on all 641 patients and on the 421
5. **Metrics:**
   - balanced accuracy (primary; macro recall)
   - macro-F1
   - ROC AUC: binary uses the NET class; subtype uses the macro one-vs-rest
   - accuracy (reported but misleading: always predicting NET G1 gives 0.64)
6. **Reported as:** the mean over seeds of the 5-fold mean, plus fold SD. Pooled out-of-fold scores are used for the confusion matrices, bootstrap CIs and clinical analyses.
7. **Ensembles:** the mean of the class probabilities of the 3 seeds per patient.
8. **Leakage audit:** `experiments/src/40_two_tower_split_audit.py`. No patient appears in two of fit / select / test, and there are no cross-patient duplicate frames.

### 3.6 Statistics (`experiments/src/44_two_tower_stats.py`)

- **CIs:** patient-level stratified bootstrap, 2000 resamples, 95% percentile intervals.
- **Comparisons:** paired bootstrap of the balanced-accuracy difference plus exact McNemar on per-patient correctness, Holm-corrected within each panel.
- These CIs cover patient sampling, not training randomness; the seed spread is reported separately.

### 3.7 Explainability (`experiments/src/43_two_tower_explain.py`)

- **Grad-CAM** for all seven towers, from the fused logit of the predicted class. CNNs use their last conv stage; ViTs use the token sequence entering the last block, since the last block's output is read only at CLS.
- **CLS attention** (last layer, mean over heads) for the ViTs.
- **Attention-pool weights**, the **mean fusion gate**, and **fused-embedding kNN decodability** of class and centre.
- **Box energy:** the share of CAM mass inside the ground-truth box.
- **Model-parameter randomisation test** (Adebayo et al. 2018).
- **Counterfactual input gate** (`experiments/src/36_joint_fusion_counterfactual.py`): lesion crop vs full frame, lesion filled with its mean colour, a lesion-free background patch, and a box outline only.

Every map comes from a fold model that never saw that patient. Recomputed probabilities match the cached out-of-fold predictions; `experiments/results/43_two_tower_explain/verification.json` holds the per-run drift.

---

## 4. Main results: backbone ablation (3 seeds, 42 runs)

Source: `experiments/results/41_two_tower_ablation/metrics_summary.csv` (fold means) and `experiments/results/42_two_tower_confusion/per_class.csv` (pooled ensembles).

### 4.1 Binary NET vs non-NET (fused balanced accuracy)

| Backbone | Fused bal (3-seed mean) | AUROC | Macro-F1 | WLE-only view | EUS-only view (421) | 3-seed ensemble bal |
|---|---|---|---|---|---|---|
| **DINOv3 ViT-S/16** | **0.774** | **0.862** | **0.760** | 0.765 | 0.687 | **0.806** |
| DeiT-S | 0.753 | 0.831 | 0.753 | 0.737 | 0.675 | 0.761 |
| MobileViT-S | 0.752 | 0.839 | 0.739 | 0.723 | 0.698 | 0.771 |
| MobileNetV3-L | 0.751 | 0.838 | 0.748 | 0.735 | 0.664 | 0.787 |
| EfficientNet-B0 | 0.741 | 0.821 | 0.727 | 0.731 | 0.628 | 0.765 |
| ConvNeXt-T | 0.728 | 0.811 | 0.727 | 0.713 | 0.595 | 0.754 |
| ResNet-50 | 0.724 | 0.790 | 0.707 | 0.699 | 0.613 | 0.751 |

### 4.2 Five-way subtype (fused balanced accuracy; chance 0.20)

| Backbone | Fused bal (3-seed mean) | AUROC | Macro-F1 | WLE-only view | EUS-only view (421) | 3-seed ensemble bal |
|---|---|---|---|---|---|---|
| **DINOv3 ViT-S/16** | **0.455** | **0.777** | **0.406** | 0.447 | 0.361 | 0.479 |
| MobileViT-S | 0.447 | 0.746 | 0.357 | 0.447 | 0.318 | **0.509** |
| MobileNetV3-L | 0.424 | 0.732 | 0.363 | 0.406 | 0.337 | 0.472 |
| EfficientNet-B0 | 0.421 | 0.733 | 0.361 | 0.418 | 0.339 | 0.454 |
| ConvNeXt-T | 0.405 | 0.709 | 0.357 | 0.396 | 0.292 | 0.406 |
| DeiT-S | 0.395 | 0.722 | 0.344 | 0.377 | 0.351 | 0.425 |
| ResNet-50 | 0.384 | 0.690 | 0.329 | 0.377 | 0.308 | 0.411 |

Per-seed values are in `metrics_summary.csv` (`per_seed` column). Seed spread is largest for MobileViT-S subtype (0.413–0.486) and smallest for DINOv3 binary (0.773–0.776).

### 4.3 Uncertainty and significance (`experiments/results/44_two_tower_stats/`)

- **DINOv3 pooled out-of-fold balanced accuracy, with 95% bootstrap CI:**
  - binary: 0.774 [0.736, 0.808] at seed 42; ensemble 0.806 [0.769, 0.838]
  - subtype: 0.449 [0.398, 0.502] at seed 42; ensemble 0.479 [0.424, 0.533]
- **Seed 42, single model:** after Holm correction, no backbone difference from DINOv3 is significant (smallest p = 0.11).
- **3-seed ensembles, binary:** DINOv3 beats ResNet-50 (Δ +0.054, p = 0.012) and ConvNeXt-T (+0.051, p = 0.035). Against the others, p ranges from 0.09 to 0.24.
- **3-seed ensembles, subtype:** DINOv3 beats ConvNeXt-T (+0.072, p = 0.042). The MobileViT-S ensemble is higher than DINOv3 (Δ −0.030 [−0.091, +0.030], p = 0.98); not significant.
- **Claim to make:** "DINOv3 towers are the most consistent choice and significantly better than the ResNet-50 / ConvNeXt baselines as ensembles; differences among the top four backbones are within noise."

### 4.4 Per-class behaviour (DINOv3 3-seed ensemble, pooled)

| Class | Support | Recall | Precision |
|---|---|---|---|
| NET (binary) | 455 | 0.864 | 0.893 |
| non-NET (binary) | 186 | 0.747 | 0.692 |
| NET G1 | 411 | 0.754 | 0.805 |
| NET G2 | 44 | **0.091** | 0.071 |
| Leiomyoma | 24 | 0.500 | 0.279 |
| Lipoma | 96 | 0.823 | 0.670 |
| Non-neoplasm | 66 | 0.227 | 0.385 |

NET G2 is almost never recognised: 32 of 44 patients are called NET G1 (`plots/two_tower_confusion/cm_subtype_fused_ens_grid.png`). Lipoma is the easiest non-NET class. The grade split (G1 vs G2) and non-neoplasm are the open problems.

### 4.5 Clinical framing (binary, `clinical.csv`)

| | Bal acc | Sens at 90% spec | Spec at 95% sens | ECE | Bal at 80% coverage | Bal at 50% coverage |
|---|---|---|---|---|---|---|
| DINOv3 seed 42 | 0.774 | 0.40 | 0.54 | 0.143 | 0.825 | 0.873 |
| DINOv3 3-seed ensemble | 0.806 | 0.60 | 0.58 | 0.051 | 0.854 | 0.918 |
| EfficientNet-B0 ensemble | 0.765 | 0.49 | 0.51 | 0.044 | 0.831 | 0.891 |

- Operating points are read off the same patients they are scored on, so they are optimistic.
- Ensembling cuts calibration error about threefold.
- Referring the 20% least-confident patients raises balanced accuracy by about 5 points.

---

## 5. What fusion does

### 5.1 Learned fusion adds little; EUS is under-used

Source: `fusion_value.csv` (seed 42, the 421 patients with EUS).

| Backbone | WLE-only view | EUS-only view | Late fusion of the views | Learned fusion | EUS fixes / breaks (McNemar p) |
|---|---|---|---|---|---|
| DINOv3, binary | 0.750 | 0.670 | 0.761 | 0.742 | +22 / −13 (0.18) |
| DINOv3, subtype | 0.469 | 0.381 | 0.465 | **0.441** | +58 / −18 (<0.001) |
| EfficientNet-B0, subtype | 0.461 | 0.321 | 0.453 | 0.441 | +49 / −18 (<0.001) |

- On subtype, adding EUS fixes more patients than it breaks, but almost all the fixes are majority-class NET G1. Minority-class recall drops (non-neoplasm and NET G2 are pulled into NET G1). Accuracy rises while balanced accuracy falls (`plots/two_tower_confusion/cm_subtype_fusion_delta_s42_grid.png`).
- On binary, the training-free late fusion of the model's own two views is as good as or better than learned fusion for 5 of 7 backbones.
- The mean fusion gate is about 0.49–0.57, and the gated path keeps a direct WLE branch, so the architecture is biased towards WLE by design.
- Adding EUS raises confidence in the right answer for NET G1 and lipoma (lipomas are distinctive on EUS) and lowers it for NET G2, leiomyoma and non-neoplasm (`plots/two_tower_explain/gate_and_eus_contribution_subtype.png`).

### 5.2 Separately trained single-modality models vs the two-tower

Source: `experiments/results/47_cross_dataset/cadsel_fusion_strategies.csv`, figure `plots/cross_dataset/cadsel_fusion_strategies.png`. Seed 42, the 421 patients with EUS, identical outer folds for every model.

| Backbone / task | WLE-only model | EUS-only model | Two-tower fused | Late fusion of the two models | Late − two-tower [95% CI] |
|---|---|---|---|---|---|
| EfficientNet-B0, binary | 0.740 | 0.713 | 0.742 | 0.739 | −0.003 [−0.052, +0.047] |
| DINOv3, binary | 0.750 | 0.676 | 0.742 | 0.747 | +0.005 [−0.040, +0.050] |
| EfficientNet-B0, subtype | 0.386 | 0.435 | 0.441 | 0.440 | +0.001 [−0.078, +0.083] |
| **DINOv3, subtype** | 0.487 | 0.429 | 0.441 | **0.545** | **+0.105 [+0.037, +0.177]** |

On all 641 patients (late fusion falls back to the WLE model where there is no EUS):
- EfficientNet binary: 0.765 (late) vs 0.744 (two-tower)
- DINOv3 binary: 0.765 vs 0.774
- EfficientNet subtype: 0.471 vs 0.415
- DINOv3 subtype: 0.490 vs 0.449

What this establishes:
- A **dedicated EUS model is far better than the two-tower's EUS view**: binary 0.68–0.71 vs 0.64–0.67; subtype 0.43 vs 0.32–0.38. So the end-to-end model under-trains its EUS tower.
- **EUS carries subtype information on its own.** With EfficientNet, the EUS-only model beats the WLE-only model on subtype (0.435 vs 0.386).
- These comparisons use seed 42 only. Confirming them with seeds 123 and 7 is a cheap follow-up (8 more single-modality runs). **[pending, optional]**

### 5.3 Single-modality CAD-SEL baselines under the nested protocol

Seed 42; `comparison.csv`:
- WLE-only model: binary 0.764 (EfficientNet) / 0.762 (DINOv3); subtype 0.441 / 0.461
- EUS-only model (421 patients): binary 0.713 / 0.676; subtype 0.435 / 0.429

The earlier per-modality classifier numbers in `MODELS_TESTED.md` are image-level and non-nested, so they are not comparable.

### 5.4 Clinical baselines: location carries the binary task

Source: `experiments/results/49_clinical_baseline/` (`baselines.csv`, `image_vs_clinical.csv`). Same outer folds as the image models, 3-seed ensembles, logistic regression with C chosen by inner CV.

| Binary, all 641 patients | Bal [95% CI] | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|
| Rule: rectum means NET | 0.816 [0.780, 0.848] | 0.816 | 0.998 | 0.634 |
| Clinical: age, sex, location | 0.813 [0.776, 0.845] | 0.863 | 0.991 | 0.634 |
| Clinical: age, sex, size, location | 0.826 [0.790, 0.859] | 0.868 | 0.991 | 0.661 |
| EfficientNet-B0 two-tower | 0.765 [0.727, 0.802] | 0.850 | 0.831 | 0.699 |
| DINOv3 two-tower | 0.806 [0.769, 0.838] | 0.881 | 0.864 | 0.747 |
| DINOv3 + clinical (mean of probabilities) | 0.851 | 0.914 | | |

- Clinical vs images: tied for DINOv3 (clinical minus image: balanced accuracy +0.020 [−0.022, +0.060], AUROC −0.014 [−0.052, +0.022]). For EfficientNet-B0 the clinical model is ahead on balanced accuracy (+0.061 [+0.019, +0.103]).
- Adding DINOv3 to the full clinical model: balanced accuracy +0.026 [+0.000, +0.052], Holm p = 0.32; AUROC +0.047 [+0.021, +0.074], Holm p < 0.001.
- Without size: balanced accuracy +0.040 [+0.012, +0.067], Holm p = 0.04. This is the safer reading until size provenance is known, because a size from the resected specimen would not be available before diagnosis.
- Subtype, all patients: clinical 0.466 [0.412, 0.522] vs DINOv3 0.479 [0.424, 0.533]; together 0.504.
- Gradient boosting agrees with logistic regression (binary 0.835, subtype 0.458).
- Exp. 01's probe one-hot encoded size, because two "/" values made the column non-numeric. Its 0.805 reproduces as 0.808, and as 0.799 with size numeric. Location alone gave 0.820 there.

### 5.5 Inside the rectum: images work, and EUS only helps when trained separately

Same sources, plus `experiments/results/50_two_tower_subgroups/eus_value.csv`. Rectal lesions are 454 NET and 68 non-NET.

| Rectal lesions, 3-seed ensembles | Binary bal [95% CI] | Binary AUROC | Subtype bal [95% CI] |
|---|---|---|---|
| Clinical (age, sex, size, location) | 0.534 [0.505, 0.569] | 0.640 | 0.236 [0.197, 0.278] |
| EfficientNet-B0 two-tower | 0.650 [0.586, 0.712] | 0.739 | 0.366 [0.287, 0.446] |
| DINOv3 two-tower | 0.711 [0.648, 0.770] | 0.784 | 0.371 [0.292, 0.450] |

- This is the strongest evidence so far that the images carry information beyond location. Clinical models are not refitted on rectal patients, so AUROC is the fairer comparison.
- On the 361 rectal patients with EUS, the end-to-end fused view does not beat its own WLE view (DINOv3 ensemble: binary +0.012 [−0.060, +0.080], subtype −0.066 [−0.154, +0.022]).
- Late fusion of separately trained models does beat the WLE model on subtype: DINOv3 +0.095 [+0.004, +0.196], EfficientNet +0.086 [+0.015, +0.165]. Seed 42 only, no multiplicity correction: **[pending]** set C. On binary the gain is about +0.01 and not significant.

### 5.6 Grade, operating points and net benefit

Source: `experiments/results/50_two_tower_subgroups/` (`merged_net.csv`, `operating_points.csv`, `decision_curve.csv`, `calibration.csv`, `subgroups.csv`). Thresholds and recalibration are fitted on the other four folds' out-of-fold predictions. **Leakage audit (2026-12-04):** the image models behind those predictions were trained on patients that include the fold being scored, so the operating points, recalibrated net benefit and calibration fits below are still optimistic by an unknown amount. Treat them as exploratory; a clean estimate needs thresholds fitted on predictions made without the evaluation patients.

- **Merging NET G1 and G2** raises the DINOv3 ensemble from 0.479 to 0.599 [0.539, 0.660], against 0.555 for the clinical model. Grade is a pathology measure and may not be visible at all; report both tasks.
- **At about 95% sensitivity, all patients:** specificity 0.602 (DINOv3), 0.683 (clinical), 0.737 (DINOv3 + clinical).
- **At about 95% sensitivity, rectal lesions:** specificity 0.338 (DINOv3), 0.132 (clinical). DINOv3 spares 23 of 68 non-NETs while missing 23 of 454 NETs.
- **Net benefit:** on rectal lesions no model beats treating every lesion as a NET below a threshold of about 0.7. The models only help where unnecessary treatment is weighted heavily, so the clinical case needs care.
- **Calibration:** class-balanced training under-predicts NET (mean P 0.64 vs prevalence 0.71), so probabilities need recalibrating before use.
- **Lesion size:** DINOv3 AUROC is 0.80 below 0.5 cm, 0.82 at 0.5–1 cm and 0.96 from 1 cm.
- **Pooled folds are not external validation:** Centres 2–6 here were trained alongside Center-1 patients (DINOv3 0.754, clinical 0.845).

### 5.7 Phase 1 batch 1: re-baseline, full frames, 3-seed single-modality models, external centres

Source: `experiments/results/51_phase1_comparisons/` (`conditions.csv`, `versus_baseline.csv`, `eus_value.csv`, `image_vs_clinical.csv`, `external.csv`). 64 cluster runs, merged from `cluster-results` at 01d0c84.
- **Hardware:** 56 runs on A100 80 GB and 8 on RTX 6000 Ada (2 in set A, 6 in set C).
- **Rescoring:** every run reproduced its recorded fold scores, except three EfficientNet runs off by one borderline patient each (0.0024–0.0055; fp16 training vs fp32 rescoring).

**Re-baseline (set A, dropout fix).** Two-tower, DINOv3 and EfficientNet-B0, 3 seeds. No difference from the original runs is significant.

| 3-seed ensembles | Binary bal [95% CI] | Binary AUROC | Subtype bal [95% CI] |
|---|---|---|---|
| DINOv3, all patients | 0.797 [0.760, 0.833] | 0.883 | 0.508 [0.449, 0.563] |
| DINOv3, rectal lesions | 0.699 [0.638, 0.760] | 0.792 | 0.424 [0.338, 0.507] |
| EfficientNet-B0, all patients | 0.756 [0.718, 0.793] | 0.850 | 0.485 [0.429, 0.540] |

**Full frames (set B) vs lesion crops (set A):**
- **Binary, all patients:** DINOv3 0.811 vs 0.797 (AUROC 0.895 vs 0.883); EfficientNet 0.775 vs 0.756. Both differences are within noise.
- **Rectum:** DINOv3 0.634 vs 0.699 (−0.065 [−0.135, +0.004]), while AUROC is similar (0.780 vs 0.792).
- **Subtype:** lower with full frames (DINOv3 0.479 vs 0.508; EfficientNet 0.430 vs 0.485), not significant.
- **Reading:** boxes are not needed for binary. Full-frame context seems to carry location, which helps overall but not within the rectum.

**What EUS adds**, re-baseline views and separately trained models, all 3 seeds, patients with EUS:

| | Binary DINOv3 | Binary EfficientNet | Subtype DINOv3 | Subtype EfficientNet |
|---|---|---|---|---|
| Two-tower fused − its WLE view | −0.004 | +0.011 | −0.002 | **+0.055 [+0.017, +0.098]** |
| Late fusion of separate models − WLE model | −0.030 | +0.019 | −0.004 | −0.004 |
| Separate EUS model − WLE model | **−0.084** | −0.033 | −0.085 | **−0.102** |

- Inside the rectum the pattern is the same: no reliable EUS gain. EfficientNet subtype is borderline (fused +0.055, p = 0.054; late +0.065, p = 0.076).
- **Correction to §5.2 and §5.5:** late fusion's advantage was a seed-42 effect. As 3-seed ensembles, late fusion of separate models ties the re-baseline (DINOv3 subtype −0.016 on patients with EUS, −0.017 on rectal patients with EUS).

**Images vs clinical data** (re-baseline ensembles; clinical = age, sex, size, location):
- **All patients, binary:** AUROC DINOv3 0.883, clinical 0.868, together **0.924** (+0.057 [+0.029, +0.086], Holm p < 0.001). Balanced accuracy 0.855 vs 0.826 (Holm p = 0.078).
- **Rectum, binary:** AUROC 0.792 vs 0.640; together 0.804 (+0.165 [+0.094, +0.237]).
- **Subtype, all patients:** together 0.541 vs clinical 0.466 (Holm p = 0.032). Rectum: images 0.424 vs clinical 0.235.

**External centres** (sets D1, D2; one held-out set per seed, 3-seed ensembles; clinical model refitted on the training centres):

| Binary | n | DINOv3 bal / AUROC | Clinical bal / AUROC | Together bal / AUROC | DINOv3 rectal AUROC | Clinical rectal AUROC |
|---|---|---|---|---|---|---|
| Centres 2–6 held out | 104 | 0.749 / 0.886 | 0.839 / 0.910 | 0.826 / 0.948 | 0.823 | 0.696 |
| Center-3 held out | 68 | 0.768 / 0.864 | 0.842 / 0.883 | 0.876 / 0.922 | 0.752 | 0.629 |

- Binary AUROC transfers; balanced accuracy drops, consistent with a threshold or calibration shift.
- EfficientNet transfers worse (0.671 and 0.629).
- **External subtype collapses** (DINOv3 0.34 and 0.23, with seed 42 at 0.50 and 0.41 alone). These test sets have 1–6 patients in each minority class and Center-3 shows a known domain shift, so external subtype numbers should not be headlined.

### 5.8 Phase 1 batch 2: lesion-free retraining, fusion strategies, paired-only, external late fusion

Source: `experiments/results/51_phase1_comparisons/` (`versus_baseline.csv`, `fusion_vs_wle.csv`, `site_shift.csv`, `conditions.csv`). 144 cluster runs merged at 26f5645. Rescoring reproduced every recorded fold score (max difference 0.0000).

**Lesion-free retraining (set E)**, 3-seed ensembles, binary balanced accuracy (AUROC):

| | All patients | Rectal lesions |
|---|---|---|
| Re-baseline, DINOv3 (lesion crop) | 0.797 (0.883) | 0.699 (0.792) |
| Trained and tested on lesion-free strips | 0.710 (0.775) | 0.563 (0.585) |
| Trained and tested on box outlines only | 0.674 (0.747) | 0.560 (0.618) |
| Re-baseline, EfficientNet-B0 | 0.756 (0.850) | 0.605 (0.744) |
| Lesion-free strips | 0.706 (0.748) | 0.536 (0.551) |
| Box outlines only | 0.680 (0.723) | 0.558 (0.554) |

- **Subtype**, DINOv3: lesion-free 0.338 and box-only 0.353, vs 0.508. Inside the rectum, lesion-free falls to 0.223 (chance 0.20).
- **Reading:** without the lesion, the models still learn a lot overall, consistent with background revealing anatomical location ("rectum means NET" alone scores 0.816). Inside the rectum, lesion-free inputs carry little signal and box geometry a little (lesion size). The rectal image signal comes from the lesion.

**Fusion strategies (set F) and paired-only training (set G)**, against the separately trained WLE model on the 421 patients with EUS. Paired bootstrap, Holm over the 8 strategies:

| | Binary DINOv3 | Binary EfficientNet | Subtype DINOv3 | Subtype EfficientNet |
|---|---|---|---|---|
| WLE model (reference) | 0.801 / AUROC 0.856 | 0.747 / 0.815 | 0.519 | 0.505 |
| End-to-end two-tower (re-baseline) | −0.021 / +0.007 | +0.018 / +0.024 | +0.011 | −0.004 |
| Symmetric fusion | −0.029 / +0.010 | +0.018 / **+0.040** | −0.013 | +0.005 |
| Auxiliary per-tower loss | −0.023 / +0.019 | +0.009 / +0.025 | −0.025 | −0.078 |
| OGM-GE α 0.1 | −0.015 / +0.009 | +0.020 / +0.007 | −0.050 | −0.017 |
| OGM-GE α 0.8 | −0.022 / +0.012 | +0.010 / +0.009 | +0.016 | −0.047 |
| Warm start from single-modality towers | −0.007 / **+0.028** | +0.029 / +0.031 | +0.017 | −0.038 |
| Trained on patients with EUS only | −0.044 / −0.005 | +0.014 / +0.009 | −0.042 | −0.073 |
| Late fusion of separate models | −0.030 / +0.005 | +0.019 / **+0.037** | −0.004 | −0.004 |

- Cells give the balanced-accuracy difference, then the AUROC difference for binary.
- **No difference survives Holm correction.** The three bold ones have 95% CIs excluding zero before correction (Holm p 0.22–0.24).
- Binary AUROC differences are mostly small and positive: EUS may help ranking a little, but never balanced accuracy.
- Inside the rectum the conclusion is the same; nothing survives correction.
- **Against the re-baseline:** no strategy differs significantly after Holm. Warm start is best on binary (+0.021 for both backbones; DINOv3 AUROC 0.897 vs 0.883).
- **Paired-only training** does not beat the re-baseline (DINOv3 binary 0.757 vs 0.782 on the same patients), so the label-linked EUS availability is not inflating results.

**Robustness to an unseen centre (sets D and H)**, binary, 3-seed ensembles, balanced accuracy on held-out patients. Columns: scored by the pooled-CV model (centre seen in training) → scored by the model trained without that centre.

| | Centres 2–6 (n = 104) | Center-3 (n = 68) |
|---|---|---|
| WLE model, DINOv3 | 0.760 → 0.676 (−0.084) | 0.756 → 0.617 (−0.139 [−0.245, −0.021]) |
| WLE model, EfficientNet | 0.737 → 0.619 (−0.117 [−0.218, −0.011]) | 0.718 → 0.577 (−0.141) |
| EUS model, DINOv3 | 0.679 → 0.717 (+0.037) | 0.620 → 0.614 (−0.006) |
| EUS model, EfficientNet | 0.663 → 0.638 (−0.025) | 0.658 → 0.705 (+0.046) |
| Two-tower minus WLE model at the unseen centre, DINOv3 | +0.072 [+0.009, +0.130] (Holm 0.072) | **+0.152 [+0.043, +0.245] (Holm 0.016)** |
| Two-tower minus WLE model, EfficientNet | +0.052 | +0.053 |

- **WLE models lose 0.08–0.14 balanced accuracy at an unseen centre; EUS models lose none.** AUROC moves much less for WLE, so mainly the decision threshold fails to transfer.
- A plausible mechanism, not tested here: the dataset paper reports one EUS system (Olympus EU-ME2, 12 MHz miniprobe) at every centre, but two white-light colonoscope families (Fujifilm, Olympus).
- **Exploratory:** both directions are consistent across 2 backbones × 2 held-out sets, but after Holm across the four, the individual WLE drops reach only p ≈ 0.11.

### 5.9 Candidate final models: images combined with clinical data

Source: `experiments/results/52_final_model/` (`performance.csv`, `operating_points.csv`, `decision_curve.csv`, `calibration.csv`).

**Method.** Each image candidate is combined with the clinical variables two ways:
- the mean of the two probabilities;
- a logistic model on the image log-probabilities plus the clinical variables, **cross-fitted at the outer-fold level**: each test fold is predicted by a model fitted on the other folds' out-of-fold predictions. The image models behind those predictions saw the test fold's patients, but the combiner learns only a handful of weights.

**Leakage audit (2026-12-04):** that cross-fold dependency is leakage, so the stacked rows (and the operating point and net benefit read from them) are optimistic by an unknown amount. The fixed mean has no fitted weights and no such dependency; it is the leak-free number to cite. Its AUROC matches the stacked one, and its balanced accuracy is about 0.03 lower (source `experiments/results/52_final_model/performance.csv`, 3-seed ensembles, model `average`).

Clinical variables are used with and without size; the conclusions do not change.

| Binary, 3-seed ensembles, clinical without size | All: bal / AUROC | Rectal: bal / AUROC |
|---|---|---|
| Clinical model alone | 0.813 / 0.863 | 0.497 / 0.629 |
| Re-baseline DINOv3 (lesion crop), image only | 0.797 / 0.883 | 0.699 / 0.792 |
| Full-frame DINOv3 (no boxes), image only | 0.811 / 0.895 | 0.634 / 0.780 |
| Full-frame DINOv3 + clinical, fixed mean (leak-free) | 0.827 / 0.920 | 0.584 / 0.786 |
| Full-frame DINOv3 + clinical, stacked (leaky, see audit) | 0.849 / 0.919 | 0.650 / 0.780 |
| **Warm-start DINOv3 + clinical, fixed mean (leak-free)** | **0.844 / 0.926** | **0.659 / 0.807** |
| Warm-start DINOv3 + clinical, stacked (leaky, see audit) | 0.873 / 0.926 | 0.711 / 0.803 |

- **Warm-start DINOv3 + clinical (stacked) minus clinical:** AUROC +0.064 [+0.035, +0.094] overall and +0.174 [+0.097, +0.250] rectal (Holm p < 0.001). With size included: 0.874 / 0.926. The fixed mean's AUROC gain is the same size (0.926 vs 0.863 overall, 0.807 vs 0.629 rectal), so this conclusion does not depend on the stacking.
- **Operating point** (threshold for 95% sensitivity chosen on the other folds; exploratory, see audit), warm-start DINOv3 + clinical stacked vs the clinical model:
  - overall specificity 0.806 vs 0.661 (36 vs 63 false alarms of 186 non-NETs)
  - rectal specificity 0.471 vs 0.088 (36 vs 62 of 68)
  - NETs missed about the same (25 vs 21 of 455)
- **Net benefit** (recalibrated; exploratory, see audit): above treating every lesion as a NET from a threshold of 0.5 upward on rectal lesions, and above the clinical model from 0.5 overall.
- **Subtype** (DINOv3 ensembles, clinical without size):
  - overall, the best is warm start + clinical stacked at 0.519 (leaky; the fixed mean is 0.481, clinical 0.410)
  - on rectal lesions, the image model alone is best (lesion crop 0.424; clinical 0.197); adding clinical variables there lowers balanced accuracy
- **Final-model choice shelved (2026-11-21)** until the ultrasound-tower and new dual-modal experiments are in. The candidates were:
  - binary: warm-start DINOv3 two-tower + clinical variables, stacked
  - subtype: the lesion-crop re-baseline (image only)
  - full-frame + clinical as the no-box alternative (0.849 / 0.919)

### 5.10 Ultrasound-pretrained EUS encoders

Source: `experiments/results/51_phase1_comparisons/` (`eus_towers.csv`, `eus_late_fusion.csv`).

**Setup.** EUS-only models (same nested protocol, folds, lesion crops and training recipe as the DINOv3 and EfficientNet EUS models; partial fine-tuning, last 4 blocks) with three encoders pretrained on ultrasound:
- **USF-MAE:** ViT-B/16, masked autoencoder on 370K ultrasound images (MIT licence)
- **USFM:** BEiT-style ViT-B/16 on 2M ultrasound images (CC BY-NC 4.0)
- **TinyUSFM:** small ViT, 5.5M parameters (Apache-2.0)

Run on the laptop GPU (RTX 5060, 8 GB); the DINOv3 and EfficientNet EUS models at seeds 123 and 7 ran on the cluster. Rescoring reproduced every recorded fold score exactly.

| EUS-only, 3-seed ensembles, 421 patients with EUS | Binary bal / AUROC | Subtype bal | Rectal binary bal / AUROC |
|---|---|---|---|
| DINOv3 ViT-S/16 (current) | 0.718 / 0.748 | 0.433 | 0.608 / 0.599 |
| EfficientNet-B0 | 0.713 / 0.780 | 0.402 | 0.621 / 0.710 |
| **USF-MAE** | **0.774 / 0.837** | 0.477 | **0.702** / 0.749 |
| **USFM** | **0.776 / 0.844** | **0.496** | 0.682 / **0.765** |
| TinyUSFM | 0.707 / 0.740 | 0.400 | 0.579 / 0.646 |

- **Against the DINOv3 EUS model** (paired bootstrap, Holm over the 4 other encoders):
  - binary AUROC: USFM +0.097 [+0.038, +0.157], USF-MAE +0.090 [+0.040, +0.145] (both Holm p < 0.001)
  - binary balanced accuracy: about +0.06 for both, CIs just above zero but Holm p 0.09
  - rectal binary AUROC: USFM +0.167, USF-MAE +0.151 (Holm p 0.032)
  - subtype: USFM +0.062 [−0.014, +0.138], not significant
  - TinyUSFM is no better than DINOv3
- **The EUS tower was under-powered by its encoder, not only by training.** Ultrasound pretraining lifts EUS-alone AUROC from about 0.75 to 0.84, which is close to the WLE model's 0.856 on the same patients.

**Does EUS now add to WLE?** The DINOv3 WLE model averaged with each EUS model, on the 421 patients with EUS (`eus_late_fusion.csv`; Holm over the 6 combinations of a panel):

| Binary, 3-seed ensembles | Patients with EUS: bal / AUROC | Minus WLE model: AUROC | Rectal with EUS: AUROC | Minus WLE model: AUROC |
|---|---|---|---|---|
| WLE model (DINOv3) | 0.801 / 0.856 | | 0.726 | |
| Two-tower warm start (DINOv3 both towers) | 0.796 / 0.883 | +0.028, Holm 0.12 | 0.784 | +0.058, Holm 0.16 |
| WLE + DINOv3 EUS model, averaged | 0.772 / 0.860 | +0.005 | 0.747 | +0.021 |
| **WLE + USF-MAE EUS model, averaged** | 0.814 / **0.908** | **+0.053 [+0.016, +0.094], Holm 0.020** | **0.839** | **+0.112 [+0.028, +0.212], Holm 0.035** |
| **WLE + USFM EUS model, averaged** | **0.822** / 0.900 | **+0.045 [+0.014, +0.080], Holm 0.012** | 0.822 | **+0.096 [+0.030, +0.173], Holm < 0.001** |

- **First result in this project where adding EUS beats WLE alone after correction,** on AUROC, overall and on rectal lesions. Balanced accuracy at the default threshold moves by +0.01 to +0.02 (not significant), so the gain is in ranking, not yet at the argmax cut-off.
- **Subtype:** no combination beats the WLE model after Holm (best: WLE + USFM +0.036 [−0.023, +0.097] overall; +0.076 [−0.010, +0.172] rectal).
- **Caveats:** exploratory (the encoders were chosen after the earlier results); averaging needs no fitting, so there is no selection leakage; laptop vs cluster hardware differs between the encoders.
- **Implication for the model:** the two-tower should be rebuilt with an ultrasound EUS tower (mixed towers); the averaged pair is the bar it has to clear.

### 5.11 Attention pooling vs mean pooling over frames (round 8)

Source: `experiments/results/87_mean_pooling/finetuned/` (`{wle_mixed,eus}/{binary,subtype}/{scores,versus}.csv`); code `experiments/src/87_mean_pooling.py`, run tag `__poolmean`.

**Setup.** The fine-tuned headline recipe (GutCore WLE model, USFM EUS model, and the GutCore + USFM two-tower warm-started from both; partial fine-tuning, weighted CE, lesion crops) retrained with each tower's attention pooling replaced by a plain mean over the patient's real frames (up to 4; `34 --pool mean`).
- Everything else is unchanged, including the initial weights of every other parameter at a given seed.
- Same nested protocol, seeds 42/123/7 and 3-seed ensembles; paired patient bootstrap with Holm per panel (WLE model and two-tower on all patients; EUS model on EUS patients).
- The attention arms are the existing runs (51 conditions `wle_model`, `eus_model`, `mixed_usfm_vitb16`).
- 18 runs on one RTX 6000 Ada (cluster); 41 rescoring reproduced all 90 recorded fold scores exactly, on the cluster and again on the laptop.

| Mean / attention, 3-seed ensembles | Binary bal | Binary AUROC | Subtype bal | Rectal binary AUROC |
|---|---|---|---|---|
| WLE model (GutCore), 641 patients | 0.856 / 0.854 | 0.938 / 0.927 | 0.551 / 0.563 | 0.851 / 0.818 |
| Two-tower (GutCore + USFM), 641 patients | 0.863 / 0.860 | 0.936 / 0.943 | 0.519 / 0.520 | 0.843 / 0.871 |
| EUS model (USFM), 421 patients with EUS | 0.746 / 0.760 | 0.832 / 0.844 | 0.490 / 0.488 | 0.717 / 0.756 |

Rectal columns: 522 rectal patients for the WLE model and the two-tower, 361 rectal patients with EUS for the EUS model.

- **No difference survives Holm** in any panel, metric or population (smallest Holm p 0.064: WLE model binary AUROC on the patients with EUS, +0.024 [+0.001, +0.050], unadjusted p 0.032).
- **Differences on each model's full population (all patients; EUS patients for the EUS model) are at most 0.014 balanced accuracy**, in both directions; the bootstrap CIs are about ±0.02 to ±0.035 for binary and about ±0.05 to ±0.08 for subtype, so this is "no detectable effect", not a formal equivalence test.
- **Rectum:** the largest point differences, in both directions: binary AUROC +0.033 (WLE), −0.028 (two-tower), −0.038 (EUS); EUS subtype balanced accuracy 0.405 vs 0.453 (−0.049 [−0.166, +0.076], Holm 0.43).
- **NET G2 recall:** 7/44 vs 7/44 (WLE model), 4/44 vs 2/44 (two-tower, Holm 0.88), 4/26 vs 5/26 (EUS model, EUS patients).
- **Implication:** with at most 4 frames per patient, the learned frame weights do no better than an average; the reported architecture keeps attention pooling (every other result uses it), and the paper can state that it is not what drives performance.
- **Still open:** the frozen-feature arm of 87 (laptop) has not finished.

### 5.12 Weight editing: anchoring, seed soups and EMA selection (round 9)

Sources: `experiments/results/88_joint_anchoring/`, `89_external_soups/` and `90_ema_selection/` (`{task}/{scores,versus}.csv`; 89 also `single_models.csv`); code `experiments/src/88_joint_anchoring.py`, `89_external_soups.py`, `90_ema_selection.py`, `34 --ema` (run tag `__ema0.99`).

**Setup.** Three post-hoc or in-training edits of the fine-tuned headline models' weights (GutCore WLE model, USFM EUS model, and the GutCore + USFM two-tower warm-started from both). Each one is only leakage-free in one setting.
- **Anchoring (88), inference only, nested CV.** One tower of the two-tower (WLE, EUS, or both with one a) moves along the straight line back to its single-modality warm start of the same task, seed and fold: θ(a) = θ_joint + a(θ_unimodal − θ_joint), a = 0, 0.1, …, 1, keeping the jointly trained fusion head. The tower and a are chosen per fold on that fold's select split (ties go to the smaller a); a = 0 reproduces the recorded scores exactly. The motivation was that averaging the two single-modality models' probabilities beats the jointly trained two-tower on subtype. Four contrasts with Holm: anchoring (chosen tower), WLE-only and EUS-only anchoring vs the two-tower, and anchoring vs that probability average.
- **Seed soups (89), inference only, Centre 1 → Centres 2–6.** Cross-seed averaging leaks in the CV (the outer folds depend on the seed), but in the external runs the three seeds share the training pool and the 104 test patients. The heads start from a seed-specific random init, so only the backbones are averaged and each seed keeps its own head: a uniform soup, and Model Stock, which interpolates the mean toward the pretrained weights by t = N·cos/(1 + (N − 1)·cos) per tensor (mean t 0.33–0.40 here). Nothing is tuned (no clean select split); soup vs own and stock vs own, as 3-seed ensembles, for the three models (Holm over the six contrasts of a task). Centres 2–6 hold 3 NET G2 patients, so grade recall there is descriptive.
- **EMA selection (90), retrained, nested CV.** `34 --ema 0.99` keeps an exponential moving average of the trainable weights (decay 0.99 per optimizer step, a half-life of about 1.4 epochs) and evaluates the select split, steps the LR schedule, early-stops and saves the checkpoint on the averaged weights; the EMA two-tower starts from the EMA single-modality runs. 18 runs on one RTX 6000 Ada (cluster); 41 rescoring reproduced all 90 recorded fold scores exactly, on the cluster and on the laptop. Holm per panel as in §5.11.

| Edited / unedited, 3-seed ensembles | Binary bal | Binary AUROC | Subtype bal | Rectal binary bal |
|---|---|---|---|---|
| Anchoring vs two-tower, CV, 641 patients | 0.865 / 0.860 | 0.936 / 0.943 | 0.500 / 0.520 | 0.741 / 0.733 |
| Uniform soup vs own, WLE model, 104 external patients | 0.853 / 0.897 | 0.949 / 0.962 | 0.531 / 0.492 | 0.765 / 0.853 |
| Uniform soup vs own, EUS model, 104 external patients | 0.754 / 0.789 | 0.839 / 0.892 | 0.457 / 0.502 | 0.773 / 0.782 |
| Uniform soup vs own, two-tower, 104 external patients | 0.847 / 0.879 | 0.964 / 0.956 | 0.555 / 0.471 | 0.778 / 0.853 |
| EMA vs none, WLE model, CV, 641 patients | 0.850 / 0.854 | 0.937 / 0.927 | 0.524 / 0.563 | 0.700 / 0.706 |
| EMA vs none, two-tower, CV, 641 patients | 0.864 / 0.860 | 0.940 / 0.943 | 0.512 / 0.520 | 0.716 / 0.733 |
| EMA vs none, EUS model, CV, 421 patients with EUS | 0.775 / 0.760 | 0.837 / 0.844 | 0.459 / 0.488 | 0.695 / 0.644 |

Rectal column: 522 rectal patients in the CV (361 with EUS for the EUS model), 85 in the external set.

- **Anchoring does not help.** No contrast survives Holm. The smallest Holm p, 0.056, is a loss: binary AUROC −0.009 for WLE-only anchoring. The select split moved a tower in 21 of 30 folds (both tasks, all seeds), and the binary AUROC point estimates fall (−0.007 overall, −0.023 rectal, Holm 0.29 and 0.16), so the select split's gains do not carry to the test fold. On subtype, anchoring stays below the probability average (0.500 vs 0.551, Holm 0.13). Whatever makes the late average better on subtype is not recovered by moving the trained towers' weights.
- **Backbone soups lose to ensembling on binary.** Binary: the WLE soup is worse than the WLE ensemble (−0.044 [−0.095, −0.006], Holm 0.040; rectal −0.088, Holm 0.044), and the others are lower but not significantly. Subtype: the WLE and two-tower soups rise (+0.039, +0.084) and the EUS soup falls (−0.045), all Holm 0.81. Model Stock's balanced accuracy is below the ensemble in 5 of 6 task × model contrasts, significantly in 3 (Holm 0.006), and its binary AUROC drops in all three models (Holm ≤ 0.040). A likely reason: pulling the backbone toward the pretrained weights breaks its match with the head that was trained on it.
- **EMA selection changes no balanced accuracy** on all patients (EUS patients for the EUS model): the smallest Holm p is 0.20. In the rectum the EUS model moves both ways: binary +0.051 (p 0.10), subtype −0.074 (p 0.067). Its one significant effect is a loss: the EMA WLE model calls no NET G2 (0/44 vs 7/44, Holm 0.006; rectal Holm 0.004), and the EUS model drops from 5/26 to 1/26 (p 0.12).
- **Implication:** none of the three edits improves on the reported models, and they stay out of the final recipe. The paper can state that weight-space averaging and interpolation were tried and do not replace output-space ensembling. Lead 1 (the GutCore-GC task vector) has not been run.

---

## 6. Does the model look at the lesion? (explainability and causal checks)

Full interpretation: `EXPLAINABILITY_INFERENCE.md`.

### 6.1 Counterfactual inputs (exp. 36, seed 42; balanced accuracy)

| Run | Lesion crop (as trained) | Full frame | Lesion filled with mean colour | Background patch | Box outline only |
|---|---|---|---|---|---|
| DINOv3 binary | 0.773 | 0.567 | 0.506 | 0.513 | 0.494 |
| EfficientNet-B0 binary | 0.743 | 0.516 | 0.456 | 0.499 | 0.460 |
| DINOv3 subtype | 0.450 | 0.317 | 0.213 | 0.215 | 0.214 |
| ResNet-50 subtype | 0.429 | 0.234 | 0.191 | 0.209 | 0.255 |

- Removing the lesion, or keeping only its box geometry, drops every lesion-crop model to chance (0.5 / 0.2). **This does not show that predictions come from lesion pixels.**
  - The same models also fall to near chance on full frames, which do contain the lesion. All of these inputs are unlike the crops the models trained on, so the collapse cannot separate "needs the lesion" from "fails on unfamiliar input". `FINDINGS.md` §15.8.1 flagged this.
  - Models *retrained* on lesion-free patches kept 68–95% of full-image accuracy (exp. 03). A full-frame-trained two-tower (EfficientNet, seed 42, non-nested) kept 0.627 on lesion-free patches and fell to 0.494 on box outlines.
  - Background mucosa reveals anatomical location, which §5.4 shows is highly predictive. Batch 2 confirms it (§5.8): lesion-free retraining keeps 71% of the binary margin over chance overall, but only 32% inside the rectum.
  - Box geometry alone scores 0.66 binary / 0.35 subtype with a simple classifier (`FINDINGS.md`).
  - Retrained under the nested protocol (§5.8): models trained on lesion-free strips or box outlines reach rectal AUROC 0.59 and 0.62, against 0.79 with the lesion. Inside the rectum, the prediction needs lesion pixels.
- **Full frames do not show that boxes are needed, and nested full-frame training confirms it for binary** (§5.7: DINOv3 0.811 vs 0.797 with crops). Lesion crops still help on subtype and inside the rectum.

### 6.2 Saliency

Source: `experiments/results/43_two_tower_explain/summary.csv`, figure `plots/two_tower_explain/box_energy.png`.

- **Grad-CAM mass inside the box** vs a uniform map's 0.71: WLE 0.71–0.85 depending on backbone; EUS 0.66–0.84. The lesion crop leaves only a 10% margin, so this is a weak test.
- **CAM peak inside the box:**
  - DINOv3: 0.81 (WLE) and 0.76–0.82 (EUS)
  - EfficientNet: 0.72–0.80 (WLE) and 0.43–0.46 (EUS)
  - ConvNeXt: 0.35 on EUS, mostly in the crop margin
- **Sanity check:** median Spearman ρ between trained and tower-randomised CAMs is −0.05 to +0.05 (DINOv3 and EfficientNet). The maps depend on the learned weights (`plots/two_tower_explain/sanity_randomisation.png`).
- **Embedding decodability** (5-NN within each fold model's test patients, `knn_decodability.csv`): centre (Center-1 vs the rest) 0.52–0.64, class 0.68–0.75 (binary).
  - For the binary models, DINOv3 has the lowest centre decodability (0.52) and the highest class decodability (0.75), so there's no sign of a site shortcut in its embedding. For subtype, centre decodability is 0.52–0.62 across backbones (DINOv3 0.58).
  - ConvNeXt has the highest centre decodability (0.64).
- **A non-tissue cue to report:** some EUS frames carry on-screen calipers and measurement text. Example: NonNeoplasm-62 is predicted NET G1 at 1.00. `EXPLAINABILITY_INFERENCE.md` §6.5 lists recurring cues.

---

## 7. Reproducibility and robustness

- **Training curves** (`plots/two_tower_loss/`, `experiments/results/48_two_tower_curves/training_summary.csv`): over 210 folds, the kept checkpoint is at a median epoch of 17 (IQR 10–24), and folds trained a median of 37 epochs. Training loss falls to about 0.2 while select-split loss stays flat or rises after epochs 10–20: classic small-data overfitting, so early checkpoint selection matters.
  - Training loss is class-weighted CE and select loss is plain CE; compare trends, not the gap between them.
- **Compute:** a laptop RTX 5060 (8 GB; 34 runs) and NVIDIA A100 80 GB (cluster; 8 seed runs and the variant runs). Peak memory is ≤5.2 GB per run. Total training wall time is about 47 GPU-hours.
- **Phase 1 hardware (cluster, SLURM):**
  - Batch 1: 64 runs, 56 on A100 80 GB and 8 on RTX 6000 Ada (2 in set A, 6 in set C), one run per GPU job.
  - Batch 2: 120 runs, 109 on RTX 6000 Ada and 11 on A100 (E1 8, E2 3).
    - Set E ran one run per GPU job.
    - At the cluster admin's request, most of F2, G, H, F1 and F3 trained 4 runs per GPU concurrently, each its own process and seed, packed job 14494.
  - OGM-GE reruns: 24 runs, packed 4 per GPU on RTX 6000 Ada.
  - Resumes: one run resumed across two allocations (aux-loss EfficientNet subtype s123, from fold 0 epoch 43); every other run trained in one allocation.
  - Rescoring by 41 reproduced the recorded fold scores exactly for all of batch 2 and the reruns. Batch 1 matched too, except three EfficientNet runs off by one borderline patient each.
  - Old-code OGM-GE runs (`__ogm0.*`) stay on the cluster and are excluded. One completed before the crash fix but is still excluded.
- **Cross-machine check:** the DINOv3 binary seed-42 run was re-trained on the cluster (A100, torch 2.3.1 / transformers 4.57.6) and compared with the laptop (RTX 5060, torch 2.11 / transformers 5.15).
  - Fold assignment, labels and patient order are identical.
  - Fused balanced accuracy is 0.793 vs 0.773 (within one fold SD of 0.04). Per-patient probability correlation is 0.81, and predicted classes agree 87%.
  - Pretrained DINOv3 embeddings match across the two installs to within 4e-6 (`experiments/src/45_two_tower_dinov3_parity.py`).
- **Determinism:** re-scoring a checkpoint reproduces the recorded fold scores exactly for ViT towers. CNN towers can differ by one near-tie patient (fp16 autocast in training vs fp32 re-scoring).
- **Software:**
  - laptop: PyTorch 2.11.0+cu128, torchvision 0.26, transformers 5.15.1, scikit-learn 1.9
  - cluster: PyTorch 2.3.1+cu121, transformers 4.57.6
- **Code map:**

| Script | Purpose |
|---|---|
| 34 | training |
| 35 | seed ensembles |
| 36 | counterfactual gate |
| 40 | split audit |
| 41 | re-scoring, tables, bar graphs |
| 42 | confusion matrices |
| 43 | explainability |
| 44 | statistics |
| 45 | DINOv3 parity |
| 46 | external dataset prep |
| 47 | cross-dataset comparison |
| 48 | training curves |

  The queue script is `experiments/run_two_tower_ablation.sh`.
- **Checkpoints:** laptop runs are on the local results volume. Cluster checkpoints for 9 runs are in a private Hugging Face repo (`RohanRamesh/cadsel-twotower-cluster-checkpoints`).

### 7.1 Leakage and inflation audit (2026-12-04)

An independent audit (Codex) was followed by a second pass that added the round-6 artifacts (Claude). The audit scripts and their private outputs are kept outside the repository, because they list patient image paths.

**Verdict.** No leakage reaches the headline numbers: the fine-tuned GutCore WLE and GutCore + USFM two-tower nested-CV results, and the USFM EUS results. Their point estimates reproduce from the saved patient predictions. Several secondary analyses do leak (listed below) and must not be cited as clean. The headline numbers are retrospective nested-CV estimates for designs chosen on the same cohort. That choice inflates them by little on binary and by a few points on subtype (experiment 84). A confirmatory claim for the final recipe needs a new, untouched cohort.

**Verified clean:**
- **Patient-level splits.** Splits were reconstructed independently from the raw roster: 641 patients, 4,912 frames, 421 with EUS, 522 rectal. The reconstruction matches the test membership, labels and fold of every one of 1,351 CAD-SEL prediction archives. It also matches the fit/select/test sizes of all 1,980 recorded folds.
- **Warm starts.** All 174 warm-start references load single-modality runs with the same seed and memberships.
- **Splits are shared by both tasks.** The strata are subtype plus EUS availability, so binary and subtype use identical splits.
- **Training uses fit patients only.** Class weights and balanced-softmax priors come from the fit patients. Checkpoints, learning-rate plateaus and early stopping use the select split.
- **Normalisation.** The headline towers use fixed pretraining normalisation, not CAD-SEL statistics.
- **No cross-patient duplicate frames.** Exact RGB and 64-px hashes found none. A perceptual-hash scan found 16 candidate pairs, and visual review cleared all 16.
- **Lesion detectors (82).** Each detector is trained on its fold's fit patients only, with the epoch picked on select patients. Every frame's predicted box comes from the detector of the patient's own test fold. The classifier fold equals the detector fold for every patient in all 54 rescored archives.
- **Rescoring is exact.** Rescoring reproduces every recorded fold score of the ViT runs. The 9 mismatches among 1,640 checked folds are all older CNN runs (largest difference 0.0056).
- **External pretraining data (83).** HyperKvasir (Norway) and REAL-Colon are public colonoscopy datasets that do not include CAD-SEL (six Chinese centres). Pretraining uses no labels.

**Confirmed leakage: exploratory only, or replace:**

| Analysis | Mechanism | Use instead |
|---|---|---|
| 52 stacked image + clinical (AUROC 0.926, bal 0.873) | combiner fitted on other folds' OOF predictions from image models that trained on the scored fold | fixed mean: AUROC 0.926, bal 0.844 (§5.9) |
| 50 / 52 operating points, recalibration, net benefit; 80 conformal coverage | thresholds and calibration fitted on OOF predictions with the same dependency | report as exploratory |
| 78 predicted-crop classifiers | classifier fitted on boxes from localizers that trained on its test patients | 82 (detector per outer fold, classifier trained on annotated crops) |
| 79 CORAL centre adaptation | fits the held-out batch it scores (transductive) | the unadapted external baseline |
| 65 / 69 referral quotas | coverage set from the evaluation cohort's own confidence ranking | a batch-coverage estimand, not a per-patient rule |
| CNN towers (169 runs, not the headline) | channel statistics from all CAD-SEL frames | fixed ImageNet statistics |
| 25 legacy runs | the scored fold picked the checkpoint | nested runs only; 34 now requires `--inner-val-fraction` explicitly |

**Inflation that is not leakage:**
- **Design selection (experiment 84, `experiments/results/84_selection_bias/`).** The candidate set is every nested design scored on all 641 patients at 3 seeds: 47 binary and 50 subtype candidates (rerun 2026-12-06 with the round-7 encoders). The bootstrap picks the winner on resampled patients and scores it on the patients left out. It gives:
  - Binary AUROC: about 0.003 below the full-data winner (two-tower GutCore + USFM, 0.943); its lead is 0.010.
  - Binary balanced accuracy: about 0.015 below (0.860).
  - Subtype balanced accuracy: about 0.035 below (GutCore WLE, 0.564; the top two designs differ by 0.003).
  - On rectal patients the selected design scores 0.864 / 0.707 / 0.416, against the full-data winner's 0.871 / 0.734 / 0.457.
  - So binary rankings are stable, while the subtype "best design" is partly noise. Choices made before the nested protocol (lesion crop, freeze policy, learning rate) are not in the candidate set, so this is a lower bound.
- **Annotated (oracle) boxes (82).** The trained detector localises well: per-patient top-box IoU is 0.772 on WLE and 0.681 on EUS. On WLE, predicted boxes change nothing: binary balanced accuracy 0.864 vs 0.854 annotated, subtype 0.562 vs 0.563. On EUS subtype the boxes matter, so those results are conditional on annotation:
  - USFM EUS-only, rectal patients: 0.329 vs 0.453 (Holm p 0.040).
  - The best subtype ensemble (late GutCore + USFM + echo): EUS patients 0.552 vs 0.601 (Holm 0.018); rectal 0.448 vs 0.536 (Holm 0.010).
- **Location.** 454 of 455 NETs are rectal, so all-patient binary scores mostly reflect location. Rectal-patient results are always reported next to them.

---

## 8. External datasets (same protocol)

Figure `plots/cross_dataset/normalised_balanced_accuracy.png`; table `experiments/results/47_cross_dataset/comparison.csv`.

Research finding: no public dataset pairs WLE with EUS, so CAD-SEL is unique. The closest multimodal colonoscopy data pairs white light with NBI of polyps.

| Dataset | Modalities / model | Units, groups | Task | Seed-42 result | Status |
|---|---|---|---|---|---|
| CAD-SEL | WLE+EUS two-tower | 641 patients | binary / subtype | 0.774 / 0.449 (DINOv3) | done |
| LIMUC (Zenodo 5827695, CC BY) | WL single-backbone | 11,276 images, 564 patients | Mayo 0–3 | DINOv3 bal 0.713 [0.702, 0.723], **QWK 0.847**, AUROC 0.922; EfficientNet bal 0.699, QWK 0.810 | done |
| LIMUC | WL single-backbone | same | remission (Mayo 0–1 vs 2–3) | DINOv3 bal 0.923 [0.917, 0.929], AUROC 0.978; EfficientNet 0.917 | done |
| REAL-colon (figshare 22202866, CC BY) | WL single-backbone, lesion crop | 112 polyps, 44 videos, 4 studies | neoplastic vs hyperplastic | — | **[pending]**: all 44 videos cached and `--check` matches (2026-11-07); 2 runs not launched, low priority, supplement only |
| CPC-Paired | WL+NBI two-tower | about 420 pairs | adenoma vs hyperplastic | — | **[pending]**: download host unverified |
| PIBAdb (IIS Galicia Sur biobank) | WL+NBI two-tower | 1,176 polyps | neoplastic vs hyperplastic, subtype | — | **[pending]**: access request (drafts prepared) |
| PICCOLO (Basque Biobank) | WL+NBI two-tower | 76 lesions, 40 patients | neoplastic vs hyperplastic | — | **[pending]**: access request |

Caveats:
- The tasks differ, so compare normalised balanced accuracy and behaviour, not raw scores. Normalised scores: CAD-SEL binary 0.55 and subtype 0.31; LIMUC Mayo 0.62 and remission 0.85.
- LIMUC's QWK of 0.847 under patient-level nested CV is in the range LIMUC papers report. Verify against the specific baselines before claiming parity; see `LITERATURE_REVIEW.md` or add LIMUC papers to it.
- REAL-colon has a centre–class confound: study 002 is mostly hyperplastic (31 vs 7) and study 004 mostly neoplastic (17 vs 2). Report it, and consider a leave-one-study-out check.

---

## 9. Limitations (state these in the paper)

1. **Oracle lesion boxes (binary and WLE: resolved; EUS subtype: not).** Lesion-crop inputs use ground-truth boxes at test time. Full-frame models trained under the same protocol match them on binary (§5.7), and the fine-tuned GutCore WLE models score the same on boxes from a trained detector (82; §7.1). EUS subtype results lose part of their gain with predicted boxes, so they are conditional on annotated boxes.
2. **No untouched hold-out set.** Freeze policy, LR, modality dropout and lesion crop were tuned on the same 641 patients, before the nested protocol. The nested CV removes checkpoint-selection leakage, not design-choice leakage. The backbones for seeds 123/7 were originally chosen on seed-42 outer-fold scores; all 7 are now complete at 3 seeds, which removes that particular bias. Experiment 84 sizes the remaining choice among the nested designs (§7.1).
3. **Single-centre dominance.** 537 of 641 patients are from Center-1, so the results say little about other hospitals. An external-centre split is possible (`--external-test-centres`, Centres 2–6 = 104 patients) but not yet run.
4. **Class imbalance.** Leiomyoma has 24 patients and NET G2 has 44, so minority-class CIs are wide. NET G2 recall is about 0.09.
5. **EUS for 421 of 641 patients only.** Fusion can only be evaluated on that subset, and the gated design falls back to WLE.
6. **Whole-dataset normalisation stats** for the CNN towers (`MODALITY_STATS`): a minor, non-label leak of the pixel distribution.
7. **Saliency is supporting evidence only.** The causal claim rests on the counterfactual gate (§6.1).
8. **Mixed hardware.** 34 of the 42 ablation runs were trained on the laptop and 8 on the cluster. The cross-machine check (§7) shows the difference is within seed noise.
9. **Location confounds the binary task.** Almost all NETs are rectal, so all-patient scores mostly reflect location (§5.4). Report rectal results alongside them.
10. **Size provenance is unknown.** If size comes from the resected specimen, it cannot be used before diagnosis. `clinical_no_size` is reported for that reason.
11. **EUS availability depends on the label** and feeds the gate. The effect looks small: within a class, mean P(NET) moves by at most 0.05 between patients with and without EUS. A run with the flag removed is planned.
12. **Modality-dropout bug** in all 42 reported runs (§3.1).
13. **Selection bias.** Only histologically confirmed, resected lesions with good-quality images are included, and every image contains a lesion.
14. **No clinician comparison.** Comparable SEL papers report one.
15. **Packed, mixed-hardware training.** Batch 2 trained mostly on RTX 6000 Ada, many runs 4 per GPU concurrently (§7). Every run is its own process and seed and rescoring reproduced every recorded score, but the hardware differs between batches.
16. **Small external sets.** Held-out centres give 104 and 68 patients with 1–6 patients in each minority subtype class, so external subtype results are not interpretable and the site-shift finding is exploratory.

---

## 10. Figure list (suggested paper figures first)

| # | File | Suggested caption |
|---|---|---|
| F1 | `diagrams/04_two_tower_efficientnet_td.mmd` (re-draw for DINOv3) | Two-tower architecture: per-modality towers, attention pooling over frames, gated fusion |
| F2 | `plots/two_tower_ablation/two_tower_ablation_binary_by_modality.png` and `..._subtype_by_modality.png` | Backbone ablation: balanced accuracy, AUROC and F1 per input view, mean over 3 seeds, fold-SD whiskers |
| F3 | `plots/two_tower_stats/bootstrap_forest.png` | Balanced accuracy with 95% patient-level bootstrap CIs, seed 42 and 3-seed ensembles |
| F4 | `plots/two_tower_confusion/cm_subtype_fused_ens_grid.png` (+ binary) | Confusion matrices, 3-seed ensembles, all 7 backbones |
| F5 | `plots/two_tower_confusion/cm_subtype_fusion_delta_s42_grid.png` | What EUS changes: fused minus WLE-only counts on the 421 patients with EUS |
| F6 | `plots/cross_dataset/cadsel_fusion_strategies.png` | End-to-end fusion vs late fusion of separately trained towers |
| F7 | `plots/two_tower_explain/counterfactual_retention.png` | Counterfactual inputs: lesion pixels are necessary, the crop is necessary |
| F8 | `plots/two_tower_explain/gallery_dinov3_vits16_subtype.png` | Grad-CAM examples (contains patient images; the dataset is CC BY, cite it) |
| F9 | `plots/two_tower_stats/roc_binary.png`, `calibration_selective.png` | ROC curves and operating points; calibration and refer-to-expert curves |
| F10 | `plots/cross_dataset/normalised_balanced_accuracy.png` | Same protocol on CAD-SEL and LIMUC (REAL-colon pending) |
| S1 | `plots/two_tower_loss/loss_*_grid.png`, `selectbal_*_grid.png` | Training curves for all runs |
| S2 | `plots/two_tower_explain/box_energy.png`, `sanity_randomisation.png`, `embedding_knn_decodability.png`, `vit_cls_attention_*.png` | Saliency checks |
| S3 | `plots/two_tower_ablation/two_tower_ablation_*_{fused,wle_only,eus_only,fused_paired}.png` | Full metric panels per view |
| S4 | `plots/two_tower_confusion/cm_*_s42_grid.png`, `single/` | Seed-42 and per-modality confusion matrices |

---

## 11. Claims ledger (what the evidence supports)

| Claim | Evidence | Strength |
|---|---|---|
| DINOv3 towers give the best binary performance | 3-seed mean 0.774, ensemble 0.806; significantly beats ResNet-50 / ConvNeXt ensembles | moderate: top-4 differences are within noise |
| Self-supervised DINOv3 also leads on subtype on average | 3-seed mean 0.455; but the MobileViT ensemble is 0.509 (n.s.) | weak |
| Learned WLE+EUS fusion adds little over WLE | Fused − WLE ≤ 0.02 on average; on paired subtype, fused < WLE-only for DINOv3; also true inside the rectum | strong |
| Location explains most of the binary task | "Rectum means NET" 0.816; clinical model 0.826 vs best image ensemble 0.806 | strong; check size provenance |
| Images add information beyond location | Rectal AUROC 0.784 vs clinical 0.640; images + clinical AUROC 0.914 vs 0.868 overall | strong on AUROC; balanced-accuracy gain is not significant after Holm with size included |
| EUS adds subtype value when trained separately | Rectal late fusion +0.09 at seed 42; as 3-seed ensembles it ties the WLE model | **not confirmed** (§5.7) |
| EUS adds accuracy within the training hospitals | 8 fusion strategies × 2 backbones × 2 tasks vs a separate WLE model, 3 seeds: none significant after Holm; small binary AUROC gains (+0.01 to +0.04) | strong for "little or nothing" |
| Binary result transfers to unseen centres | AUROC 0.886 (Centres 2–6), 0.864 (Center-3); images beat clinical inside the rectum there | moderate: 104 and 68 patients |
| EUS makes the model robust to unseen centres | WLE models drop 0.08–0.14 balanced accuracy at held-out centres, EUS models do not; two-tower beats WLE model at Center-3 (+0.152, Holm 0.016) | exploratory: consistent across 2 backbones and 2 sites, small external sets; EUS equipment was identical across centres, white-light scopes were not |
| No training strategy fixes the under-used EUS tower | Aux loss, OGM-GE (α 0.1, 0.8), warm start, symmetric fusion: none beats the re-baseline after Holm; warm start best (binary +0.021) | strong |
| The EUS tower is under-used by end-to-end training | Dedicated EUS model ≫ the two-tower EUS view; late fusion ≥ two-tower | strong at seed 42; confirm at 3 seeds |
| Late fusion of separate towers beats end-to-end fusion on subtype | Seed 42: DINOv3 +0.105 [+0.037, +0.177]; 3-seed ensembles vs the re-baseline: −0.016 | **withdrawn**: a seed-42 effect |
| Predictions rely on lesion pixels | Retrained lesion-free models: 0.71 binary overall (location context), rectal AUROC 0.59 vs 0.79 with the lesion | **established inside the rectum**; overall performance partly reflects location context |
| The result needs ground-truth lesion boxes | Nested full-frame two-tower matches crops on binary (0.811 vs 0.797) | **refuted for binary**; crops still help subtype and the rectum |
| No centre shortcut in the DINOv3 embedding | Centre 5-NN bal 0.52 | moderate (Center-1 dominates) |
| Attention pooling over frames is needed | Mean pooling matches it in the WLE, EUS and two-tower models on both tasks: full-population differences ≤ 0.014 balanced accuracy, smallest Holm p 0.064 (§5.11) | **not supported**: no detectable effect; CIs about ±0.02 to ±0.035 binary, ±0.05 to ±0.08 subtype |
| Editing the fine-tuned weights improves the models | Anchoring the two-tower's towers toward their single-modality weights: no contrast survives Holm. Seed backbone soups at Centres 2–6: below the 3-seed ensemble on binary (WLE −0.044, Holm 0.040), Model Stock worse still. EMA selection: no balanced-accuracy change, NET G2 recall of the WLE model 7/44 → 0/44 (Holm 0.006) (§5.12) | **not supported**: output-space ensembling stays the better use of several models |
| The pipeline runs on another dataset | LIMUC QWK 0.847, remission bal 0.923 | weak: retrained on a different disease with one modality, so not external validation and no test of fusion |

---

## 12. Open items before submission (updated 2026-11-17)

**Done:** batches 1 and 2 (208 runs plus 24 OGM-GE reruns), analysed in §5.7–§5.8. No cluster jobs running.

**Needed for any reputable journal (compute and analysis):**
1. Lock the final model and primary endpoint before the final analysis, and commit the analysis plan. Proposed: full-frame DINOv3 two-tower plus clinical variables; primary endpoint binary AUROC of images + clinical vs clinical alone, on all patients and on rectal lesions.
2. Fit the image + clinical combination inside the training folds (stacking) instead of an equal average, and report it on the external centres.
3. Redo the clinical-utility analysis (§5.6) on the final model: recalibration, cross-fitted operating points, decision curves, subgroups (centre, size, sex, age), internal and external.
4. Uncertainty covering both seeds and patients; Holm over the pre-specified family only.
5. Rescore with all frames instead of 4 sampled with replacement (one GPU scoring job).
6. Error analysis: the patients every model gets wrong, NET G2 (recall about 0.09), the grade-merged task.
7. Table 1: cohort characteristics by class (age, sex, size, location, centre, EUS availability).

**Raises the paper a tier:**
8. Reader study: 2–4 endoscopists, 100–150 stratified cases, WLE then WLE + EUS, then with the model's output.
9. Ask the CAD-SEL authors how Size was measured. If it comes from the resected specimen, the clinical model must drop it.
10. Domain-specific backbones (an endoscopy or ultrasound foundation model), or a stated argument for DINOv3.
11. A second paired-modality dataset (WL + NBI), only if an access request succeeds.

**Writing and release:**
12. Manuscript in the target journal's format; final figure set (study flow, architecture, image vs clinical vs combined, EUS value forest plot, full frame vs crop, calibration and decision curves, external centres).
13. Literature update: multimodal imbalance (OGM-GE, Gradient Blending, unimodal ensembles), the ESGE 2022 SEL guideline, rectal NET management, endoscopy foundation models.
14. Reporting checklist: TRIPOD+AI, or CLAIM 2024 for an imaging venue; STARD-AI if the reader study is added.
15. Release: tagged code, fold assignments, out-of-fold predictions, model card, Zenodo DOI; weights public or on request.
16. Housekeeping: `report/main.tex` and the review deck still quote the old non-nested 0.81 / 0.54; LIMUC and REAL-colon to a supplement or dropped.
