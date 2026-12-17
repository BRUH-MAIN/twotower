# Explainability plots (exp. 43): what each plot shows and what it supports

Compiled 2026-10-21 from a visual pass over all 36 plots plus the CSVs behind them. Every plot has its own entry below, with its path.

## 0. Read this first

### Where the plots are

| Set | Count | Path | Note |
|---|---|---|---|
| Per-backbone Grad-CAM galleries | 14 | `plots/two_tower_explain/gallery_<backbone>_<task>.png` | Both tasks × 7 backbones |
| One-patient, seven-tower figures | 14 | `plots/two_tower_explain/cross_backbone_<task>_<class>_<patient>.png` | 4 binary + 10 subtype patients |
| ViT Grad-CAM vs CLS attention | 2 | `plots/two_tower_explain/vit_cls_attention_{binary,subtype}.png` | DeiT-S and DINOv3-S |
| Randomisation sanity check | 1 | `plots/two_tower_explain/sanity_randomisation.png` | |
| Aggregate charts | 5 | `plots/two_tower_explain/{box_energy,counterfactual_retention,embedding_knn_decodability,gate_and_eus_contribution_binary,gate_and_eus_contribution_subtype}.png` | **Not in this working tree.** They are tracked on branch `final-review` and disappeared when the checkout moved to `external-datasets`. To open one without switching branches: `git show final-review:plots/two_tower_explain/box_energy.png > /tmp/box_energy.png` |

- The 31 PNGs in `plots/two_tower_explain/` are untracked here, and the per-patient ones embed real CAD-SEL frames. The handoff notes the public repo excludes the dataset, so do not publish the galleries, cross-backbone or ViT figures without deciding that first.
- Data behind the plots: `experiments/results/43_two_tower_explain/` (`summary.csv`, `sanity_randomisation.csv`, `knn_decodability.csv`, per-run `*__patients.csv` / `*__frames.csv` / `*__embed.npz` / `*__gallery.npz`, `verification.json`). Code: `experiments/src/43_two_tower_explain.py` (compute), `43_two_tower_explain_plots.py` (figures).
- **New supplementary checks** that several statements below rely on: `experiments/src/43_two_tower_explain_extra.py`, output in `experiments/results/43_two_tower_explain/extra_checks.txt`. It needs no GPU and no dataset images.

### How the maps were made (from the code)

- Seed-42 nested-CV runs, 7 backbones × 2 tasks (binary NET vs non-NET; 5-way subtype). Each patient is explained by the fold model whose outer test fold contains them, so no model saw the patient in training or selection.
- Grad-CAM is taken from the **fused logit of the predicted class**: the last conv stage for CNNs and MobileViT; for DeiT-S and DINOv3 the token sequence entering the last block. The CLS-attention maps are class-agnostic, last-layer, mean over heads.
- Each map is **normalised per frame**, so every frame shows a blob however weak the signal. Opacity cannot tell you the absolute strength of evidence.
- All inputs are lesion crops built from the **ground-truth (oracle) box plus a 10 % margin**. The box therefore covers ≈ 0.70-0.71 of the crop, which is the "uniform map" baseline in the box-energy chart.
- Probabilities were re-computed and matched against the cached OOF predictions before plotting (`verification.json`): 14 runs × 641 patients, max |Δp| = 0.018 (ResNet-50 subtype), one prediction flip (MobileViT subtype, Δp = 0.001).

### Cohort facts that shape what you can conclude

- 641 patients; **537 (84 %) from Center-1**; 421 have EUS.
- Binary: 455 NET / 186 non-NET. Subtype: NET_G1 411, NET_G2 44, Leiomyoma 24, Lipoma 96, NonNeoplasm 66. Paired (EUS) patients: NET_G1 299, NET_G2 26, Leiomyoma 14, Lipoma 49, NonNeoplasm 33.
- One seed, no CIs on any aggregate chart. Fold-level noise on the headline metrics is of the order ±0.04 (handoff).

### Evidence tags

**[Measured]** = computed from data or counted in the plot. **[Reading]** = my visual reading of a few patients; illustrative, not general. **[Hypothesis]** = plausible, not tested here.

---

## 1. Bottom line

1. **The saliency is not a trustworthy localisation signal on its own.** Grad-CAM mass inside the lesion box is only modestly above a uniform map on WLE (+0.00 to +0.14) and about at chance on EUS for 8 of 14 task×tower cells ([box_energy](#21-box_energypng)) [Measured].
2. **The causal check is the stronger evidence, and it supports "predictions come from lesion pixels".** Replacing the lesion with mean colour, swapping in a lesion-free patch or showing only the box outline drops every gated model to about chance ([counterfactual_retention](#22-counterfactual_retentionpng)) [Measured]. It does **not** show the models use the *right* lesion features.
3. **Maps depend on the trained weights** (randomisation median ρ ≈ 0), but only two of seven backbones were tested, on fold 0 ([sanity_randomisation](#26-sanity_randomisationpng)) [Measured].
4. **Where saliency sits barely predicts whether the patient is classified correctly.** Patient-level AUROC of in-box lift vs correctness is 0.41-0.71 with inconsistent sign across towers; mean ≈ 0.51-0.59 ([§6.1](#61-does-saliency-location-predict-correctness)) [Measured].
5. **Errors are properties of the patient, not of the tower.** 17 binary and 64 subtype patients are wrong in all seven architectures, against 0.0 and 4.4 expected if towers erred independently ([§6.2](#62-errors-cluster-by-patient)) [Measured; the independence null is crude].
6. **The consistently wrong patients are the minority classes.** Subtype: NET_G2 wrong in all 7 for 19/44 patients (43 %), NonNeoplasm 19/66 (29 %), Leiomyoma 5/24 (21 %), NET_G1 11/411 (3 %). Only Lipoma is reliably right (46/96 right in all 7) ([§6.3](#63-who-the-consistently-wrong-patients-are)) [Measured].
7. **Adding EUS helps the majority class and costs the minorities.** Net prediction flips from adding EUS, summed over the seven towers: NET +135 / non-NET −17 (binary); NET_G1 +412, Lipoma +34, NET_G2 −10, Leiomyoma −10, NonNeoplasm −43 (subtype) ([§6.4](#64-what-adding-eus-does)) [Measured]. This matches the earlier confusion-matrix finding and the ≤ 0.02 balanced-accuracy gain.
8. **Several recurring visual cues are not tissue**: specular glints on WLE, and caliper/marker graphics on EUS ([§6.5](#65-recurring-non-tissue-cues-for-human-review)). I could only see this in a handful of patients [Reading]. Whether it drives predictions is untested here.

---

## 2. Aggregate plots

### 2.1 `box_energy.png`

Path: `plots/two_tower_explain/box_energy.png` (branch `final-review`). Data: `experiments/results/43_two_tower_explain/summary.csv`.

**Shows.** Per backbone, task and modality: the share of Grad-CAM mass inside the GT lesion box (left two columns) and how often the CAM peak falls inside it (right two). Dashed line = what a uniform map scores (≈ 0.71 WLE, 0.70 EUS, because the box fills most of the crop).

**Numbers [Measured]** (lift = mass share − uniform baseline; binary / subtype):

| Tower | WLE mass lift | EUS mass lift | WLE peak-in-box | EUS peak-in-box |
|---|---|---|---|---|
| EfficientNet-B0 | +0.09 / +0.12 | −0.01 / −0.01 | 0.72 / 0.80 | **0.43 / 0.46** |
| ResNet-50 | +0.14 / +0.11 | +0.04 / +0.06 | 0.83 / 0.74 | 0.62 / 0.72 |
| ConvNeXt-Tiny | +0.07 / 0.00 | −0.03 / −0.04 | 0.65 / 0.52 | **0.36 / 0.35** |
| MobileNetV3-L | +0.10 / +0.14 | **+0.14** / +0.07 | 0.73 / 0.86 | **0.83** / 0.66 |
| MobileViT-S | 0.00 / +0.02 | −0.02 / 0.00 | **0.50 / 0.56** | 0.51 / 0.49 |
| DeiT-S | +0.03 / +0.02 | −0.04 / −0.02 | 0.79 / 0.74 | 0.61 / 0.67 |
| DINOv3-S | +0.03 / +0.03 | 0.00 / +0.02 | 0.81 / 0.79 | 0.76 / **0.82** |

**Inference.**
- WLE: lift over uniform runs from 0.00 (MobileViT-S binary, ConvNeXt-Tiny subtype) to +0.14 (ResNet-50 binary, MobileNetV3-L subtype); the other cells are +0.02 to +0.12. In-box concentration on WLE is real but modest, and absent for MobileViT-S.
- EUS: 8 of 14 task×tower cells are within ±0.03 of uniform, 4 are above (ResNet-50 and MobileNetV3-L, both tasks) and 2 below. For EUS the maps are mostly **not** concentrated on the lesion.
- EUS **peak** location is the sharpest result: EfficientNet-B0, ConvNeXt-Tiny and MobileViT-S peak inside the box in only 35-51 % of frames, well below the ≈ 70 % a random location would give. Their hottest spot is *more often outside* the lesion than chance. DINOv3-S (0.76 / 0.82) and MobileNetV3-L (binary 0.83) are the two clear exceptions.
- Mass and peak can disagree: DINOv3-S has near-uniform WLE mass (+0.03) but peak-in-box 0.79-0.81, i.e. sharp peaks inside a diffuse haze.
- MobileViT-S has WLE mass ≈ uniform and peak-in-box 0.50-0.56: its WLE maps are broad washes ([galleries](#4-per-backbone-galleries)).

**Limits.** Oracle box; a 0.70 floor leaves little dynamic range; CNN maps are 7×7 and ViT maps 14×14 upsampled; the box is rectangular and includes background corners. §6.1 shows this metric barely tracks correctness.

### 2.2 `counterfactual_retention.png`

Path: `plots/two_tower_explain/counterfactual_retention.png` (branch `final-review`). Data: `experiments/results/36_joint_fusion_counterfactual__joint_*__s42.json`.

**Shows.** Balanced accuracy of each gated lesion-crop checkpoint when the input is replaced: as trained, full frame, lesion filled with mean colour, a lesion-free background patch, and a white box outline on black. Second number = retention, (variant − chance) / (lesion crop − chance). Dashed = chance.

**Numbers [Measured]** (bal. acc.; chance = 0.50 binary, 0.20 subtype):

| Task | Tower | Crop (as trained) | Full frame | Lesion filled | Bg patch | Box only |
|---|---|---|---|---|---|---|
| binary | EffNet-B0 | 0.743 | 0.516 | 0.456 | 0.499 | 0.460 |
| binary | MobileNetV3-L | 0.770 | 0.536 | 0.507 | 0.496 | 0.503 |
| binary | MobileViT-S | 0.754 | 0.547 | 0.520 | 0.522 | 0.481 |
| binary | DeiT-S | 0.760 | 0.529 | 0.506 | 0.494 | 0.521 |
| binary | DINOv3-S | 0.773 | 0.567 | 0.506 | 0.513 | 0.494 |
| subtype | EffNet-B0 | 0.415 | 0.254 | 0.196 | 0.207 | 0.198 |
| subtype | ResNet-50 | 0.429 | 0.234 | 0.191 | 0.209 | 0.255 |
| subtype | DeiT-S | 0.386 | 0.236 | 0.201 | 0.215 | 0.199 |
| subtype | DINOv3-S | 0.450 | 0.317 | 0.213 | 0.215 | 0.214 |

**Inference.**
- Removing or hiding the lesion, or leaving only the box geometry or a lesion-free patch, takes every model to chance (retention −18 % to +9 % binary, −4 % to +8 % subtype, apart from ResNet-50's +24 % on box-only subtype). So these predictions are **not** driven by context outside the lesion or by box shape.
- This sits alongside the earlier finding that labels are 68-95 % recoverable from lesion-free crops in an *un*-gated probe: the information exists in the dataset, but these trained models do not rely on it.
- Full frames retain 6-25 % (binary) and 15-47 % (subtype, DINOv3-S highest). That is a distribution shift as much as a context test (scale and field of view change), so "full frame fails" does not by itself show context reliance. It does show the models need the box-defined crop.
- EfficientNet-B0 scores *below* chance on two binary variants (0.456, 0.460): systematic anti-prediction. Worth a look, but within fold noise.

**Limits.** Only 9 of 14 runs were gated (ResNet-50 and ConvNeXt-Tiny binary; ConvNeXt, MobileNetV3, MobileViT subtype are empty). One seed. The test shows the lesion region matters, not that the model uses clinically meaningful features.

### 2.3 `embedding_knn_decodability.png`

Path: `plots/two_tower_explain/embedding_knn_decodability.png` (branch `final-review`). Data: `experiments/results/43_two_tower_explain/knn_decodability.csv`.

**Shows.** Leave-one-out 5-NN balanced accuracy in each model's 256-d fused embedding, within its own test fold: decoding the class, and decoding the centre (Center-1 vs 2-6).

**Numbers [Measured]:**

| Tower | binary: class | binary: centre | subtype: class | subtype: centre |
|---|---|---|---|---|
| EffNet-B0 | 0.73 | 0.59 | 0.32 | 0.59 |
| ResNet-50 | 0.68 | 0.53 | 0.32 | 0.57 |
| ConvNeXt-T | 0.73 | **0.64** | 0.32 | **0.62** |
| MobileNetV3-L | 0.73 | 0.61 | 0.34 | 0.58 |
| MobileViT-S | 0.73 | 0.57 | 0.33 | 0.52 |
| DeiT-S | 0.75 | 0.54 | 0.32 | 0.58 |
| DINOv3-S | **0.75** | **0.52** | **0.37** | 0.58 |

Chance: 0.50 (binary class, centre) and 0.20 (subtype class).

**Inference.**
- Scaled to the achievable range, ((acc − chance) / (1 − chance)): for binary models class decodability is 0.35-0.50 and centre decodability 0.04-0.27. The binary embeddings carry far more diagnosis than site. DINOv3-S is the cleanest (0.50 vs 0.04). ConvNeXt-Tiny has the most site information (0.27).
- For subtype models the picture is different: class decodability is only 0.14-0.21 of range while centre decodability is 0.04-0.24. The five-class embeddings are **not** much more class-specific than site-specific.
- The warning pattern the subtitle describes (high centre, low class) is not seen for any binary model, and is ambiguous for subtype.

**Limits.** ~128 test patients per fold, with ≈ 9 NET_G2 and ≈ 5 Leiomyoma per fold: 5-NN cannot recover such small classes, so subtype class decodability is floor-limited. Center-1 is 84 % of the data, and centre is correlated with class, so centre decodability is not a causal measure of shortcut use.

### 2.4 `gate_and_eus_contribution_binary.png`

Path: `plots/two_tower_explain/gate_and_eus_contribution_binary.png` (branch `final-review`).

**Shows.** Left: mean `GatedFusion` gate (fused = g·proj([WLE,EUS]) + (1−g)·WLE; g≈0 means WLE only) over the 421 patients with EUS, with the IQR across patients. Right: mean change in the true class's probability when EUS is added (fused − WLE-only), by class.

**Numbers [Measured].** Gate means 0.49 / 0.49 / 0.49 / 0.51 / 0.56 / 0.52 / 0.53 (EffNet, ResNet, ConvNeXt, MobileNetV3, MobileViT, DeiT, DINOv3). Change in P(true class):

| Tower | NET (n=325) | non-NET (n=96) | flips | wrong→right | right→wrong |
|---|---|---|---|---|---|
| EffNet-B0 | −0.004 | +0.052 | 34 | 19 | 15 |
| ResNet-50 | +0.026 | −0.018 | 32 | 28 | 4 |
| ConvNeXt-T | +0.070 | −0.066 | 37 | 28 | 9 |
| MobileNetV3-L | +0.049 | +0.002 | 35 | 25 | 10 |
| MobileViT-S | +0.059 | +0.063 | 53 | 38 | 15 |
| DeiT-S | +0.125 | −0.101 | 60 | 42 | 18 |
| DINOv3-S | +0.060 | −0.054 | 35 | 22 | 13 |

**Inference.**
- Every gate sits at ≈ 0.5 with a tight IQR, so no tower learned to ignore EUS and none learned to depend on it fully. A near-constant ≈ 0.5 is also what a gate near its untrained sigmoid output would show. The plot cannot separate "learned a 50/50 mix" from "barely trained, input-insensitive". It averages over 256 units, which could hide a split into 0s and 1s [Hypothesis; check the unit-level gate histogram].
- EUS raises P(true class) for NET in 6 of 7 towers (up to +0.125) and lowers it for non-NET in 4 of 7 (down to −0.10). EUS pushes towards NET.
- Raw prediction flips are net positive for every tower (+4 to +24 patients of 421), but that is plain accuracy, driven by the 325 NET patients (net flips by true class summed over towers: NET +135, non-NET −17).

**Limits.** One seed; means hide spread; non-NET has only 96 paired patients.

### 2.5 `gate_and_eus_contribution_subtype.png`

Path: `plots/two_tower_explain/gate_and_eus_contribution_subtype.png` (branch `final-review`).

**Numbers [Measured].** Gate means 0.49 / 0.49 / 0.48 / 0.50 / 0.58 / 0.52 / 0.57; DINOv3-S and MobileViT-S have the widest IQR. Change in P(true class) when EUS is added:

| Tower | NET_G1 (299) | NET_G2 (26) | Leiomyoma (14) | Lipoma (49) | NonNeoplasm (33) |
|---|---|---|---|---|---|
| EffNet-B0 | +0.053 | −0.048 | −0.058 | +0.145 | −0.035 |
| ResNet-50 | +0.082 | −0.018 | −0.014 | +0.115 | −0.047 |
| ConvNeXt-T | +0.076 | −0.009 | −0.015 | +0.051 | −0.050 |
| MobileNetV3-L | +0.137 | 0.000 | −0.002 | +0.033 | −0.099 |
| MobileViT-S | +0.106 | −0.015 | **−0.139** | +0.126 | −0.054 |
| DeiT-S | +0.077 | +0.040 | −0.021 | +0.096 | −0.079 |
| DINOv3-S | +0.133 | −0.046 | −0.027 | +0.068 | **−0.157** |

**Inference.**
- A consistent three-way split: EUS **helps NET_G1 and Lipoma in all 7 towers**, **hurts NonNeoplasm in all 7**, and is neutral-to-negative for NET_G2 (6 of 7 ≤ 0) and Leiomyoma (7 of 7 ≤ 0).
- Net flips by true class summed over the 7 towers: NET_G1 +412, Lipoma +34, NET_G2 −10, Leiomyoma −10, NonNeoplasm −43. Raw accuracy gains from EUS come almost entirely from the majority class.
- This is the quantitative form of the confusion-matrix result that EUS pulls minority classes into NET_G1.

**Limits.** NET_G2 (26) and Leiomyoma (14) are tiny; their means are noisy. One seed. The probabilities come from one model evaluated with a masked modality, not from a separately trained WLE-only model.

### 2.6 `sanity_randomisation.png`

Path: `plots/two_tower_explain/sanity_randomisation.png`. Data: `experiments/results/43_two_tower_explain/sanity_randomisation.csv`.

**Shows.** Spearman ρ between the trained model's Grad-CAM and the Grad-CAM after both towers are re-initialised (fusion head kept), one dot per frame slot, for EfficientNet-B0 and DINOv3-S on both tasks, fold-0 test patients. Right: one WLE example (input / trained / randomised) for each of EfficientNet-B0's two tasks.

**Numbers [Measured].** Median ρ: EffNet binary −0.02, EffNet subtype +0.01, DINOv3 binary +0.05, DINOv3 subtype −0.05 (modalities pooled, as plotted). Over all 1,340 values the median is −0.003. By modality: DINOv3 subtype **EUS median −0.19** (mean −0.15; n=144), DINOv3 subtype WLE +0.08. The share of frames with |ρ| > 0.3 is 12-39 % per group×modality.

**Inference.**
- Trained and randomised maps are uncorrelated on average, so the Grad-CAMs depend on what the model learned (the test passes in its basic form).
- Pooling WLE and EUS hides a systematic **negative** correlation for DINOv3-S subtype on EUS (−0.19): its trained and randomised EUS maps are anti-aligned more often than chance. Not alarming, but it shows the pooled median is not the whole story.
- The wide spread (±0.5, 12-39 % of frames with |ρ| > 0.3) is what coarse maps give: Spearman over 49-196 spatially autocorrelated cells is noisy.
- The two example rows are the same WLE frame (EfficientNet-B0, binary then subtype). The trained map sits at the top-left corner and right edge (binary) and as a diffuse blob over a mucosal fold (subtype). Neither is obviously lesion-shaped [Reading].

**Limits.** Only 2 of 7 backbones; fold 0 only; whole-model re-initialisation, not the layer-by-layer cascade; slots sampled with replacement duplicate some values, so dots overstate independent frames; the y-axis is clipped at −0.6 (some dots sit on the edge). Passing this test is necessary, not sufficient.

---

## 3. ViT towers: Grad-CAM vs CLS attention

### 3.1 `vit_cls_attention_binary.png`

Path: `plots/two_tower_explain/vit_cls_attention_binary.png`.

**Shows.** Four patients (NET_G1-192, NET_G1-403, Lipoma-1, NonNeoplasm-12). For each, the highest-pool-weight WLE and EUS frame with Grad-CAM and CLS attention for DeiT-S and DINOv3-S.

**Inference [Reading].**
- **WLE CLS attention lands on small bright spots.** On NET_G1-192 both ViTs' attention is a few blobs on the specular glints inside the lesion, and on NonNeoplasm-12 DINOv3's peak is a single dark speck at the dome apex. Attention is sparse and point-like, while the Grad-CAMs are broader and noisier: the two views of the same tower disagree.
- **EUS maps are diffuse patches across the whole frame** and do not trace a lesion boundary.
- On NET_G1-403's EUS frame, DINOv3's Grad-CAM and CLS attention highlight the **bottom-left ring with a cyan "x" marker**, not the lesion.
- Lipoma-1's EUS frame is almost black; the maps are blotchy.

**Limits.** Four patients chosen as the most confident correct/wrong; last-layer attention only; attention is not an explanation of the decision.

### 3.2 `vit_cls_attention_subtype.png`

Path: `plots/two_tower_explain/vit_cls_attention_subtype.png`.

**Shows.** The same layout for the ten subtype gallery patients.

**Inference [Reading].**
- The glint pattern repeats: CLS attention on WLE falls on specular highlights in NET_G1-348, Leiomyoma-0, Lipoma-28 and NonNeoplasm-4, in DeiT-S and DINOv3-S alike. Glints appear in correct and wrong cases, so they look like a non-specific attractor.
- The most lesion-faithful EUS maps are on Leiomyoma-0 (DINOv3 Grad-CAM and attention on the dark hypoechoic core) and NET_G2-11 (DINOv3 attention on a central dark circle).
- Leiomyoma-18's EUS is nearly black with a bright sliver at the right edge, and its WLE has a black band; the maps sit on the sliver/edge. There is almost no lesion content in this crop.
- NonNeoplasm-62's EUS frames are covered in large cyan crosses and a "D" label; blue overlay appears around them in both ViTs.

**Limits.** As for 3.1.

---

## 4. Per-backbone galleries

Layout in all 14: one row per patient (the most confident correct and the most confident wrong patient per class, **picked from the DINOv3-S run's predictions**). Every distinct WLE frame and then EUS frame shows the predicted-class Grad-CAM, with its attention-pool weight in the title. Because the same patients are shown for every backbone, a row can be "correct" in one gallery and "wrong" in another, and the wrong rows are over-represented by design. **Do not read the correct/wrong counts as accuracy**: cohort error rates are 19-26 % (binary) and 40-53 % (subtype).

### 4.1 Prediction tables for the gallery patients

Binary (✓ right, ✗ wrong; predicted class and confidence):

| Patient (true) | EffNet | ResNet | ConvNeXt | MobNetV3 | MobViT | DeiT | DINOv3 |
|---|---|---|---|---|---|---|---|
| NET_G1-192 (NET) | NET 1.00 ✓ | NET .98 ✓ | NET 1.00 ✓ | NET 1.00 ✓ | NET 1.00 ✓ | NET 1.00 ✓ | NET 1.00 ✓ |
| NET_G1-403 (NET) | non-NET 1.00 ✗ | .97 ✗ | .97 ✗ | .95 ✗ | **.77** ✗ | .99 ✗ | 1.00 ✗ |
| Lipoma-1 (non-NET) | non-NET 1.00 ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| NonNeoplasm-12 (non-NET) | NET .86 ✗ | .65 ✗ | 1.00 ✗ | .99 ✗ | .91 ✗ | **.59** ✗ | 1.00 ✗ |

Subtype:

| Patient (true) | EffNet | ResNet | ConvNeXt | MobNetV3 | MobViT | DeiT | DINOv3 | right in |
|---|---|---|---|---|---|---|---|---|
| NET_G1-348 (G1) | G1 .99 ✓ | G1 .57 ✓ | G1 .43 ✓ | G1 .52 ✓ | Lipoma .48 ✗ | G1 .94 ✓ | G1 1.00 ✓ | 6/7 |
| NET_G1-99 (G1) | G1 .98 ✓ | G1 .45 ✓ | Lipoma .49 ✗ | G2 .58 ✗ | G1 .50 ✓ | G1 .68 ✓ | G2 1.00 ✗ | 4/7 |
| NET_G2-11 (G2) | G2 .93 ✓ | G1 .80 ✗ | Leio .53 ✗ | G1 .60 ✗ | **Lipoma 1.00** ✗ | G1 .36 ✗ | G2 .59 ✓ | 2/7 |
| NET_G2-10 (G2) | G1 .61 ✗ | G1 .71 ✗ | NonNeo .53 ✗ | NonNeo .57 ✗ | G1 .63 ✗ | G1 .57 ✗ | G1 1.00 ✗ | **0/7** |
| Leiomyoma-0 | Leio .25 ✓ | Leio .50 ✓ | NonNeo .44 ✗ | Lipoma .60 ✗ | Lipoma .62 ✗ | Lipoma .67 ✗ | Leio 1.00 ✓ | 3/7 |
| Leiomyoma-18 | Lipoma .30 ✗ | Leio .69 ✓ | Leio .65 ✓ | G1 .83 ✗ | G1 .38 ✗ | Leio .52 ✓ | Lipoma .51 ✗ | 3/7 |
| Lipoma-1 | ✓ 1.00 | ✓ 1.00 | ✓ 1.00 | ✓ .99 | ✓ 1.00 | ✓ 1.00 | ✓ 1.00 | 7/7 |
| Lipoma-28 | G1 .98 ✗ | NonNeo .83 ✗ | NonNeo .43 ✗ | G1 .73 ✗ | G1 .76 ✗ | G1 .99 ✗ | G1 .96 ✗ | **0/7** |
| NonNeoplasm-4 | ✓ .64 | ✓ .75 | ✓ .59 | ✓ .89 | ✓ .59 | ✓ .85 | ✓ .95 | 7/7 |
| NonNeoplasm-62 | G2 .57 ✗ | G2 .90 ✗ | G2 .35 ✗ | G2 .52 ✗ | G2 .84 ✗ | G2 .88 ✗ | G1 1.00 ✗ | **0/7** |

Notable [Measured]: three patients are wrong in all seven towers; for NonNeoplasm-62 all seven predicted a NET grade (six G2, DINOv3 G1); DINOv3-S is 1.00-confident on three of its wrong rows (NET_G1-99, NET_G2-10, NonNeoplasm-62) and MobileViT-S is 1.00-confident (Lipoma) on NET_G2-11.

### 4.2 Binary galleries

All four patients are the same in each of these seven files.

- **`plots/two_tower_explain/gallery_efficientnet_b0_binary.png`.** The cleanest localisation in the set. NET_G1-192: a compact WLE blob at the lesion centre and, on all three EUS frames, a lesion-shaped blob over the hypoechoic area. NET_G1-403 (wrong, 1.00): the map saturates the whole crop on WLE (including the black field-of-view band) and on EUS: a flat overlay, i.e. no localised evidence behind a 1.00-confident error. NonNeoplasm-12 (wrong NET .86): WLE blob at the dome apex. **Inference:** compact lesion-centred maps appear on clean correct cases; a saturated flat map flags that the model has nothing specific to point at.
- **`plots/two_tower_explain/gallery_resnet50_binary.png`.** Smaller, more peripheral blobs. On NET_G1-403 the EUS frames carrying 78 % of the EUS pool weight (0.47 + 0.31) have saliency on the bottom-left ring/"x" marker. **Inference:** the error on this patient comes with marker-region EUS evidence [Reading].
- **`plots/two_tower_explain/gallery_convnext_tiny_binary.png`.** On NET_G1-192 the EUS maps are bands along the top and bottom borders, not the lesion core (consistent with its 0.36 EUS peak-in-box). On NonNeoplasm-12 (wrong NET 1.00) the EUS map is a large central blob over the round hypoechoic core in both frames. **Inference:** the confident error rests on the lesion's own EUS appearance, not on an artefact.
- **`plots/two_tower_explain/gallery_mobilenet_v3_large_binary.png`.** On NET_G1-192 a large blob covers the lesion on the top-weighted EUS frame (0.82), the best-aligned EUS map here. On NonNeoplasm-12 (wrong NET .99) it is a round central blob (0.78) plus a horizontal band along the dome's top rim on WLE.
- **`plots/two_tower_explain/gallery_mobilevit_s_binary.png`.** WLE evidence on NET_G1-192 is a haze over the **surrounding mucosa** with the bright lesion left clear. On NonNeoplasm-12 the WLE band is on the normal mucosa below the dome while the EUS blob is the hypoechoic core. NET_G1-403 is its least confident error (.77).
- **`plots/two_tower_explain/gallery_deit_s_binary.png`.** Speckled scatter of small blobs on every frame (patch-grid noise), no coherent region; NonNeoplasm-12 is a low-confidence error (.59). **Inference:** DeiT-S maps are the least informative visually, though its prediction confidences are the more cautious.
- **`plots/two_tower_explain/gallery_dinov3_vits16_binary.png`.** WLE maps are haze with vessel patterns highlighted; EUS on NET_G1-192 gives one lesion-shaped blob (frame 3, weight .31) and one whole-frame wash (frame 2). On NET_G1-403 the two top-weighted EUS frames (0.50 + 0.31 = 81 %) put saliency on the bottom-left ring/"x" marker, and the prediction is non-NET at 1.00. NonNeoplasm-12 (wrong NET 1.00): a central hypoechoic blob (weight .71).

**Common reading [Reading].** The NonNeoplasm-12 error is shared by all seven towers, and for five of them (ResNet-50, ConvNeXt, MobileNetV3, MobileViT-S, DINOv3) the EUS evidence is on the lesion itself (a round, well-demarcated hypoechoic core), so this looks like a look-alike or a label question rather than a localisation failure. Radiological background (not verified here): such a core is also the classic EUS look of a NET.

### 4.3 Subtype galleries

- **`plots/two_tower_explain/gallery_efficientnet_b0_subtype.png`.** Correct 6/10. When right, the maps are compact lesion-core blobs: Leiomyoma-0 on all three EUS frames, NonNeoplasm-4 EUS blob, NET_G2-11 EUS core. Leiomyoma-0 is right at only 0.25 confidence (an argmax win). Wrong cases: NET_G2-10 (EUS blob near the "+" marker), Lipoma-28 (the pool-weight-1.00 EUS frame has almost no map), NonNeoplasm-62 (86 % of the EUS weight on one of two frames that are both covered in caliper graphics).
- **`plots/two_tower_explain/gallery_resnet50_subtype.png`.** Correct 6/10. Single compact blobs, often on **specular glints** (NET_G2-10 WLE: the glint in all four frames; Lipoma-28; NonNeoplasm-4's glint pair). Leiomyoma-0: EUS blobs on the hypoechoic core in all three frames. Elsewhere EUS maps sit at corners or edges (NET_G2-11, NET_G1-99).
- **`plots/two_tower_explain/gallery_convnext_tiny_subtype.png`.** Correct 4/10. Peripheral maps: crop borders and corners on WLE, and on Leiomyoma-0 a ring on the *surround* with the dark core unhighlighted (predicted NonNeoplasm .44). Lowest confidences in the set (0.35-0.65 outside Lipoma-1).
- **`plots/two_tower_explain/gallery_mobilenet_v3_large_subtype.png`.** Correct 3/10. Central WLE blobs on the lesion; NET_G2-11's EUS blobs sit on the core in three frames yet it predicts NET_G1; Leiomyoma-0 is predicted Lipoma (.60) with the EUS maps on the periphery and lower rim of the core.
- **`plots/two_tower_explain/gallery_mobilevit_s_subtype.png`.** Correct 3/10. Broad hazes covering whole frames (Leiomyoma-0 EUS: the entire crop blue; NET_G2-11: whole-lesion haze), with a 1.00-confident wrong Lipoma on NET_G2-11. **Inference:** high confidence with an unspecific map.
- **`plots/two_tower_explain/gallery_deit_s_subtype.png`.** Correct 5/10. Scattered patch-grid blobs; on NET_G2-10's WLE frames the squares are visibly blocky (14×14 patch resolution).
- **`plots/two_tower_explain/gallery_dinov3_vits16_subtype.png`.** Correct 5/10. Haze plus small dots; on Leiomyoma-0 the EUS dots fall on the dark core. Three wrong rows at 1.00 confidence. NonNeoplasm-62's maps are spread across the caliper graphics.

---

## 5. One-patient, seven-tower figures

Each figure shows one patient's frames (input row) and every tower's predicted-class Grad-CAM underneath, in a fixed row order (EffNet, ResNet, ConvNeXt, MobileNetV3, MobileViT, DeiT, DINOv3). Predictions are in §4.1.

### Binary patients

- **`plots/two_tower_explain/cross_backbone_binary_NET_G1_NET_G1-192.png`** (all correct). The towers agree on the label (≥ 0.98) but **not on where the evidence is**. EfficientNet-B0 and MobileNetV3-L put WLE blobs inside the lesion and EUS blobs on the hypoechoic area. ResNet-50 uses the lesion rim or the crop's bottom edge. ConvNeXt-Tiny's EUS maps are top/bottom bands. MobileViT-S's WLE evidence is the surrounding mucosa (lesion clear); DeiT-S and DINOv3-S are scattered. Agreement on the answer with disagreement on the evidence is the norm [Reading].
- **`plots/two_tower_explain/cross_backbone_binary_NET_G1_NET_G1-403.png`** (wrong in all seven, .77-1.00). EfficientNet-B0's map saturates the crop. ResNet-50, ConvNeXt, MobileNetV3 and DINOv3 each place saliency on the **bottom-left ring/"x" marker** of the EUS frames (four of seven). The WLE frames have a black band covering a third of the field of view and the lesion on the right. The dashed box spans the black band. **Inference:** a consistent confident error with marker-region EUS evidence and an atypical WLE framing [Reading]; a patient to inspect by hand.
- **`plots/two_tower_explain/cross_backbone_binary_Lipoma_Lipoma-1.png`** (all correct, 1.00). WLE maps from EfficientNet-B0, MobileNetV3, MobileViT-S and ResNet-50 mostly sit on the dome's periphery or lower rim rather than on the glittering centre (MobileViT-S has a central-left blob on one frame). DINOv3-S has dots on the glints. The only EUS frame is almost black; maps there are diffuse. **Inference:** an easy case that looks decided by global appearance (a large smooth dome, a dark EUS frame) rather than a localised sign.
- **`plots/two_tower_explain/cross_backbone_binary_NonNeoplasm_NonNeoplasm-12.png`** (wrong in all seven; NET .59-1.00). Four CNNs highlight the same spot: the **dome's apex rim** on WLE. ConvNeXt, MobileNetV3, MobileViT-S and DINOv3 highlight the round hypoechoic EUS core. MobileViT-S's WLE evidence is the normal mucosa below the dome. **Inference:** a shared, lesion-located cue pointing to NET. The figure title is truncated (the canvas is narrower than the title).

### Subtype patients

- **`plots/two_tower_explain/cross_backbone_subtype_NET_G1_NET_G1-348.png`** (6/7 right). A single WLE frame (pool weight 1.00); all five CNN/DINOv3 maps cluster around the two specular glints and lesion centre. The EUS frames are heavily upsampled and blurred (a small lesion magnified); no tower localises a structure there. **Inference:** WLE decides; the EUS tower contributes little visible evidence. MobileViT-S alone says Lipoma (.48).
- **`plots/two_tower_explain/cross_backbone_subtype_NET_G1_NET_G1-99.png`** (4/7). Predictions split across NET_G1, NET_G2 and Lipoma. WLE: EfficientNet-B0, ResNet-50 and MobileNetV3 agree on the upper-central surface; ConvNeXt is at the bottom outside the lesion. EUS has a coarse granular speckle pattern and **no tower localises the lesion interior** (maps at lower edges and corners). DINOv3-S is wrong at 1.00 (NET_G2).
- **`plots/two_tower_explain/cross_backbone_subtype_NET_G2_NET_G2-10.png`** (0/7). A smooth featureless lesion with a bright glint. ResNet-50's WLE blob is on the glint in all four frames; EffNet, ConvNeXt, MobileNetV3 and DINOv3 also have blobs at or next to it. DeiT-S shows blocky 14×14 squares. EUS frames carry a "+" marker (and a ring in one frame); EfficientNet-B0's blob is next to it. **Inference:** the evidence points to a non-tissue highlight [Reading].
- **`plots/two_tower_explain/cross_backbone_subtype_NET_G2_NET_G2-11.png`** (2/7). Five different labels across seven towers. MobileNetV3's EUS blobs are on the core in three frames; MobileViT-S's maps cover the whole lesion and EUS frame, and it is 1.00-confident in Lipoma. **Inference:** the disagreement is large and the maps do not explain it.
- **`plots/two_tower_explain/cross_backbone_subtype_Leiomyoma_Leiomyoma-0.png`** (3/7). A textbook round hypoechoic EUS mass with striated surround. EfficientNet-B0, ResNet-50 and DINOv3 (all correct) put EUS saliency on the dark core in all three frames. ConvNeXt (ring on the *surround*, core clear), MobileNetV3 (lower rim), MobileViT-S (whole frame) and DeiT-S (scatter) are wrong. **Inference:** a tidy single-patient story ("attend the core, get it right") that the cohort-level test does **not** confirm (§6.1).
- **`plots/two_tower_explain/cross_backbone_subtype_Leiomyoma_Leiomyoma-18.png`** (3/7). The lesion is barely in the WLE frames (right edge, black band, a cap rim) and the EUS is nearly black with a sliver. Predictions scatter (Lipoma, Leiomyoma, NET_G1). **Inference:** the input carries almost no lesion information, so the predictions here are not meaningful; consider excluding or flagging such crops. The figure is clipped on the right (title truncated, only one EUS column visible).
- **`plots/two_tower_explain/cross_backbone_subtype_Lipoma_Lipoma-1.png`** (7/7, all ≈ 1.00). As in the binary figure, maps avoid the glints and sit on the periphery or lower rim; the EUS frame is nearly black and the maps there are washes.
- **`plots/two_tower_explain/cross_backbone_subtype_Lipoma_Lipoma-28.png`** (0/7). A yellow bulge with glints that five towers call NET_G1 and two NonNeoplasm. ResNet-50, EffNet and MobileNetV3 have WLE blobs at or near the glints/top; the EUS maps are broad regions with no sharp core. **Inference [Hypothesis]:** yellow submucosal colour is a shared appearance for NET and lipoma, and the EUS tower is not separating them here.
- **`plots/two_tower_explain/cross_backbone_subtype_NonNeoplasm_NonNeoplasm-4.png`** (7/7). A small lesion with a pair of glints. EfficientNet-B0, ResNet-50, MobileNetV3 and DINOv3 all concentrate WLE saliency around the glint pair; EfficientNet-B0 also has a central EUS blob. **Inference:** the same cue that leads to errors in NET_G2-10 and Lipoma-28 is present on a correct case. Glints cannot be what separates the classes.
- **`plots/two_tower_explain/cross_backbone_subtype_NonNeoplasm_NonNeoplasm-62.png`** (0/7). All seven predict a NET grade (six NET_G2, DINOv3 NET_G1). The WLE saliency sits on the lesion at the right edge (the vascular nodular area), so localisation is plausible. The EUS frames are covered by four large cyan crosses and a "D" label, leaving little tissue visible; the maps there are washes beside the crosses. **Inference:** the WLE tower looks at the lesion and reaches NET; the EUS tower has no usable tissue signal.

---

## 6. Cross-cutting findings (supplementary analysis)

Script: `experiments/src/43_two_tower_explain_extra.py`; full output: `experiments/results/43_two_tower_explain/extra_checks.txt`. Seed-42 fold models, all 641 patients, 7 towers per task. The seven towers share data and folds, so they are not independent replicates.

### 6.1 Does saliency location predict correctness?

Score = pool-weighted mean of (box share − box area) per patient and modality; AUROC ranks correct above wrong patients (0.5 = unrelated). Patient bootstrap, 1,000 resamples [Measured].

| | mean AUROC (range across 7 towers) | towers whose 95 % CI excludes 0.5 |
|---|---|---|
| binary, WLE | 0.590 (0.502-0.644) | 6/7 |
| binary, EUS | 0.581 (0.412-0.712) | 6/7 (DeiT-S **below** 0.5: 0.412, CI 0.34-0.49) |
| subtype, WLE | 0.506 (0.448-0.588) | 3/7 (ResNet-50 and DINOv3-S **below** 0.5, 0.448 each) |
| subtype, EUS | 0.561 (0.450-0.610) | 4/7 |

**Inference.** In-box saliency is a weak predictor of correctness, and its sign flips between towers (some AUROCs significantly below 0.5, meaning wrong patients have *more* in-box mass). So the Leiomyoma-0 story does not generalise. A map being on the lesion is not evidence the answer is right, and a map being off it is not evidence it is wrong. 28 intervals, no multiplicity correction.

### 6.2 Errors cluster by patient

Towers wrong per patient (0 to 7), observed vs a binomial expectation from the mean error rate [Measured]:

| | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| binary observed | 291 | 130 | 71 | 46 | 35 | 26 | 25 | **17** |
| binary independent | 121.5 | 228.1 | 183.5 | 82.0 | 22.0 | 3.5 | 0.3 | 0.0 |
| subtype observed | 73 | 85 | 74 | 89 | 103 | 74 | 79 | **64** |
| subtype independent | 5.7 | 38.2 | 110.7 | 178.2 | 172.0 | 99.6 | 32.1 | 4.4 |

Per-tower error rates: binary 0.19-0.26 (mean 0.21), subtype 0.40-0.53 (mean 0.49). **Inference:** patient difficulty is what drives errors. The null is crude (towers share training data, and patients genuinely differ in difficulty), but 17 binary and 64 subtype patients wrong in seven different architectures is a ready-made list for clinician review of labels and image quality. The 17 binary patients are listed in `extra_checks.txt`: Lipoma-11, -28, -54, -64; NET_G1-301, -329, -403; NonNeoplasm-3, -8, -11, -12, -13, -27, -30, -58, -60, -62.

### 6.3 Who the consistently wrong patients are

[Measured] Wrong in all seven:

| | binary | subtype |
|---|---|---|
| by class | NET 3/455 (1 %), **non-NET 14/186 (8 %)** | NET_G1 11/411 (3 %), **NET_G2 19/44 (43 %)**, Leiomyoma 5/24 (21 %), Lipoma 10/96 (10 %), **NonNeoplasm 19/66 (29 %)** |
| has EUS | 10/17 (cohort 66 %) | 39/64 (cohort 66 %) |
| by centre | Center-1 15, Center-3 2 | Center-1 55, Center-3 7, Center-2 1, Center-6 1 |

Right in all seven: subtype **Lipoma 46/96 (48 %)**, NET_G1 25/411, NonNeoplasm 2/66, NET_G2 0/44, Leiomyoma 0/24. Binary: NET 224/455, non-NET 67/186. EUS availability does not explain the errors, and the centre split mirrors the 84 % Center-1 share. **Inference:** the rare classes are systematically mislearned, and Lipoma is the only subtype the models reliably recognise. Of the 17 binary all-wrong patients, 10 are NonNeoplasm called NET, which are good candidates for a histology re-read or as hard negatives.

### 6.4 What adding EUS does

[Measured] Paired patients (n = 421), all seven towers:

| | net flips (wrong→right minus right→wrong) by true class, summed over towers |
|---|---|
| binary | NET **+135**, non-NET −17 |
| subtype | NET_G1 **+412**, Lipoma +34, NET_G2 −10, Leiomyoma −10, NonNeoplasm −43 |

Per tower, adding EUS flips 32-60 binary and 72-146 subtype predictions, with net-positive accuracy for every tower (+4 to +24 binary, +31 to +73 subtype), concentrated in the majority class. **Inference:** raw accuracy overstates EUS's value. Balanced accuracy, which is what the project reports, barely moves (handoff: ≤ 0.02).

### 6.5 Recurring non-tissue cues for human review

[Reading], from the galleries and cross-backbone figures only; the volume holding the images is not mounted, so I could not count them over the cohort.

- **Specular glints on WLE** attract Grad-CAM blobs or CLS attention in NET_G1-192, NET_G1-348, NET_G2-10, Lipoma-28 and NonNeoplasm-4, and also in the ViT attention figures.
- **EUS overlay graphics**: a cyan "x" with a ring (NET_G1-403, bottom-left), a "+" (NET_G2-10), four large crosses and a "D" (NonNeoplasm-62). All three patients are wrong in seven of seven towers on the relevant task. Because the gallery picks the *most confident wrong* patients, this is a selection effect and shows nothing about prevalence.
- **Near-black EUS frames** (Lipoma-1, and Leiomyoma-18's nearly empty frame) are linked to Lipoma predictions in some towers. Speculative.
- **Black field-of-view bands in WLE** (NET_G1-403, Leiomyoma-18) take up a third of the crop; some maps saturate over them.

**Why this does not contradict the counterfactuals.** The counterfactual tests fill or replace the box region. An overlay or glint inside the box would be removed by that test, so it could still matter. Detecting overlays directly would settle it.

---

## 7. What these plots cannot show

- **Seed 42 only.** The 3-seed ensembles (which the project reports as headline) are not explained.
- **No uncertainty** on any aggregate chart; fold noise is ≈ ±0.04.
- **Oracle boxes at test time.** Every map is on a crop built from the ground-truth box. A deployable pipeline would use a detector, and these maps say nothing about that.
- **Per-frame normalisation** means a map is always drawn. The galleries cannot show that a frame carries little evidence.
- **Saliency is correlational.** The causal evidence is only the counterfactual gate (§2.2), and it covers 9 of 14 runs.
- **Galleries are the extremes** (most-confident correct/wrong), chosen from DINOv3's predictions.
- **No clinician review** of any map. The radiological remarks above are background, not findings from this data.
- **Figure issues to fix before use in a paper:** truncated titles on `cross_backbone_binary_NonNeoplasm_NonNeoplasm-12.png` and `cross_backbone_subtype_Leiomyoma_Leiomyoma-18.png` (the latter also clipped on the right); the sanity-plot y-axis clips at −0.6; the five aggregate charts exist only on `final-review`.

## 8. Suggested follow-ups (most useful first)

1. **Detect the EUS overlays** (cyan crosses, "x", "+", "D") over all EUS frames and compare error rates and saliency with and without them; inpaint them and re-score. Needs the NTFS volume mounted (`udisksctl mount -b /dev/nvme0n1p4`).
2. **Specular-glint ablation**: mask saturated highlights on WLE and re-score; compare with a random-spot mask of equal area.
3. **Clinician review of the consistently wrong patients** (17 binary, 64 subtype; list in `extra_checks.txt`), prioritising NonNeoplasm called NET and NET_G2.
4. **Gate histogram at unit level**, and the gate at initialisation vs after training, to settle whether ≈ 0.5 is learned or unlearned.
5. **Extend the randomisation test** to all seven backbones and all folds, and add a cascading (layer-by-layer) version.
6. **Add a faithfulness metric** (deletion/insertion curves on the lesion crop) to replace box-energy as the localisation measure, since §6.1 shows box-energy does not track correctness.
7. **Run these plots on the 3-seed ensemble** and report CIs once the missing-seed runs finish.

## 9. Reproduction

```bash
# plots (GPU for the compute step; --plot-only needs none)
python -m experiments.src.43_two_tower_explain --plot-only
# supplementary checks behind §6 (CPU only)
.venv-linux/bin/python -I experiments/src/43_two_tower_explain_extra.py > experiments/results/43_two_tower_explain/extra_checks.txt
```
