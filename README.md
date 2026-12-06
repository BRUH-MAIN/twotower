# CAD-SEL two-tower: white-light endoscopy + EUS for colorectal subepithelial lesions

Patient-level classification of colorectal subepithelial lesions on the public
[CAD-SEL dataset](https://doi.org/10.1038/s41597-026-07331-y) (Xu et al., *Scientific Data* 2026):
641 patients from six Chinese centres, all with white-light endoscopy (WLE) and 421 also with
endoscopic ultrasound (EUS). There are two tasks:

- **binary:** neuroendocrine tumour (NET) vs non-NET;
- **subtype:** five classes (NET G1, NET G2, leiomyoma, lipoma, non-neoplastic).

The model is a **two-tower** network. Each modality has its own pretrained encoder, attention pooling
summarises the frames of each patient, and a gated head fuses the two. It still predicts when a
patient has no EUS.

This branch (`main`) holds the best models, the code to reproduce them, and their results.
The [`paper`](../../tree/paper) branch is the complete research record: every experiment
(01–85), the negative results, the leakage audit, and the archived detector and classifier
campaigns.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_two_tower_dark.png">
  <img alt="Gated two-tower model: per-modality encoders, attention pooling, gated fusion; nested CV split and warm start" src="docs/figures/arch_two_tower.png">
</picture>

- **Towers.** Each modality has its own pretrained encoder: GutCore ViT-L/14 for WLE and USFM
  ViT-B/16 for EUS. Only the last 4 blocks and the final norm train.
- **Pooling and fusion.** Up to 4 lesion crops per modality pass through the tower. Attention
  pooling weights them into one vector per modality, and a gate decides how much EUS to mix in.
  With no EUS, the gate falls back to the WLE vector. Modality dropout (p 0.3) trains that case
  on paired patients too.
- **Warm start.** The two-tower model starts from the WLE-only and EUS-only models of the same
  fold and seed.

<details>
<summary><b>More diagrams:</b> the fusion operators tried, the detectors, box-free inference, the open-data encoder</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_fusion_variants_dark.png">
  <img alt="Fusion operators: concatenation, bilinear pooling, symmetric attention, frame cross-attention, bidirectional FiLM, late fusion with echo features" src="docs/figures/arch_fusion_variants.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_detectors_dark.png">
  <img alt="Faster R-CNN with FPN and the one-stage FCOS and YOLO11 detectors" src="docs/figures/arch_detectors.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_box_free_dark.png">
  <img alt="A lesion detector trained inside each outer fold replaces the annotated box at test time" src="docs/figures/arch_box_free.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_open_pretraining_dark.png">
  <img alt="Continued DINO pretraining of DINOv2 ViT-L/14 on HyperKvasir and REAL-Colon" src="docs/figures/arch_open_pretraining.png">
</picture>

</details>

The diagrams are drawn from the code by `experiments/src/85_architecture_diagrams.py`. Each PNG in
`docs/figures/` has a vector PDF and SVG next to it, for a 190 mm journal page.

## Results

All numbers are 3-seed ensembles under nested patient-level 5-fold cross-validation, with a 20%
inner select split for model selection and early stopping. Whiskers are patient-level bootstrap
95% CIs, and p-values are paired bootstrap tests, Holm-corrected within each panel. Patients with
rectal lesions are always reported separately: 454 of the 455 NETs are rectal, so "rectum ⇒ NET"
is already a strong binary rule.

### 1. A GI-endoscopy encoder is the biggest single gain

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/binary_cv_dark.png">
  <img alt="Binary NET vs non-NET, all 641 patients: balanced accuracy and AUROC for clinical, DINOv3, GutCore and the GutCore + USFM two-tower" src="docs/figures/binary_cv.png">
</picture>

- **GutCore** (a ViT-L/14 pretrained on 5.6M GI endoscopy images) as the WLE encoder beats the
  general-purpose DINOv3 ViT-S: AUROC 0.927 vs 0.873 (Holm p 0.002), balanced accuracy 0.854
  vs 0.805 (p 0.032), subtype balanced accuracy 0.563 vs 0.478 (p 0.002).
- **The gain comes from the pretraining domain, not model size.** With frozen features, GutCore
  also beats a DINOv2 ViT-L of the same size by 0.09–0.11 AUROC.
- **Images now beat the clinical baseline.** The clinical baseline is a logistic model on age,
  sex, size and location. GutCore WLE beats it on AUROC, 0.927 vs 0.868 (p 0.002).
- **Adding EUS** in the two-tower (GutCore WLE + USFM EUS) gives AUROC 0.943 overall. That is not
  significant over GutCore alone (p 0.075).

### 2. Inside the rectum, EUS adds signal

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/binary_rectum_dark.png">
  <img alt="Binary NET vs non-NET in the 522 rectal patients" src="docs/figures/binary_rectum.png">
</picture>

Inside the rectum, location can no longer separate the classes. The clinical model falls to AUROC
0.640. Here the two-tower beats GutCore WLE alone: AUROC 0.871 vs 0.818 (Holm p 0.006).

### 3. For subtype, combine separately trained models rather than training jointly

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/subtype_eus_dark.png">
  <img alt="Five-way subtype balanced accuracy for EUS-only, WLE-only and late-fusion models, all EUS patients and rectal EUS patients" src="docs/figures/subtype_eus.png">
</picture>

"Late" means averaging the probabilities of separately fine-tuned models. "Echo" is a small
logistic model on 11 grey-level statistics of the EUS lesion box against a ring around it.

| Comparison, EUS patients | Score vs reference | Holm p |
|---|---|---|
| Late GutCore + echo vs late GutCore + USFM | 0.608 vs 0.541 | 0.016 |
| Late GutCore + USFM + echo vs late GutCore + USFM | 0.601 vs 0.541 | 0.033 |
| Same comparison, rectal EUS patients | 0.536 vs 0.395 | 0.004 |

The jointly trained two-tower does not improve subtype over GutCore WLE alone (0.520 vs 0.563).

These EUS results crop at the annotators' lesion boxes. With boxes from a lesion detector trained
inside each fold instead (82), the late GutCore + USFM + echo model falls on EUS patients from
0.601 to 0.552 (Holm p 0.018), and on rectal EUS patients from 0.536 to 0.448 (p 0.010). WLE results
do not change. See "Is it leak-free?" below.

### 4. It holds at unseen centres

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/external_centres_dark.png">
  <img alt="Trained on Center-1, tested on Centres 2-6: balanced accuracy and AUROC" src="docs/figures/external_centres.png">
</picture>

Here the models are trained on Center-1 only and tested on the 104 patients from Centres 2–6.

- **GutCore WLE:** balanced accuracy 0.897, AUROC 0.962. It does not drop compared with its own
  cross-validation predictions for the same patients (0.880 / 0.927).
- **Against DINOv3:** GutCore clearly beats it (0.676, Holm p 0.005).
- **Rectal patients (85):** GutCore beats the clinical model, 0.853 vs 0.487 (p 0.005).
- **EUS models:** USFM, the two-tower and the late average all stay within noise of GutCore here.
  None of those comparisons is significant.

### Is it leak-free?

Yes for every number above. The audit is in the paper branch's
[`PAPER_PACK.md` §7.1](../../blob/paper/paper/PAPER_PACK.md).

- **Splits and training.** The patient-level splits were rebuilt from the raw roster, and they
  match every saved prediction archive and recorded fold. Class weights come from fit patients
  only, and checkpoints and early stopping come from the select split. Warm starts load the
  single-modality runs of the same seed and fold. No duplicate frames cross patients. Every fold
  rescores exactly to its recorded score.
- **Choosing the design on the same cohort (84).** This inflates the results slightly. Picking
  the winner on bootstrap resamples and scoring it on the patients left out costs 0.003 binary
  AUROC, 0.015 binary balanced accuracy and 0.035 subtype balanced accuracy. The binary winner is
  stable. The subtype winner (GutCore WLE, 0.563) leads the runner-up by only 0.003, so which
  subtype design is best is partly noise.
- **Annotated boxes (82).** A Faster R-CNN lesion detector, trained on each fold's fit patients,
  reaches a mean top-box IoU of 0.772 on WLE and 0.681 on EUS. With its boxes, WLE scores do not
  change, but EUS subtype drops (result 3).
- **Analyses that do leak** are not used here. They are listed in the audit: stacked
  image + clinical models, fitted operating points and calibration, and the earlier
  predicted-crop classifiers.

### What did not help

These are kept in the [`paper`](../../tree/paper) branch with their tables.

| Method | Result |
|---|---|
| LoRA instead of partial fine-tuning | GutCore: tie. USFM: worse, AUROC 0.763 vs 0.844, Holm p 0.001. |
| LP-FT | Worse than partial fine-tuning. |
| WiSE-FT | No effect. |
| Continued pretraining (DIET-CP) | No gain on GutCore. |
| Cross-attention, FiLM, MLB/MFB fusion; cross-modal alignment | No gain over the gated head or late fusion. |
| Balanced softmax on fine-tuned GutCore | Subtype 0.528 vs 0.563 with weighted cross-entropy (Holm p 0.25). |
| Hierarchical balanced softmax (NET first, then grade) | Subtype 0.561 vs 0.563. NET G2 recall 11/44 vs 7/44, not significant (Holm p 0.29). |
| Site-information erasure (LEACE) | Lowers subtype accuracy. |
| Crops at a trained detector's boxes instead of annotated boxes (82) | WLE: no change. EUS subtype: worse (result 3). |
| Monocular depth features, Depth Anything V2 (86) | EUS depth maps follow pixel position, not the lesion. No gain on WLE or EUS. |

### An encoder pretrained only on open data

GutCore's pretraining set is not published, so it could include CAD-SEL images. Experiment 83
pretrains DINOv2-L further on public colonoscopy data only: HyperKvasir, then HyperKvasir +
REAL-Colon (230,079 images, no CAD-SEL).

- **Frozen features.** Adding REAL-Colon lifts binary AUROC from 0.847 to 0.887 (Holm p < 0.001),
  but GutCore stays ahead: 0.920 (Holm p 0.042). In the rectum the two are level: 0.794 vs 0.807.
- **Fine-tuned inside the two-tower.** The open-data encoder stays below GutCore on all patients:
  WLE binary AUROC 0.887 vs 0.927 (Holm p 0.030), WLE subtype 0.482 vs 0.563 (Holm p 0.033). In
  the rectum it is level: WLE binary AUROC 0.807 vs 0.818. Once fine-tuned, the HyperKvasir
  encoder is no better than the released DINOv2-L either (binary AUROC 0.884 vs 0.881).

An encoder that cannot have seen CAD-SEL is level with GutCore in the rectum and 0.03–0.04 AUROC
behind it overall. The remaining gap may come from the rest of GutCore's (unpublished)
pretraining data or from overlap with CAD-SEL; these runs cannot tell the two apart.

## Best models

| Task | Model | Run tag (`experiments/results/cluster_runs/`) |
|---|---|---|
| Binary | GutCore WLE, partial fine-tune | `joint_gutcore_vitl14__binary__freeze-partial__…__mod-WLE` |
| Binary, EUS available | GutCore WLE + USFM EUS two-tower, warm start | `joint_gutcore_vitl14__binary__…__eus-usfm_vitb16__warmstart__keep1` |
| Subtype | Late average: GutCore WLE + USFM EUS + echo features | `74_eus_echo_features/finetuned/` |

"Partial fine-tune" means the last 4 transformer blocks and the final norm are trainable. Every run
has 3 seeds (42, 123, 7), each with 5 outer folds. Each run's JSON and out-of-fold predictions
(`experiments/results/41_two_tower_ablation/oof/`) are committed, and every fold rescores exactly
to its recorded score.

## Reproducing

### Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or your CUDA build
pip install -r requirements.txt
```

**Data.** Download CAD-SEL from figshare (see the dataset paper) and set
`CADSEL_DATA_ROOT=/path/to/CAD-SEL-Dataset`.

**Weights.** None are redistributed here:

| Encoder | Source | Licence | Setup |
|---|---|---|---|
| GutCore | Hugging Face `SMC-GutX/GutCore`, revision v0.1.0 (gated) | PolyForm Noncommercial | `CADSEL_GUTCORE_WEIGHTS=…/GutCore-ViT-L.pth`, plus `CADSEL_GUTCORE_SRC=<clone of github.com/SMC-GutX/GutCore>/src` |
| USFM | github.com/openmedlab/USFM | CC BY-NC 4.0 | `usfm_latest.pth` inside `CADSEL_US_WEIGHTS` |
| DINOv3 | Hugging Face `facebook/dinov3-*` (gated) | — | Log in to Hugging Face before training |

### Train

These settings are shared by every run:

```bash
COMMON="--dataset cadsel --freeze partial --fusion gated --lesion-crop --epochs 100 \
        --early-stop-patience 20 --inner-val-fraction 0.2"
```

Then for each task (`binary`, `subtype`) and seed (42, 123, 7):

```bash
# WLE-only GutCore and EUS-only USFM
python -m experiments.src.34_joint_fusion_train $COMMON --task binary --seed 42 \
       --backbone gutcore_vitl14 --modalities WLE
python -m experiments.src.34_joint_fusion_train $COMMON --task binary --seed 42 \
       --backbone usfm_vitb16 --modalities EUS

# Two-tower, warm-started from the two single-modality runs above
python -m experiments.src.34_joint_fusion_train $COMMON --task binary --seed 42 \
       --backbone gutcore_vitl14 --eus-backbone usfm_vitb16 --warm-start

# Centre test: add --external-test-centres Center-2,Center-3,Center-4,Center-5,Center-6 to all three
```

### Score and compare

```bash
python -m experiments.src.41_two_tower_ablation_bargraphs --score-only --variants   # OOF predictions, exact rescore
python -m experiments.src.62_gutcore_finetuned_compare      # result 1 and 2
python -m experiments.src.74_eus_echo_features              # result 3
python -m experiments.src.70_centre_transfer report         # result 4, WLE models
python -m experiments.src.70_centre_transfer report-eus     #           EUS and fusion models
python -m experiments.src.51_phase1_comparisons             # all conditions
python -m experiments.src.81_readme_figures                 # the charts above
python -m experiments.src.85_architecture_diagrams          # the architecture diagrams
```

The comparison scripts run on CPU from the committed predictions. Training needs a GPU: GutCore
ViT-L partial fine-tuning fits in about 5 GB for the two-tower.

## Layout

```
cadsel/                     data loading, patient splits, two-tower model (joint_fusion_model.py), fusion heads
experiments/src/34_…        trainer: nested CV, warm start, LoRA, held-out centres
experiments/src/41_…        out-of-fold predictions and exact rescoring of every run
experiments/src/44_…, 51_…  bootstrap statistics, Holm correction, condition registry
experiments/src/59–75       encoder screens and the comparisons behind each result above
experiments/src/81_…, 85_…  the README charts and the architecture diagrams
experiments/results/        run JSONs (cluster_runs/), OOF predictions, comparison tables
docs/figures/               the README charts and diagrams (diagrams also as SVG and PDF)
```

The lesion detector (82), the open-data encoder (83) and the selection-bias estimate (84) are on
the [`paper`](../../tree/paper) branch. Their inputs, such as every candidate design's predictions
and the detector boxes, are only kept there.

## Caveats

- **Annotated boxes:** every lesion-crop result uses the dataset's annotated lesion boxes. WLE
  results hold with a trained detector's boxes; EUS subtype results drop (result 3).
- **Same-cohort design choice:** the recipe was chosen on CAD-SEL itself. The bootstrap estimate
  of that bias is small for binary and a few points for subtype (84). A confirmatory claim needs
  a new cohort.
- **GutCore pretraining overlap:** GutCore's pretraining set is not published. Overlap with
  CAD-SEL looks unlikely (different countries and dates) but is not verified. The open-data
  encoder (83) is the check.
- **Small classes:** the held-out centres have 3 NET G2, 6 leiomyoma and 5 non-neoplastic
  patients, so subtype results there are descriptive.
- **Non-commercial licences:** GutCore and USFM are licensed for non-commercial use only.
