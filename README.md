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
(01–81), including the negative results and the archived detector and classifier campaigns.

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

### What did not help

These are kept in the [`paper`](../../tree/paper) branch with their tables.

| Method | Result |
|---|---|
| LoRA instead of partial fine-tuning | GutCore: tie. USFM: worse, AUROC 0.763 vs 0.844, Holm p 0.001. |
| LP-FT | Worse than partial fine-tuning. |
| WiSE-FT | No effect. |
| Continued pretraining (DIET-CP) | No gain on GutCore. |
| Cross-attention, FiLM, MLB/MFB fusion; cross-modal alignment | No gain over the gated head or late fusion. |
| Site-information erasure (LEACE) | Lowers subtype accuracy. |
| Lesion crops from a weak localiser instead of annotated boxes | Worse than whole frames for EUS. |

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
experiments/results/        run JSONs (cluster_runs/), OOF predictions, comparison tables
docs/figures/               the README charts
```

## Caveats

- **Annotated boxes:** every lesion-crop result uses the dataset's annotated lesion boxes. A
  deployable EUS pipeline needs a real detector.
- **GutCore pretraining overlap:** GutCore's pretraining set is not published. Overlap with
  CAD-SEL looks unlikely (different countries and dates) but is not verified.
- **Small classes:** the held-out centres have 3 NET G2, 6 leiomyoma and 5 non-neoplastic
  patients, so subtype results there are descriptive.
- **Non-commercial licences:** GutCore and USFM are licensed for non-commercial use only.
