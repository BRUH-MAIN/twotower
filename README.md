# CAD-SEL two-tower: the research record

Patient-level classification of colorectal subepithelial lesions on the public
[CAD-SEL dataset](https://doi.org/10.1038/s41597-026-07331-y) (Xu et al., *Scientific Data* 2026).
The dataset has 641 patients from six Chinese centres. All have white-light endoscopy (WLE) and 421
also have endoscopic ultrasound (EUS). There are two tasks:

- **binary:** neuroendocrine tumour (NET) vs non-NET;
- **subtype:** five classes (NET G1, NET G2, leiomyoma, lipoma, non-neoplastic).

This branch (`paper`) is the complete record: experiments 01–85, the negative results, the
leakage audit, and the archived detector and classifier campaigns. The [`main`](../../tree/main)
branch holds only the best models, the code to reproduce them, and the result charts.

| Start here | What it holds |
|---|---|
| [`paper/PAPER_PACK.md`](paper/PAPER_PACK.md) | Every paper-ready number with its source file: methods, results, limitations, the leakage audit (§7.1) |
| [`FINDINGS.md`](FINDINGS.md) | The detection reproduction and the shortcut-learning campaign (experiments 01–33) |
| [`SHORTCUT_LEARNING.md`](SHORTCUT_LEARNING.md), [`experiments/README.md`](experiments/README.md) | The shortcut audit in detail |
| [`MODELS_TESTED.md`](MODELS_TESTED.md) | Every architecture tried |
| [`docs/DETECTION_REPRODUCTION.md`](docs/DETECTION_REPRODUCTION.md) | How to rerun the dataset paper's detection baselines (its Tables 4 and 5) |

## Architectures

The figures are drawn from the code by `experiments/src/85_architecture_diagrams.py`. Each PNG in
`docs/figures/` has a vector PDF and SVG next to it, sized for a 190 mm journal page.

### Two-tower model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_two_tower_dark.png">
  <img alt="Gated two-tower model: per-modality encoders, attention pooling, gated fusion; nested CV split and warm start" src="docs/figures/arch_two_tower.png">
</picture>

- **Towers.** Each modality has its own pretrained encoder. Only the last 4 blocks and the final
  norm train; LoRA was tried and did not do better.
- **Pooling and fusion.** Up to 4 lesion crops per modality pass through the tower. Attention
  pooling weights them into one vector per modality, and a gate decides how much EUS to mix in.
  With no EUS, the gate falls back to the WLE vector. Modality dropout (p 0.3) trains that case
  on paired patients too.
- **Warm start.** The two-tower model starts from the WLE-only and EUS-only models of the same
  fold and seed.

### Fusion operators tried

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_fusion_variants_dark.png">
  <img alt="Fusion operators: concatenation, bilinear pooling, symmetric attention, frame cross-attention, bidirectional FiLM, late fusion with echo features" src="docs/figures/arch_fusion_variants.png">
</picture>

None of the learned operators (a–e, `cadsel/fusion.py` and `cadsel/fusion_ops.py`) beat the gated
head (experiments 54 and 60). For subtype, the best model is late fusion (f): the average of
separately fine-tuned models plus a small logistic model on EUS echogenicity features (74).

### Detectors

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_detectors_dark.png">
  <img alt="Faster R-CNN with FPN and the one-stage FCOS and YOLO11 detectors" src="docs/figures/arch_detectors.png">
</picture>

The project started by reproducing the dataset paper's four Faster R-CNN baselines (01–25). It then
tried detector extensions: fitted anchors, repeat-factor sampling, multiscale training, EMA, FCOS,
and EfficientNet-B0 and DINOv3 backbones. YOLO11 was tried in Track B (28–31).

### Box-free inference

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_box_free_dark.png">
  <img alt="Experiment 82: a lesion detector trained inside each outer fold replaces the annotated box at test time" src="docs/figures/arch_box_free.png">
</picture>

Every lesion-crop result crops at the annotators' boxes. Experiment 82 tests what a deployed
system would score. It trains a detector inside each outer fold and crops each test patient at
the detector's top box. The classifiers stay unchanged.

### Open-data WLE encoder

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/arch_open_pretraining_dark.png">
  <img alt="Experiment 83: continued DINO pretraining of DINOv2 ViT-L/14 on HyperKvasir and REAL-Colon" src="docs/figures/arch_open_pretraining.png">
</picture>

GutCore, the best WLE encoder, does not publish its pretraining set, so it could contain CAD-SEL
images. Experiment 83 builds a WLE encoder that cannot: DINOv2-L, pretrained further on public
colonoscopy data only.

## Results in brief

**Protocol.** Nested patient-level 5-fold cross-validation with a 20% inner select split. Seeds
42, 123 and 7 are combined into 3-seed ensembles. Comparisons use a paired patient-level bootstrap
with Holm correction. 454 of 455 NETs are rectal, so rectal patients are always reported
separately.

| Task | Best model | All patients | Rectal patients |
|---|---|---|---|
| Binary | GutCore WLE + USFM EUS two-tower, warm start | AUROC 0.943, bal. acc. 0.860 | AUROC 0.871, bal. acc. 0.733 |
| Binary | GutCore WLE alone | AUROC 0.927, bal. acc. 0.854 | AUROC 0.818, bal. acc. 0.706 |
| Subtype | GutCore WLE alone | bal. acc. 0.563 | 0.457 |
| Subtype, EUS patients | Late GutCore + USFM + echo | bal. acc. 0.601 | 0.536 |

Sources: `experiments/results/62_gutcore_finetuned/`, `74_eus_echo_features/finetuned/` and
`84_selection_bias/`. The charts and held-out-centre results are in the
[`main` README](../../tree/main#results).

- **The encoder's pretraining domain matters most.** GutCore (a ViT-L/14 pretrained on GI
  endoscopy images) beats DINOv3 ViT-S and a size-matched DINOv2-L.
- **EUS helps inside the rectum.** The two-tower beats GutCore alone there: AUROC 0.871 vs 0.818,
  Holm p 0.006. Across all patients, the gain is not significant.
- **Separately trained models beat joint training for subtype.** Learned fusion operators,
  auxiliary losses, OGM-GE, alignment and balanced softmax did not beat the plain recipe.
- **Detection reproduction.** Under patient-level splits, the dataset paper's multi-class AP@0.5
  does not reproduce: MobileNet WLE scores 0.410 vs the paper's 0.882. NET detection does reproduce,
  within 0.06–0.09. MobileNet-320 scores 0.381 on held-out patients but 0.853 on its own training
  split, close to the paper's 0.864, which points to an image-level split in the paper (FINDINGS §3).

## Is it leak-free?

Yes for the headline numbers. Full detail is in [`PAPER_PACK.md` §7.1](paper/PAPER_PACK.md).

- **Verified clean.** Patient-level splits were reconstructed from the raw roster. They match all
  1,351 prediction archives and all 1,980 recorded folds. Class weights come from fit patients
  only, and checkpoints and early stopping come from the select split. Warm starts load runs with
  the same seed and fold. No duplicate frames cross patients. Rescoring reproduces every recorded
  fold score of the ViT runs.
- **Leaky analyses, flagged and replaced.** Five analyses leak: 52's stacked image + clinical
  combiner, the fitted operating points and calibration in 50/52/80, the 78 predicted-crop
  classifier, 79's transductive centre adaptation, and the 65/69 referral quotas. Each has a
  leak-free replacement or is reported as exploratory.
- **Design-selection bias (84).** Picking the best design on the same cohort inflates scores
  slightly. Re-picking the winner on bootstrap resamples and scoring it on the patients left out
  costs 0.003 binary AUROC, 0.015 binary balanced accuracy and 0.035 subtype balanced accuracy.
  The binary ranking is stable; the subtype "best design" is partly noise.
- **Annotated boxes (82).** The trained detector reaches a mean top-box IoU of 0.772 on WLE and
  0.681 on EUS. On WLE, predicted boxes change nothing. EUS subtype does depend on the annotated
  boxes. For the best subtype ensemble, EUS patients drop from 0.601 to 0.552 (Holm 0.018) and
  rectal patients from 0.536 to 0.448 (Holm 0.010).

## Rounds 6 to 9 (December 2026)

| Lead | Result |
|---|---|
| Balanced softmax on fine-tuned GutCore (66) | Subtype 0.528 vs 0.563 with weighted cross-entropy (Holm 0.25): no gain |
| Hierarchical balanced softmax (66) | 0.561 vs 0.563. NET G2 recall 11/44 vs 7/44, not significant (Holm 0.29) |
| Lesion detector per outer fold (82) | WLE needs no boxes; EUS subtype does (above) |
| HyperKvasir-pretrained DINOv2-L, frozen (83, 59) | Beats the released DINOv2-L on subtype: 0.471 vs 0.394 (Holm 0.006). Still below GutCore: binary AUROC 0.847 vs 0.920 (Holm < 0.001) |
| Monocular depth features (86) | Depth Anything V2 maps of EUS frames are a smooth function of pixel position (median whole-frame R² 0.976), so they carry no lesion information: rectal EUS AUROC 0.496 alone. Added to the best late ensemble, EUS subtype goes 0.601 → 0.579 (Holm 0.50). WLE depth shape features add nothing to fine-tuned GutCore: subtype 0.564 vs 0.563, binary AUROC 0.911 vs 0.927 (Holm 0.093) |
| HyperKvasir encoder fine-tuned inside the two-tower (round 7, 34, 66) | Below GutCore on WLE: binary AUROC 0.884 vs 0.927 (Holm 0.028), subtype 0.462 vs 0.563 (Holm 0.008). Fine-tuning lifts binary AUROC over its frozen heads (0.847) but not subtype (0.471). With USFM, subtype is on par: 0.514 vs 0.520 (Holm 1.0). It calls NET G2 far more often (19/44 vs 7/44, Holm 0.004), but only by moving the G1/G2 boundary: NET G1 recall falls from 0.85 to 0.51. Averaging it with GutCore (66 `hkv_ensemble`, exploratory) changes nothing: subtype 0.569 vs 0.563, NET G2 9/44 vs 7/44 (Holm 0.86), rectal binary AUROC 0.851 vs 0.818 (Holm 0.26) |
| HyperKvasir + REAL-Colon DINOv2-L, frozen (round 7, 83, 59) | Five more DINO epochs on 230,079 HyperKvasir + REAL-Colon images, starting from the HyperKvasir encoder (more data and more training, so the two are not separated). Better than HyperKvasir alone on binary: AUROC 0.887 vs 0.847 (Holm < 0.001), rectal 0.794 vs 0.717 (Holm 0.002). Subtype barely moves: 0.487 vs 0.471 (Holm 1.0). Still below GutCore on binary AUROC, 0.887 vs 0.920 (Holm 0.042), but on par in the rectum: 0.794 vs 0.807 (Holm 1.0) |
| HyperKvasir + REAL-Colon encoder fine-tuned inside the two-tower (round 7, 34, 66) | No better than the HyperKvasir encoder once fine-tuned: WLE binary AUROC 0.887 vs 0.884 (Holm 1.0), subtype 0.482 vs 0.462 (Holm 0.57). Still below GutCore on WLE: binary AUROC 0.887 vs 0.927 (Holm 0.030), subtype 0.482 vs 0.563 (Holm 0.033); with USFM, binary AUROC 0.915 vs 0.943 (Holm 0.020), subtype 0.495 vs 0.520 (Holm 1.0). In the rectum it is on par with GutCore: WLE binary AUROC 0.807 vs 0.818, subtype with USFM 0.434 vs 0.400 (both Holm ≥ 0.90). Its NET G2 recall (22/44 vs 7/44, Holm 0.004) again comes with NET G1 recall falling, 0.85 → 0.41 |
| Released DINOv2-L fine-tuned, WLE (round 7 control, 34, 66) | After fine-tuning, the HyperKvasir encoder's frozen-feature lead over the released DINOv2-L is gone: binary AUROC 0.884 vs 0.881 (Holm 1.0), subtype 0.462 vs 0.431 (Holm 0.57). Only NET G2 recall differs (19/44 vs 6/44, Holm 0.004), with the same G1/G2 trade-off |
| Mean pooling over frames instead of attention pooling (round 8, `34 --pool mean`, 87) | Attention pooling over a patient's frames (up to 4) adds nothing measurable; mean vs attention, 3-seed ensembles. Binary, all patients: WLE model balanced accuracy 0.856 vs 0.854, AUROC 0.938 vs 0.927; GutCore + USFM two-tower 0.863 vs 0.860, AUROC 0.936 vs 0.943; USFM EUS model (EUS patients) 0.746 vs 0.760, AUROC 0.832 vs 0.844. Subtype: 0.551 vs 0.563, 0.519 vs 0.520 and 0.490 vs 0.488. Rectal binary AUROC moves both ways: WLE 0.851 vs 0.818, two-tower 0.843 vs 0.871, EUS 0.717 vs 0.756. NET G2 recall 7/44 vs 7/44 (WLE), 4/44 vs 2/44 (two-tower). No difference survives Holm (smallest Holm p 0.064). 18 runs; all 90 folds rescore exactly. The frozen-feature arm (87 `frozen`) has not finished |
| Joint-to-unimodal anchoring of the two-tower (round 9, 88) | Moves one tower, or both, of the warm-started GutCore + USFM two-tower back toward its single-modality starting weights (a = 0 to 1, the jointly trained fusion head kept). The tower and a are chosen per fold on the select split; a ≠ 0 in 21 of 30 folds. No gain over the two-tower: binary balanced accuracy 0.865 vs 0.860 (Holm 1.0), AUROC 0.936 vs 0.943 (Holm 0.29); subtype 0.500 vs 0.520 (Holm 0.34), NET G2 4/44 vs 2/44 (Holm 0.96). Rectal: binary AUROC 0.849 vs 0.871 (Holm 0.16), subtype 0.362 vs 0.400 (Holm 0.31). Averaging the two single-modality models' probabilities stays ahead on subtype (0.551) |
| Seed soups at held-out centres (round 9, 89) | Centre 1 → Centres 2–6 runs (104 test patients, 85 rectal); the three seeds share the training pool and the test set, so averaging their weights cannot leak. Averaging the three seeds' backbones (each seed keeps its own head) never beats the 3-seed ensemble. Binary balanced accuracy: WLE model 0.853 vs 0.897 (Holm 0.040, worse), EUS model 0.754 vs 0.789 (Holm 0.52), two-tower 0.847 vs 0.879 (Holm 0.52). Subtype rises, but not significantly: two-tower 0.555 vs 0.471, WLE model 0.531 vs 0.492 (Holm 0.81). Model Stock, which pulls the average back toward the pretrained weights (t ≈ 0.33–0.40), does worse: binary WLE 0.715 vs 0.897, two-tower 0.776 vs 0.879, EUS subtype 0.183 vs 0.502 (all Holm 0.006). Rectal binary: WLE soup 0.765 vs 0.853 (Holm 0.044) |
| EMA of the weights for model selection (round 9, `34 --ema 0.99`, 90) | The select split, early stopping and the saved checkpoint use an exponential moving average of the weights (decay 0.99 per step). Balanced accuracy does not change: binary WLE model 0.850 vs 0.854, two-tower 0.864 vs 0.860 (Holm 1.0), EUS model (EUS patients) 0.775 vs 0.760 (p 0.45); subtype 0.524 vs 0.563 (Holm 0.20), 0.512 vs 0.520 (Holm 0.75) and 0.459 vs 0.488 (p 0.42). The WLE model loses its NET G2 calls: 0/44 vs 7/44 (Holm 0.006; rectal Holm 0.004). Rectal binary AUROC, WLE model: 0.851 vs 0.818 (Holm 0.28). 18 runs; all 90 folds rescore exactly |

Sources: `experiments/results/66_finetuned_leads/` (incl. `hkv_wle/`, `hkv_mixed/`, `hkv_ensemble/`), `82_lesion_detector/`,
`59_endoscopy_towers/hkv_dinov2_l/`, `59_endoscopy_towers/hkvrc_dinov2_l/`, `86_depth_features/`, `87_mean_pooling/finetuned/`,
`88_joint_anchoring/`, `89_external_soups/` and `90_ema_selection/`.

## Experiment index

Each script is `experiments/src/NN_*.py` and writes to `experiments/results/NN_*`. † marks the
analyses that the audit found leaky. They are kept for the record and are not cited as clean.

| Range | Topic | Scripts |
|---|---|---|
| 01–25 | Dataset audit and detection | Confounds, low-level probes, lesion vs background, cross-centre, split leakage (01–06). Mitigations, detector reliance, size matching, hard negatives, seed noise (07–11). Adversarial site removal, box blur, channel attention (12–16). SVM counterfactual, leave-one-centre-out (17–18). Size levers, GAN copy-paste, TFA, Center-3 checks, JTT, ensembling (19–25) |
| 26–33 | Classifiers (Track A) and YOLO (Track B) | Leaderboard, counterfactual, TTA, multi-seed ensembles, fusion (26, 27, 30, 32, 33). YOLO export and evaluation (28, 29, 31) |
| 34–48 | Two-tower model | **34 trainer**, multi-seed ensembles (35), counterfactual inputs (36), frame TTA (37), nested classifier fusion (38). Backbone table, split audit (39–40). **41 OOF predictions and exact rescoring**, confusion matrices (42), explainability (43), **44 statistics**, DINOv3 parity (45). External datasets (46–47), loss curves (48) |
| 49–58 | Phase 1 | Clinical baseline (49), subgroups (50†), **51 condition registry and comparisons**, image + clinical (52†). Alignment and offline augmentation (53), fusion operators (54), leads (55), logit adjustment (56), cohort table (57), all-frames rescore (58) |
| 59–80 | Encoders and leads | WLE towers (59), fusion methods (60), balanced softmax (61), **62 fine-tuned GutCore**, clinical fusion (63), hierarchical subtype (64), selective classification (65†), fine-tuned leads (66), ultrasound towers (67), DIET-CP (68). WLE-first cascade (69†), centre transfer (70), encoder combination (71), WiSE-FT (72), distillation (73), **74 echo features**, four-class (75). EUS context crop (76), radiomics (77), predicted boxes (78†), site erasure (79†), conformal (80†) |
| 81–85 | Reporting and audit | README charts (81), **82 lesion detector**, **83 open-data pretraining**, **84 design-selection bias**, 85 architecture diagrams |
| 86–90 | Leads | Monocular depth features from Depth Anything V2 for WLE and EUS (86). Attention vs mean pooling over frames (87). Weight editing: joint-to-unimodal anchoring (88), seed soups at held-out centres (89), selection on an EMA of the weights (90) |

## Reproducing

### Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or your CUDA build
pip install -r requirements.txt
```

On Windows, run `windows\setup.ps1` once, then `. .\windows\env.ps1` in each PowerShell window.

**Data.** Download CAD-SEL from figshare (see the dataset paper) and set
`CADSEL_DATA_ROOT=/path/to/CAD-SEL-Dataset`.

**Weights.** None are redistributed here.

| Encoder | Source | Setup |
|---|---|---|
| GutCore | Hugging Face `SMC-GutX/GutCore` (gated; PolyForm Noncommercial) | `CADSEL_GUTCORE_WEIGHTS`, `CADSEL_GUTCORE_SRC` |
| USFM | github.com/openmedlab/USFM (CC BY-NC 4.0) | `usfm_latest.pth` in `CADSEL_US_WEIGHTS` |
| DINOv3, DINOv2 | Hugging Face `facebook/dinov3-*` (gated), timm `vit_large_patch14_dinov2.lvd142m` | downloaded on first use |
| HyperKvasir DINOv2-L | built by `83_open_endoscopy_pretraining download` then `pretrain` | `CADSEL_HKV_WEIGHTS=<teacher_backbone.pt>` |

### Train and score

```bash
COMMON="--dataset cadsel --freeze partial --fusion gated --lesion-crop --epochs 100 \
        --early-stop-patience 20 --inner-val-fraction 0.2"

# single-modality runs, then the warm-started two-tower (per task and seed)
python -m experiments.src.34_joint_fusion_train $COMMON --task binary --seed 42 --backbone gutcore_vitl14 --modalities WLE
python -m experiments.src.34_joint_fusion_train $COMMON --task binary --seed 42 --backbone usfm_vitb16 --modalities EUS
python -m experiments.src.34_joint_fusion_train $COMMON --task binary --seed 42 \
       --backbone gutcore_vitl14 --eus-backbone usfm_vitb16 --warm-start

python -m experiments.src.41_two_tower_ablation_bargraphs --score-only --variants   # OOF predictions, exact rescore
python -m experiments.src.51_phase1_comparisons                                     # all registered conditions
python -m experiments.src.84_selection_bias                                         # design-selection bias
python -m experiments.src.85_architecture_diagrams                                  # the figures above
```

`--inner-val-fraction` is required. Pass 0.2 for the nested protocol; 0 only reproduces the legacy
runs whose scored fold also picked the checkpoint. Comparison scripts run on CPU from the
committed predictions.

## Layout

```
cadsel/                    data, patient splits, two-tower model, fusion heads, detectors (models.py)
experiments/src/           numbered experiments 01–86 (see the index above)
experiments/results/       run JSONs (cluster_runs/), OOF predictions (41_…/oof/), every comparison table
docs/figures/              README charts and architecture diagrams (PNG, plus SVG and PDF for the diagrams)
docs/DETECTION_REPRODUCTION.md   the detection-baseline guide (the old README)
paper/PAPER_PACK.md        paper-ready numbers with their sources
FINDINGS.md, SHORTCUT_LEARNING.md, MODELS_TESTED.md   the detection and shortcut campaigns
runs*/, plots/, results/, report/   archived detector and classifier outputs (01–33)
```

## Caveats

- **Annotated boxes.** EUS subtype results depend on them (82). WLE results do not.
- **Same-cohort design choice.** The final recipe was chosen on CAD-SEL itself (84). A
  confirmatory claim needs a new cohort.
- **GutCore pretraining overlap.** It is not published, so overlap with CAD-SEL is unverified. The
  open-data encoder (83) is the check.
- **Small classes.** The held-out centres have 3 NET G2, 6 leiomyoma and 5 non-neoplastic
  patients, so subtype results there are descriptive.
- **Licences.** GutCore and USFM are licensed for non-commercial use only.
