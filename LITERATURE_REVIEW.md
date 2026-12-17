# Literature review: WLE + EUS fusion for colorectal subepithelial lesions (CAD-SEL)

Compiled 2026-10-21. Written for: the CAD-SEL two-tower project team (research-paper related work and gap statement).

## 0. How this was verified, and what it does not show

- **Existence and bibliographic data.** Every DOI below was resolved against the Crossref API; title, journal, volume/pages and year matched. Abstracts for the PubMed-indexed papers were pulled from Europe PMC. Abstracts for the four IEEE/IJCV papers were pulled from their arXiv versions.
- **Reading depth.** `[FT]` = I read the open-access full text, but only the sections on methods, class imbalance, interpretability and limitations, not every page. `[AB]` = abstract only. Cells marked `[AB]` contain nothing beyond the abstract, and "not stated" means the abstract does not say, not that the paper lacks it.
- **Search coverage.** Web search, Crossref and Europe PMC only. The PubMed/PubCrawl connectors were not authorised in this session, and Google Scholar/Scopus were not available. "I found no X" below means *not found in this search*, not *does not exist*.
- **Venue quality.** The set mixes top journals (TPAMI, IJCV, Cancer Cell, Nature BME, Med Image Anal) with mid-tier open-access journals (J Clin Med, Diagnostics, Sci Rep, BMC MIDM, Turk J Gastroenterol). I have not checked impact factors.
- **Excluded on purpose.** Conference-only papers (CVPR/ICML/MICCAI) and preprints are not in the 15. Where a preprint lead is useful it is listed in section 6 and flagged unverified.

### The dataset

CAD-SEL: Xu L, Chen S, Li C, et al. *Sci Data* 2026;13:1007. doi:[10.1038/s41597-026-07331-y](https://doi.org/10.1038/s41597-026-07331-y) (Crossref-verified; text read from the local copy `CAD-SEL_Dataset.pdf`).

- 641 patients, 4,912 images, six Chinese centres, WLE + EUS, five histology subtypes (NET G1, NET G2, leiomyoma, lipoma, non-neoplasm) and a binary NET vs non-NET label.
- Its own technical validation is **detection only, one modality at a time** (Faster R-CNN variants). Best multi-class AP@0.5 is 0.8817 on WLE (Fasterrcnn_Mobilenet) vs 0.5768 on EUS. The paper reports no classification or fusion baseline.
- The paper itself flags class imbalance (leiomyoma) and moderate sample size.

---

## 1. Phase 1: foundational methods (7 papers)

| # | Paper | Dataset | Methodology | Key results | Limitations | Relevance |
|---|---|---|---|---|---|---|
| 1 | **Application of Computer-Assisted Endoscopic Ultrasonography Based on Texture Features in Differentiating GISTs from Benign Gastric Mesenchymal Tumors.** Lv C, Chen H, Huang P, Chen Y, Liu B. *Turk J Gastroenterol* 2024;35(5):366-373. doi:[10.5152/tjg.2024.22872](https://doi.org/10.5152/tjg.2024.22872) `[FT-limits]` | 120 patients, gastric GIST / leiomyoma / schwannoma, EUS only | Hand-crafted texture features (48 GLCM; GLCM + 3 global grey; 15 gray-gradient GGCM) into an SVM; leave-one-out CV | GGCM features AUC 0.90 (vs 0.83 and 0.84); SVM acc 81.67 %, sens 81.36 %, spec 81.97 % vs endoscopists' mean acc 69.31 % | Small n; single-frame features (authors propose multi-frame); EUS only; GIST vs non-GIST binary | **G1** none. **G2** shows the classic small-data regime (LOO-CV, few parameters). **G3** none (interpretable features, but no explanation analysis). Traditional-ML baseline to beat |
| 2 | **Application of a Convolutional Neural Network in the Diagnosis of Gastric Mesenchymal Tumors on EUS Images.** Kim YH, Kim GH, Kim KB, et al. (8 authors). *J Clin Med* 2020;9(10):3162. doi:[10.3390/jcm9103162](https://doi.org/10.3390/jcm9103162) `[AB]` + retrospective/3-hospital detail `[FT]` | 905 training / 212 test EUS images; GIST, leiomyoma, schwannoma; 3 Korean hospitals, 2007-2018 | CNN-CAD; sequential scheme: GIST vs non-GIST, then leiomyoma vs schwannoma | GIST vs non-GIST sens 83.0 %, spec 75.5 %, acc 79.2 %; sequential leiomyoma vs schwannoma final acc 72.5 %; specificity/accuracy beat 2 of 3 experienced endoscopists | Retrospective; small; image-level counts only, patient count not stated in abstract; EUS only | **G1** none. **G2** the sequential/hierarchical decomposition is a cheap way to handle a 3-class problem; no explicit imbalance method in abstract. **G3** not stated. Early CNN SEL baseline |
| 3 | **Artificial intelligence-based diagnosis of upper GI SELs on EUS images.** Hirai K, Kuwahara T, Furukawa K, et al. (26 authors). *Gastric Cancer* 2022;25(2):382-391 (online 2021-11-16). doi:[10.1007/s10120-021-01261-x](https://doi.org/10.1007/s10120-021-01261-x) `[AB]` | 16,110 EUS images, 631 cases, 12 hospitals; GIST, leiomyoma, schwannoma, NET, ectopic pancreas | Deep-learning classifier; random 4:1 development/test split; compared with 2 experts + 2 non-experts | 5-class acc 86.1 % (above all endoscopists); GIST vs non-GIST sens 98.8 %, spec 67.6 %, acc 89.3 % | Abstract does not say whether the split is patient-level (it says "random sampling"); EUS only; upper GI; no fusion; per-class results not in abstract | **G1** none (EUS only). **G2** closest 5-way multicenter SEL benchmark; NET is one of its classes. **G3** not stated. Note spec 67.6 %: sensitivity-heavy operating point |
| 4 | **Multimodal Machine Learning: A Survey and Taxonomy.** Baltrušaitis T, Ahuja C, Morency LP. *IEEE TPAMI* 2019;41(2):423-443. doi:[10.1109/TPAMI.2018.2798607](https://doi.org/10.1109/TPAMI.2018.2798607) `[AB]` | None (survey) | Taxonomy beyond early/late fusion: representation, translation, alignment, fusion, co-learning | Framework for naming fusion designs | Not medical; written before transformer fusion became common; the abstract says nothing about tiny or unpaired datasets | **G1** vocabulary for fusion level (early / late / hybrid) and the *alignment* challenge, which matters because CAD-SEL has no frame-to-frame WLE-EUS correspondence |
| 5 | **ModDrop: Adaptive Multi-Modal Gesture Recognition.** Neverova N, Wolf C, Taylor G, Nebout F. *IEEE TPAMI* 2016;38(8):1692-1706. doi:[10.1109/TPAMI.2015.2461544](https://doi.org/10.1109/TPAMI.2015.2461544) `[AB]` | ChaLearn 2014 gesture recognition (video, skeleton, audio channels) | Per-modality pre-initialisation, then gradual fusion with random dropping of whole modality channels (ModDrop) | 1st of 17 teams; robust to missing channels at test time | Non-medical; modalities are video / skeleton / audio channels, not two different imaging devices | **G1** missing-modality robustness, directly relevant because 220 of 641 CAD-SEL patients have no EUS. **G2** acts as a regulariser on a small set. Already used in this repo (moddrop 0.3) |
| 6 | **A systematic study of the class imbalance problem in CNNs.** Buda M, Maki A, Mazurowski MA. *Neural Netw* 2018;106:249-259. doi:[10.1016/j.neunet.2018.07.011](https://doi.org/10.1016/j.neunet.2018.07.011) `[AB]` | MNIST, CIFAR-10, ImageNet (imbalance induced artificially) | Compares oversampling, undersampling, two-phase training, thresholding (prior-probability correction) | Imbalance is detrimental; oversampling dominant in almost all settings and should fully remove the imbalance; does not overfit CNNs; thresholding when overall accuracy matters | Natural images; synthetic imbalance; no pretrained transformers, no multimodal setting, not medical | **G2** the evidence base for sampling + post-hoc threshold correction. Its recommendations are for plain CNNs; they have not been shown to carry over to fused towers |
| 7 | **Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.** Selvaraju RR, Cogswell M, Das A, et al. (6 authors). *Int J Comput Vis* 2020;128(2):336-359. doi:[10.1007/s11263-019-01228-7](https://doi.org/10.1007/s11263-019-01228-7) `[AB]` | ImageNet, captioning, VQA models | Gradient-weighted class-activation maps from the last conv layer | Coarse class-discriminative localisation; can expose dataset bias and failure modes | Coarse maps; defined for CNN feature maps (ViTs need an adaptation); a map is not proof the model uses that region | **G3** the standard per-tower heatmap. Used in Zhu 2023 and Li 2025 below. Pair it with faithfulness tests, since the abstract itself says it can reveal dataset bias |

---

## 2. Phase 2: advanced methods (8 papers)

| # | Paper | Dataset | Methodology | Key results | Limitations | Relevance |
|---|---|---|---|---|---|---|
| 8 | **A Multimodal Multipath AI System for Diagnosing Gastric Protruded Lesions on Endoscopy and EUS Images.** Zhu C, Hua Y, Zhang M, et al. (15 authors). *Clin Transl Gastroenterol* 2023;14(10):e00551 (online 2022-11-26). doi:[10.14309/ctg.0000000000000551](https://doi.org/10.14309/ctg.0000000000000551) `[FT]` | 1,366 participants, 2 hospitals (2010-2020); GIST, gastric leiomyoma, ectopic pancreas | "MMP-AI": ResNeXt-50 WLE path and EUS path, then an attention-based bidirectional LSTM that models interactions among images within and across WLE/EUS; Grad-CAM heatmaps; 12 endoscopists as comparison | Ternary AUCs 0.896 (GIST), 0.890 (leiomyoma), 0.999 (ectopic pancreas); beat endoscopists; external and internal longitudinal sets | Retrospective, static images; uneven classes ("particularly the small number of leiomyoma cases") with no imbalance method described; Olympus devices only; gastric not colorectal | **G1** earliest WLE+EUS fusion in GI SELs I found (image-sequence fusion, not two-tower token fusion). **G2** names the imbalance but does not treat it. **G3** Grad-CAM only |
| 9 | **Multimodal AI for subepithelial lesion classification and characterization: a multicenter comparative study (with video).** Li J, Jing X, Zhang Q, et al. (11 authors). *BMC Med Inform Decis Mak* 2025;25(1):307. doi:[10.1186/s12911-025-03147-9](https://doi.org/10.1186/s12911-025-03147-9) `[FT]` | Dev: 518 patients / 523 tumours (1,708 WLE + 5,480 mini-probe EUS images), 4 hospitals; train 367 tumours (140 GIST / 104 NET / 123 leiomyoma); external: 88 tumours, 5th hospital; multicentre test 274 | Sequential model (ResNet-18 per modality) vs **parallel model "ECMAI-WME"**: ViT-B/16 visual streams + BERT-base **lesion-attribute text**, aligned with contrastive + cosine-margin losses, **gated fusion + cross-attention**; combinatorial within-case WLE x EUS pairing (e.g. 3 x 5 = 15 pairs); patient-grouped splits; case-level majority vote; Grad-CAM on the EUS branch | Multicentre acc 96.35 % vs endoscopists 63.87-86.13 %; internal 98.72 %, external 94.32 % | Static images; retrospective; centres all in south-west China; authors say decisions "remain partly opaque"; **needs text attributes written by endoscopists, which CAD-SEL does not provide**; imbalance is mild here (140:104:123 in training) and no resampling was used (robustness checked by five analyses, incl. a bootstrap matched to the smallest class, n = 72) | **G1** closest prior art: dual-stream WLE+EUS with cross-attention and gating, but on GI-tract SELs with mini-probe EUS (anatomical breakdown not verified), text-guided. **G2** shows fusion can work with ~370 training tumours, but at far milder imbalance than CAD-SEL. **G3** Grad-CAM on EUS only; no modality-contribution analysis |
| 10 | **Interpretable deep learning model diagnoses GISTs and lesion characteristics with microprobe EUS.** Li J, Jing X, Zhang Q, et al. (15 authors). *Sci Rep* 2025;15:34366. doi:[10.1038/s41598-025-17018-w](https://doi.org/10.1038/s41598-025-17018-w) `[AB]` | 9,229 mini-probe EUS images, 873 SELs, 5 hospitals; 522 train, 95 + 93 external, 163 multicentre test | Seven DL models; lesion characteristics (echogenicity, layer, heterogeneity) integrated to follow the clinical reading workflow; best = ECMAI-ME | AUC 0.972 (internal, case level); multicentre test acc 85.28 % vs 56.44-77.91 %, spec 89.19 % vs 52.25-72.92 %; echogenicity 96.93 %, layer 88.34 %, heterogeneity 77.30 % | EUS only; needs attribute labels; abstract gives no per-class results | **G3** interpretability by clinically meaningful intermediate attributes. CAD-SEL has no such labels, so this route is not directly available |
| 11 | **TransMed: Transformers Advance Multi-Modal Medical Image Classification.** Dai Y, Gao Y, Liu F. *Diagnostics* 2021;11(8):1384. doi:[10.3390/diagnostics11081384](https://doi.org/10.3390/diagnostics11081384) `[AB]` | Parotid-gland tumour and knee-injury multi-modal datasets (sizes not in abstract) | CNN extracts low-level features per modality; transformer models long-range dependencies *between modalities*; argues pure transformers need large data | +10.1 % and +1.9 % average accuracy over CNN baselines | **Published 2021, so outside the 2022-2026 window.** Abstract does not say whether its modalities are spatially registered (CAD-SEL's are not frame-matched); mid-tier venue | **G1** transformer fusion across modalities. **G2** explicitly motivated by small medical sets (hybrid CNN + transformer). I found no verified 2022+ journal paper that does image-image cross-attention on a small set in this search |
| 12 | **Pan-cancer integrative histology-genomic analysis via multimodal deep learning.** Chen RJ, Lu MY, Williamson DFK, et al. *Cancer Cell* 2022;40(8):865-878.e6. doi:[10.1016/j.ccell.2022.07.004](https://doi.org/10.1016/j.ccell.2022.07.004) `[AB]` | TCGA, 14 cancer types, whole-slide images + molecular profiles | Weakly supervised multimodal DL fusing histology and genomics; identifies prognostic morphological and molecular features | Predicts outcomes across 14 cancers; interactive open database of features | Different modalities (image + omics), survival not classification; large public cohort | **G1/G3** transferable template for *modality-specific* explanations (separate histology and genomic descriptors from one fused model). Not about small data |
| 13 | **Deep Long-Tailed Learning: A Survey.** Zhang Y, Kang B, Hooi B, Yan S, Feng J. *IEEE TPAMI* 2023;45(9):10795-10816. doi:[10.1109/TPAMI.2023.3268118](https://doi.org/10.1109/TPAMI.2023.3268118) `[AB]` | Natural-image long-tail benchmarks | Taxonomy: class re-balancing, information augmentation, module improvement; new evaluation metric for how well methods handle imbalance | Maps the method space; models are biased to head classes | Natural images; not medical; not multimodal | **G2** the menu of imbalance-aware methods under its three categories (the abstract does not list individual methods; read the paper before choosing). It does not rank them for a tiny, 5-class, multimodal case |
| 14 | **Robust and data-efficient generalization of self-supervised ML for diagnostic imaging (REMEDIS).** Azizi S, Culp L, Freyberg J, et al. (36 authors). *Nat Biomed Eng* 2023;7(6):756-779. doi:[10.1038/s41551-023-01049-7](https://doi.org/10.1038/s41551-023-01049-7) `[AB]` | 6 imaging domains, 15 test datasets | Large-scale supervised transfer on natural images, then intermediate contrastive self-supervised learning on unlabeled medical images | In-distribution accuracy up to +11.5 %; out-of-distribution needs only 1-33 % of the retraining data to match supervised models | Abstract does not list endoscopy or EUS among the domains; likely needs a sizeable unlabeled in-domain set and substantial compute (my inference, check the paper) | **G2** the best-supported small-data recipe here: a self-supervised intermediate step before fine-tuning |
| 15 | **Explainable AI (XAI) in deep learning-based medical image analysis.** van der Velden BHM, Kuijf HJ, Gilhuijs KGA, Viergever MA. *Med Image Anal* 2022;79:102470. doi:[10.1016/j.media.2022.102470](https://doi.org/10.1016/j.media.2022.102470) `[AB]` | None (survey) | Framework of XAI criteria; surveys visual, textual and example-based explanations by anatomical site | Taxonomy to classify explanation methods | Survey; no multimodal-fusion focus; abstract does not report faithfulness benchmarks | **G3** reference for choosing and justifying explanation types and for the argument that a heatmap alone is weak evidence |

---

## 3. Also checked and verified, not counted in the 15

All resolve in Crossref; abstract-level only.

| Paper | Why it matters |
|---|---|
| Minoda Y, Ihara E, Komori K, et al. *J Gastroenterol* 2020;55(12):1119-1126. [10.1007/s00535-020-01725-4](https://doi.org/10.1007/s00535-020-01725-4) | EUS-AI for GIST (cited by CAD-SEL) |
| Minoda Y, Ihara E, Fujimori N, et al. *Sci Rep* 2022;12:16640. [10.1038/s41598-022-20863-8](https://doi.org/10.1038/s41598-022-20863-8) | Gastric-trained EUS-AI tested on **non-gastric** SELs (52 lesions per a search snippet, not checked in the paper): the closest I found to extending beyond the stomach |
| Dong Z, Zhao X, Zheng H, et al. *eClinicalMedicine* 2024;73:102656. [10.1016/j.eclinm.2024.102656](https://doi.org/10.1016/j.eclinm.2024.102656) | Real-time EUS-AI, 1,101 dev + 241 external + 59 prospective; AUC 0.948 external, 0.865 prospective; EUS only |
| Yang X, Wang H, Dong Q, et al. *Endoscopy* 2022;54(3):251-261. [10.1055/a-1476-8931](https://doi.org/10.1055/a-1476-8931) | GIST vs leiomyoma EUS system (cited by CAD-SEL) |
| Seven G, Silahtaroglu G, Seven O, Senturk H. *Dig Dis* 2022;40(4):427-435. [10.1159/000520032](https://doi.org/10.1159/000520032) | 145 patients, neural network on EUS |
| Oh CK, Kim T, Cho YK, et al. *J Gastroenterol Hepatol* 2021;36(12):3387-3394. [10.1111/jgh.15653](https://doi.org/10.1111/jgh.15653) | EUS GIST detection |
| He Q, Bano S, Liu J, et al. *Comput Biol Med* 2023;152:106424. [10.1016/j.compbiomed.2022.106424](https://doi.org/10.1016/j.compbiomed.2022.106424) | Transformer-style EUS GIST detector (Query^2) |
| Zhang X, Zhang L, Gong T, et al. *J Appl Clin Med Phys* 2023;24(7):e14023. [10.1002/acm2.14023](https://doi.org/10.1002/acm2.14023) | Five-centre EUS radiomics (485 cases) |

---

## 4. Research-gap comparison matrix

Legend: ● addresses it directly (in the text I read) · ◐ partial or transferable · ○ not addressed, or not stated in what I read.

| # | Paper | Colorectal | WLE + EUS | Fusion type | G1 multimodal fusion | G2 imbalance / small data | G3 explainability |
|---|---|---|---|---|---|---|---|
| 1 | Lv 2024 | ○ | ○ (EUS) | none | ○ | ◐ (small-n regime) | ○ |
| 2 | Kim 2020 | ○ | ○ (EUS) | none | ○ | ◐ (hierarchical decomposition) | ○ |
| 3 | Hirai 2022 | ○ | ○ (EUS) | none | ○ | ◐ (5-class, multicentre) | ○ |
| 4 | Baltrušaitis 2019 | ○ | ○ | taxonomy | ◐ | ○ | ○ |
| 5 | Neverova 2016 | ○ | ○ | gradual + ModDrop | ◐ (missing modality) | ◐ | ○ |
| 6 | Buda 2018 | ○ | ○ | none | ○ | ● (non-medical) | ○ |
| 7 | Selvaraju 2020 | ○ | ○ | none | ○ | ○ | ● (per-image maps) |
| 8 | Zhu 2023 | ○ (gastric) | ● | paths + attention BiLSTM | ● | ○ (named, not treated) | ◐ (Grad-CAM) |
| 9 | Li 2025 BMC | ○ (GI, mini-probe) | ● | gated + cross-attention (+ text) | ● | ◐ (mild imbalance, no resampling) | ◐ (Grad-CAM, EUS only) |
| 10 | Li 2025 Sci Rep | ○ | ○ (EUS) | none | ○ | ○ | ● (attribute-based) |
| 11 | Dai 2021 | ○ | ○ | CNN + transformer | ● (transferable) | ◐ (small data) | ○ |
| 12 | Chen 2022 | ○ | ○ | multimodal attention | ◐ | ○ | ● (per-modality) |
| 13 | Zhang 2023 | ○ | ○ | none | ○ | ● (non-medical) | ○ |
| 14 | Azizi 2023 | ○ | ○ | none | ○ | ● (small-data) | ○ |
| 15 | van der Velden 2022 | ○ | ○ | none | ○ | ○ | ● (survey) |
| 16 | Chen 2025 AIOSCOPE-WE | ● | ● | combined WLE and EUS | ● | ○ (methods unverified) | ○ (unverified) |

### What the matrix supports, and what it does not

- **G1 concerns the evaluation gap.** Chen et al. published AIOSCOPE-WE in 2025, a colorectal WLE+EUS classifier evaluated internally and externally on 510 patients from seven hospitals. It distinguishes NET, lipoma, leiomyoma and inflammatory hyperplasia. The authors report 92.1% internal accuracy and 84.9% external accuracy for multimodal classification. Shared authors and institutions make overlap with CAD-SEL plausible, with patient-level overlap unverified. CAD-SEL enables a public benchmark with nested patient-level evaluation, balanced metrics, separate NET G1/G2 results, rectal subgroup reporting and paired comparisons of the contribution of EUS. [Chen et al., Digestive and Liver Disease](https://doi.org/10.1016/j.dld.2025.06.003)
- **G2 concerns the effect of class imbalance.** Zhu 2023 mentions imbalance, and Li 2025 reports a 140:104:123 training split without resampling. The AIOSCOPE-WE abstract reports aggregate accuracy on an imbalanced cohort. A controlled comparison of imbalance methods in public colorectal SEL data remains open.
- **G3 is partly filled.** Grad-CAM exists in Zhu and Li; attribute-level interpretation exists in Li's Sci Rep paper. What I found missing in the SEL papers is **a quantitative per-modality contribution analysis** and a **faithfulness test of the heatmaps**. Li 2025 itself says the model remains "partly opaque".

---

## 5. Most promising methods, ranked by evidence for this problem

1. **Case-level set pairing + case-level aggregation** (Li 2025, established in a SEL paper). Combinatorial within-case WLE x EUS pairing multiplies training pairs and fits CAD-SEL's lack of frame correspondence. Patient-grouped splits are required (Li 2025 does this).
2. **Gated + cross-attention fusion with modality dropout** (Li 2025 and Neverova 2016, established). Already present in this repo.
3. **Oversampling / threshold correction** (Buda 2018, established on natural images only) and the re-balancing family (Zhang 2023). Which one wins here is untested.
4. **Self-supervised intermediate pretraining** (Azizi 2023, established for other medical domains). Not shown for endoscopy or EUS.
5. **Grad-CAM plus attribute or modality-level explanation** (Zhu 2023, Li 2025, Chen 2022, established in their own domains).

---

## 6. Proposed architecture (a proposal, not an established result)

**Where the repo already is.** The current two-tower model already has independent per-modality towers (CNNs, DeiT, MobileViT, DINOv3 S/B/L), attention pooling over a patient's frames, gated and symmetric cross-attention fusion heads, modality dropout 0.3, weighted CE, lesion-crop input, nested patient-level CV with 3 seeds, Grad-CAM and ViT-attention maps, and a counterfactual shortcut gate (`cadsel/fusion.py`, `cadsel/joint_fusion_model.py`, FINDINGS.md section 15). Per the project's own notes (handoff and FINDINGS, not re-run here): fusion adds at most ~0.02 over WLE-only for every backbone, the DINOv3 lead is not significant after Holm correction, and subtype balanced accuracy tops out around 0.45-0.48. A new fusion block is therefore unlikely to move the headline number much, and the paper's contribution may be as much the rigorous evaluation as the architecture.

**Proposed increments** (each is a hypothesis to ablate; none is validated):

| Component | Proposal | Basis |
|---|---|---|
| Fusion | **Asymmetric, "do-no-harm" fusion**: WLE tokens are the query; EUS tokens are keys/values via cross-attention; a learned missing-EUS token; a residual gate initialised near zero so the model starts as WLE-only. Auxiliary unimodal heads on each tower. | Gated cross-attention (Li 2025), ModDrop (Neverova 2016). The asymmetry and zero-init gate are my design choice, motivated by WLE-only being the stronger tower in this repo. |
| Pairing | Sample random within-patient WLE x EUS pairs each epoch; aggregate at patient level | Li 2025 |
| Small data | Continue self-supervised pretraining of both towers on all CAD-SEL frames (including the 220 WLE-only patients), training folds only, before supervised fine-tuning | Azizi 2023 (other domains) |
| Imbalance | Hierarchical head (NET vs non-NET, then subtype within group); class-balanced patient sampling; logit-adjusted or balanced-softmax loss; optional decoupled classifier re-training; post-hoc prior correction. Compare against the current weighted CE | Buda 2018, Zhang 2023 (natural-image evidence) |
| Explainability | (a) Grad-CAM / ViT attention per tower; (b) **exact two-player Shapley modality contribution** per patient (4 forward passes: none, WLE, EUS, both); (c) gate / attention weights logged; (d) heatmap faithfulness: energy inside the annotated box, deletion/insertion curves, randomisation sanity check | Selvaraju 2020, van der Velden 2022, Chen 2022 (idea only). The Shapley-over-modalities step is my suggestion; I did not verify a published equivalent for SELs |
| No clinical text | Replace Li 2025's text guidance with **learned class prototypes** in a shared space, or drop alignment entirely | Li 2025 used BERT lesion-attribute text; CAD-SEL has no attribute labels, so this is untested |

**Evaluation plan** (most of it exists in the repo):

- Nested, patient-grouped, stratified CV; repeated seeds; paired tests with Holm correction; patient-level bootstrap CIs.
- **Leave-one-centre-out** across the six centres (the repo has a Center-1 to C2-6 variant).
- Metrics: balanced accuracy, macro-F1, per-class recall (NET G1/G2 and leiomyoma separately), macro one-vs-rest AUROC, MCC and calibration error. Also report four-class accuracy with NET grades merged for context alongside AIOSCOPE-WE; the cohorts and splits differ.
- Baselines: WLE-only, EUS-only, late-logit fusion, concatenation, the current gated head, and TransMed-style token fusion.
- Missing-EUS stress test (mask EUS at inference) and an EUS-present-only subgroup.
- Shortcut controls: box-geometry-only baseline, lesion-free crop, background swap. The repo's audit found the label partly recoverable from lesion-free crops, and the current lesion-crop model uses ground-truth boxes at test time. A detector-predicted-box or full-frame result is needed before any deployment claim.
- Untouched hold-out: the repo notes that hyper-parameters were tuned on the same 641 patients. Freeze the design before touching a final split.

**Proposed positioning.** We benchmark colorectal SEL classification on the public CAD-SEL dataset with nested patient-level evaluation. We measure the contribution of EUS across modalities and subgroups and report NET G1 and G2 separately. AIOSCOPE-WE is direct prior work on colorectal WLE+EUS classification. [Chen et al., Digestive and Liver Disease](https://doi.org/10.1016/j.dld.2025.06.003)

---

## 7. Leads not verified (do not cite without checking)

- Ma W, et al., "Toward Clinically Assisted Colorectal Polyp Recognition via Structured Cross-modal Representation Consistency", arXiv:2206.11826. Per the search snippet: trains with paired NBI, infers on white light only. Relevant to the "EUS missing at test time" case. I did not verify a journal version.
- arXiv:2505.19319, "Holistic White-light Polyp Classification via Alignment-free Dense Distillation of Auxiliary Optical Chromoendoscopy". Title only; "alignment-free" is relevant to unpaired frames.
- ClinicalTrials.gov NCT07078136, a registered multimodal upper-GI SEL AI study (from a search snippet; not read).
