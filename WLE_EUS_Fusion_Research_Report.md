# Transferable vision-language fusion for WLE–EUS lesion classification

**Research and implementation report | 25 November 2026**

## Executive summary

This report prioritizes fusion operators originally developed for image–text learning that can be retrained to combine white-light endoscopy (WLE) and endoscopic ultrasound (EUS), without requiring text at inference. The recommended experimental sequence is MLB → MFB → bidirectional FiLM → FiLM–MFB → BAN → query-based fusion. BLOCK and MUTAN are optional extensions. These priorities are engineering judgments, not measured clinical rankings.

The central hypothesis is that surface morphology and subsurface tissue characteristics contain complementary information, and that explicit multiplicative interactions or conditional feature modulation may exploit that complementarity better than simple concatenation. A stronger research contribution would test this hypothesis under controlled patient-level evaluation, rather than merely assembling existing modules.

## 1. Notation

| Symbol | Meaning |
|---|---|
| B | Batch size |
| C | Number of diagnosis classes |
| X_w, X_e | WLE and EUS input images |
| T_w, T_e | Spatial feature tokens, shapes B × N_w × D_w and B × N_e × D_e |
| N_w, N_e | Number of spatial tokens per modality |
| D_w, D_e | Encoder feature dimensions |
| d | Common projected feature dimension |
| x, y | Pooled WLE and EUS representations, each B × d |
| z | Fused representation |
| o | Output fusion dimension |
| k | Number of factors per MFB output |
| r | Low-rank projection dimension |
| U, V, P | Trainable projection matrices |
| γ, β | Feature-wise scaling and shift |
| ⊙ | Element-wise multiplication |
| A | Cross-modal attention matrix |
| K | Number of learnable latent queries |
| p | Predicted class probabilities |

## 2. Clinical task and related work

WLE represents surface characteristics, whereas EUS provides information about lesion depth, layer of origin, internal echogenicity and boundaries. The two modalities are not necessarily spatially registered. A WLE patch does not correspond to the same anatomical coordinate in an EUS patch. Token-pair attention can learn associations without assuming pixel correspondence, but such associations do not establish anatomical alignment.

Two important disease-specific studies already exist:

- **AIOSCOPE-WE (Chen et al., 2025)** [1]: a seven-hospital study involving 510 patients, 5,118 WLE images and 4,950 EUS images. Reported internal and external classification accuracies were 92.1% and 84.9%, respectively. This establishes that multimodal endoscopic classification is not itself novel. The accessible abstract does not establish the exact fusion operator; consult the full methods before reproducing it.
- **ECMAI-WME (2025)** [2]: compared sequential and parallel fusion; the parallel model used ViT-B/16 visual features, BERT-based clinical text features, alignment objectives, gating and cross-attention. It provides a relevant precedent but is not directly equivalent to an image-only two-stream classifier. Its target categories and inputs must be matched before comparing results.

### Dataset opportunity

**CAD-SEL (2026)** [3] is a particularly relevant public resource. Its publication describes 4,912 annotated images from 641 patients with five histologically confirmed colorectal SEL subtypes, paired WLE/EUS modalities and lesion bounding boxes. Detection benchmarks are provided. Verify the actual downloaded labels, patient identifiers, pairing structure, license and split files before classifier development. Dataset files were not downloaded or inspected for this report.

Do not automatically map every histological subtype into benign or malignant. Obtain a clinically reviewed label mapping based on the dataset definitions, histopathology and intended endpoint. Consider subtype classification as the primary task if a defensible binary mapping is unavailable. NET and GIST behavior cannot be safely reduced to a universal binary rule without context.

## 3. Shared experimental architecture

```mermaid
flowchart TD
 W[WLE image] --> EW[WLE encoder]
 E[EUS image] --> EE[EUS encoder]
 EW --> TW[WLE spatial tokens]
 EE --> TE[EUS spatial tokens]
 TW --> F[Replaceable fusion module]
 TE --> F
 F --> H[Classification head]
 H --> P[Diagnosis probabilities]
```

Use separate ImageNet-pretrained ResNet18 encoders initially, with 224 × 224 inputs and final 7 × 7 feature maps (49 tokens of 512 channels). Project to d = 256 with modality-specific linear layers and normalization. For pooled fusion, average tokens independently. For spatial fusion, retain tokens. These are suggested starting settings, not dataset-validated optima. Repeat the best experiments with a stronger backbone only after isolating fusion effects. Preserve ultrasound grayscale information (replicate channels if required by pretrained weights); remove nonclinical overlays without removing lesion content.

## 4. Candidate ranking

| Priority | Candidate | Input | Main strength | Main risk |
|---|---|---|---|---|
| 1 | MFB | Pooled vectors | Explicit factorized interactions | Overfitting / loss of location |
| 2 | Bidirectional FiLM | Tokens + pooled context | Lightweight cross-modal conditioning | Suppression of useful features |
| 3 | FiLM + MFB | Tokens then pooled vectors | Complementary mechanisms | Added capacity confound |
| 4 | BAN-inspired | Spatial tokens | All-pairs bilinear attention | Spurious region associations |
| 5 | MLB | Pooled vectors | Simple multiplicative control | Restricted interaction rank |
| 6 | Query bottleneck | Spatial tokens | Compact multimodal representation | Data and tuning requirements |
| 7 | MUTAN / BLOCK | Pooled vectors | Structured tensor interactions | Implementation complexity |

MLB should be implemented first despite its lower research priority: it is an inexpensive control for the more expressive methods. MCB and MFH are secondary candidates if the main shortlist is inconclusive.

## 5. Candidate 1: Multimodal Factorized Bilinear Pooling (MFB)

**Base paper:** Yu et al., ICCV 2017 [4]. Originally developed for visual question answering (VQA), with image and question representations.

### Mechanism

For x and y in R^d, train U and V in R^(d × ok). Compute a = Uᵀx, b = Vᵀy and h = a ⊙ b. Reshape h into o × k, then sum along k:

$$z_i=\sum_{j=1}^{k}(u_{ij}^{T}x)(v_{ij}^{T}y).$$

The expression represents a rank-at-most-k bilinear form for each output dimension. Apply dropout to the product, signed square root and L2 normalization, as in the MFB family. No text encoder or language loss is needed.

For d = o = 256, k = 5, the projections each output 1,280 values and together have 655,360 weights (excluding biases). A full bilinear mapping with 256 outputs would require 16,777,216 weights. The comparison excludes shared encoders and classifier.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MFB(nn.Module):
    def __init__(self, d=256, out=256, k=5):
        super().__init__()
        self.out, self.k = out, k
        self.u = nn.Linear(d, out*k, bias=False)
        self.v = nn.Linear(d, out*k, bias=False)
        self.drop = nn.Dropout(0.1)
    def forward(self, x, y):
        h = self.drop(self.u(x)*self.v(y))
        z = h.reshape(x.size(0), self.out, self.k).sum(-1)
        z = z.sign()*torch.sqrt(z.abs()+1e-8)
        return F.normalize(z, dim=-1)
```

**Clinical hypothesis:** combinations of surface morphology and tissue-layer characteristics may discriminate subtypes better than independent additive evidence. The model does not guarantee that any factor represents an identifiable clinical attribute.

**Experiment:** k ∈ {1, 2, 5}; compare against MLB, concatenation with a capacity-matched MLP and MFB plus unimodal residual features. The residual variant prevents exclusive information from being discarded by multiplication. Prefer validation macro-F1 for selection. Original author code: https://github.com/yuzcccc/mfb.

## 6. Candidate 2: Bidirectional Feature-wise Linear Modulation (FiLM)

**Base paper:** Perez et al., AAAI 2018 [5]. The original module uses question information to generate affine modulation of visual channels.

Adaptation: EUS context generates the scaling and shift applied to WLE spatial tokens; WLE context independently generates the EUS modulation parameters. Use the original unmodulated pooled features for both generators, avoiding a circular dependency.

$$T'_w=(1+\Delta\gamma_e)\odot T_w+\beta_e,$$
$$T'_e=(1+\Delta\gamma_w)\odot T_e+\beta_w.$$

Broadcast each B × d vector over its target token dimension. Initialize the final generator layer near zero so that the module starts as approximately identity. Use bounded scale changes initially to reduce unstable conditioning. This is an adaptation, not a requirement of the original paper.

```python
class BiFiLM(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.e2w = nn.Linear(d, 2*d)
        self.w2e = nn.Linear(d, 2*d)
        for layer in (self.e2w, self.w2e):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
    def modulate(self, tokens, context, generator):
        scale, shift = generator(context).chunk(2, dim=-1)
        return tokens*(1+scale.tanh().unsqueeze(1)) + shift.unsqueeze(1)
    def forward(self, w, e):
        x, y = w.mean(1), e.mean(1)
        return self.modulate(w,y,self.e2w), self.modulate(e,x,self.w2e)
```

Two direct affine generators contain 4d² + 4d parameters (263,168 for d=256). Pool and concatenate the outputs for standalone FiLM classification. Modulation happens before pooling to preserve spatial maps for inspection, although channel-wise affine modulation commutes with mean pooling unless further nonlinear/spatial processing is inserted.

**Hypothesis:** internal lesion evidence can condition the relevance of surface features, and vice versa. **Ablations:** EUS→WLE only; WLE→EUS only; bidirectional; scale only; shift only. Assess modality reliance by corrupting one modality and observing performance and calibration. Channel scaling is not a causal explanation.

## 7. Candidate 3: Bidirectional FiLM + MFB (preferred combined proposal)

```mermaid
flowchart TD
 W[WLE tokens] --> FW[Modulate WLE]
 E[EUS tokens] --> FE[Modulate EUS]
 W -. Pooled context .-> FE
 E -. Pooled context .-> FW
 FW --> PW[Pool WLE]
 FE --> PE[Pool EUS]
 PW --> M[MFB]
 PE --> M
 M --> H[Classifier]
```

Use the two modules above: `w1,e1 = film(w,e); z = mfb(w1.mean(1),e1.mean(1))`. An optional residual variant concatenates z with the original pooled x,y. If using residuals, normalize branches before concatenation and adjust the classifier input dimension from o to o+2d.

The motivation is complementary functionality: FiLM modifies channels conditionally, while MFB explicitly measures multiplicative interactions. The combination can also increase polynomial interaction complexity and overfit. Test FiLM alone, MFB alone, the combined variant and parameter-matched MLP before claiming synergy. Do not simultaneously add attention, multiscale features and auxiliary losses in the first experiment.

**Potential extension:** quality-aware conditioning. Obtain modality-quality scores from explicit blur/noise annotations or controlled corruption, and shrink modulation toward identity when the conditioning image is unreliable. Compare against simple quality-weighted concatenation. Quality scores should not be assumed calibrated merely because they come from a sigmoid.

## 8. Candidate 4: Bilinear Attention Networks (BAN)

**Base paper:** Kim et al., NeurIPS 2018 [6]. BAN captures interactions between sets of visual regions and question tokens using bilinear attention. For WLE–EUS, both sets are visual tokens.

A simplified single-glimpse BAN-inspired operator (not a faithful reimplementation):

$$u_i=U^T T_{w,i},\quad v_j=V^T T_{e,j},$$
$$S_{ij}=q^T(u_i\odot v_j)/\sqrt r,$$
$$A_{ij}=\operatorname{softmax}_{i,j}(S_{ij}),$$
$$z=\sum_{i,j}A_{ij}(u_i\odot v_j).$$

Here q is a learned vector of length r and softmax is over all valid token pairs. Mask padded tokens before softmax. The fused output has r channels. Multiple glimpses use separately learned q vectors and combine their outputs. Start with one glimpse, r=128, 49 tokens from each image (2,401 pair scores).

```python
class BilinearAttention(nn.Module):
    def __init__(self, d=256, r=128):
        super().__init__()
        self.u, self.v = nn.Linear(d,r), nn.Linear(d,r)
        self.q = nn.Parameter(torch.ones(r))
    def forward(self, w, e):
        u, v = self.u(w), self.v(e)
        s = torch.einsum('bnr,r,bmr->bnm',u,self.q,v)
        a = (s / u.size(-1)**0.5).flatten(1).softmax(-1).reshape_as(s)
        z = torch.einsum('bnm,bnr,bmr->br',a,u,v)
        return z, a
```

Forward attention scoring and pooling scale approximately as O(B N_w N_e r). Avoid explicitly building a B × N_w × N_e × r interaction tensor. The example assumes fixed-size, valid token sets.

**Why promising:** unlike pooled methods, it offers explicit regional interactions even when the images are not registered. Compare with standard bidirectional cross-attention under the same token resolution and similar parameter budget. Attention maps can be marginalized over the opposite modality for visualization, but must not be interpreted as confirmed anatomical correspondences. If bounding boxes are available, test lesion ROI features as a separate controlled experiment.

## 9. Candidate 5: Multimodal Low-rank Bilinear Pooling (MLB)

**Base paper:** Kim et al., ICLR 2017 [7].

$$z=P^T(\tanh(U^Tx)\odot\tanh(V^Ty)).$$

Use r=256 initially. This is a compact multiplicative baseline. Without an output projection and with k=1, MFB has a related but not identical structure; activation and normalization differences matter. Implement a separate MLB baseline with tanh and output projection.

```python
class MLB(nn.Module):
    def __init__(self,d=256,r=256,out=256):
        super().__init__()
        self.u,self.v = nn.Linear(d,r),nn.Linear(d,r)
        self.p = nn.Linear(r,out)
    def forward(self,x,y):
        return self.p(self.u(x).tanh()*self.v(y).tanh())
```

The main limitation is restricted interaction expressivity at low rank. It is important to establish whether increasing MFB factors yields improvements over this simpler alternative rather than assuming it does.

## 10. Candidate 6: Q-Former-inspired query bottleneck

**Base paper:** BLIP-2, Li et al., ICML 2023 [8]. The original Q-Former bridges an image encoder and language model with learnable queries and multimodal pretraining. The proposed dual-image module borrows the query bottleneck only, not BLIP-2 pretrained weights or its language objectives.

Project both token streams to d=256, add learned modality embeddings and optionally within-modality positional embeddings, concatenate tokens, and let K=8 or 16 learned queries attend to the combined memory. One or two cross-attention/self-attention blocks with four heads are a reasonable initial configuration. Pool the output queries for classification.

```python
class QueryFusion(nn.Module):
    def __init__(self,d=256,k=8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1,k,d)*0.02)
        self.mod = nn.Parameter(torch.randn(2,d)*0.02)
        self.cross = nn.MultiheadAttention(d,4,batch_first=True)
        self.norm = nn.LayerNorm(d)
    def forward(self,w,e):
        mem = torch.cat([w+self.mod[0],e+self.mod[1]],dim=1)
        q = self.q.expand(w.size(0),-1,-1)
        h,_ = self.cross(q,mem,mem,need_weights=False)
        return self.norm(q+h).mean(1)
```

This minimal example is a latent attention pooling baseline, not the complete Q-Former; add query self-attention and feed-forward layers as separate ablations. Query-to-memory scoring grows with K(N_w+N_e) rather than all cross-modal pairs, excluding projections and other layers. Risks include collapse of queries to a dominant modality, insufficient training data and redundant query representations. Test modality balanced sampling, separate modality query branches, and query count ablations. Do not presume each query corresponds to a clinical concept.

## 11. Other candidates and when to use them

| Method | Mechanism | Recommendation |
|---|---|---|
| MUTAN [9] | Tucker decomposition of a bilinear interaction tensor | Try if MFB improves performance and richer interactions are justified. Tune core ranks conservatively. |
| BLOCK [10] | Block-superdiagonal tensor decomposition | Useful optional comparison of structured interaction subspaces. Match parameter budget; start with few blocks. |
| MCB [11] | Count Sketch and FFT approximate an outer product | Historical baseline; output size and random sketch seed need control. |
| MFH [12] | Higher-order multiplicative interactions through cascaded factorized pooling | Try after MFB; extra interactions can amplify noise and overfitting. |
| MCAN [13] | Modular self-attention and guided/co-attention | Relevant if rich token interactions are essential, but close to existing cross-attention baselines. |

For MUTAN, the generic Tucker formulation is z=P(G ×₁ Uᵀx ×₂ Vᵀy), with G a reduced three-way tensor. BLOCK generalizes structured interactions across blocks. Neither is assumed to be superior on this medical dataset.

## 12. Training and evaluation protocol

### Data integrity

1. Split by patient before creating image pairs, augmentations, crops or oversampling. All lesions and frames from the same patient must remain in one partition.
2. Use lesion IDs for pairing; never pair unrelated lesions just because the class matches. If a case contains many frames, sample pairs per epoch or pool each modality at lesion level. Exhaustive pair generation inflates image count, not independent sample size.
3. If hospital identifiers are available, reserve an independent center when feasible. Otherwise use stratified grouped cross-validation, e.g. five folds if class counts support it. Keep the final test set untouched until model selection is complete.
4. Use identical preprocessing and training augmentations across fusion models. Avoid unrealistic flips or intensity changes that erase medically meaningful characteristics. Fit normalization and class weighting on the training partition only.
5. Use ground-truth histology as the diagnostic reference. Verify lesion IDs, label mapping, duplicate frames, missing modalities and possible device/institution confounding.

### Starting configuration (tune only on validation)

| Item | Suggested starting point |
|---|---|
| Encoder | Two separate pretrained ResNet18 streams |
| Input resolution | 224 × 224; assess higher resolution later |
| Shared latent dimension | 256 |
| Optimizer | AdamW |
| Fusion/head learning rate | 3e-4 |
| Fine-tuning learning rate | 1e-5 to 3e-5 for encoders |
| Weight decay | 1e-4 |
| Batch size | 16 paired samples, adjust to memory |
| Training | Up to 50 epochs with early stopping (patience 8–10) |
| Loss | Cross-entropy; compare training-derived class weights if imbalanced |
| Seeds | At least 3 for promising models, on identical splits |

First train the head/fusion with frozen encoders, then fine-tune consistently across candidates. Use raw logits with PyTorch cross-entropy. For multiclass prediction use softmax at inference; for a binary head use either two logits with cross-entropy or one logit with BCEWithLogitsLoss, consistently.

### Ablation matrix

| ID | Model | Question |
|---|---|---|
| E01 | WLE only | Surface-only performance |
| E02 | EUS only | Subsurface-only performance |
| E03 | Average probabilities | Late fusion baseline |
| E04 | Concatenation + MLP | Standard feature fusion |
| E05 | Gated fusion | Adaptive weighting baseline |
| E06 | Bidirectional cross-attention | Established token fusion baseline |
| E07 | MLB | Low-rank interaction |
| E08 | MFB | Multiple factors |
| E09 | FiLM single direction | Directional conditioning |
| E10 | BiFiLM | Bidirectional conditioning |
| E11 | BiFiLM + MFB | Combined mechanism |
| E12 | BiFiLM + MFB + residual | Preserve modality-specific evidence |
| E13 | BAN-inspired | Regional bilinear interaction |
| E14 | Query fusion | Learned bottleneck |
| E15 | Quality-aware best model | Robustness extension |

Run E01–E08 and E10–E11 first if resources are limited. Equalize training schedules, tuning budgets, classifier depth and encoder capacity. Report both native and approximately parameter-matched baselines where feasible.

### Metrics and uncertainty

Report lesion- or patient-level outcomes using a prespecified aggregation rule (e.g. average pair probabilities per lesion). Use macro-F1, balanced accuracy, per-class sensitivity and specificity, AUROC (one-vs-rest macro for multiclass), AUPRC, confusion matrix and accuracy. For binary malignant-risk classification also report sensitivity at a predefined specificity and calibration (Brier score, reliability plot). Select thresholds on validation only. Use patient-cluster bootstrap confidence intervals and paired resampling to compare models on the same cases; avoid treating correlated frames or folds as independent observations. Record parameter counts, FLOPs or MACs with convention stated, peak GPU memory and latency under identical hardware and batch settings.

Create robustness tests with realistic blur, noise and missing-modality scenarios. A model trained only on complete pairs is not automatically robust to absent inputs; train with explicit modality masks/dropout if this is an intended deployment condition. Do not interpret synthetic corruption tests as clinical validation.

## 13. Explainability and clinical review

Use modality-specific Grad-CAM on the final convolutional block and backpropagate the same fused class logit through both encoders. For ViT models, use a suitable token reshape and layer with nonzero spatial gradients, or another validated attribution technique. A heatmap from an independent unimodal classifier is not an explanation of the fused classifier.

Compare attribution with lesion boxes using a prespecified localization metric, while acknowledging that boxes do not identify all diagnostic regions. Consider deletion/occlusion tests, randomized-weight sanity checks, modality masking and blinded clinician review. BAN attention and FiLM scale distributions are additional exploratory visualizations, not causal explanations. Report successes and failures, including cases of confident wrong diagnosis.

## 14. Practical implementation roadmap

- Phase 1: obtain CAD-SEL or an approved local dataset; audit labels and patient grouping; build unimodal and concatenation baselines.
- Phase 2: implement MLB and MFB using frozen embeddings for rapid screening; then fine-tune top candidates under identical settings.
- Phase 3: implement BiFiLM and FiLM–MFB; isolate the separate contributions; examine whether residual features improve performance.
- Phase 4: compare BAN and query fusion on spatial tokens. Explore BLOCK/MUTAN only if justified by validation evidence.
- Phase 5: lock the selected architecture; evaluate held-out cases, uncertainty, calibration and Grad-CAM; document failure cases and limitations.

Recommended code organization:

```text
project/
  data/manifest.csv       # patient_id, lesion_id, modality, path, label, center
  splits/                # immutable patient-level split definitions
  models/encoders.py
  models/fusion.py        # MLB, MFB, FiLM, BAN, query fusion
  models/classifier.py
  configs/               # one experiment configuration per run
  train.py
  evaluate.py
  explain.py
  results/               # metrics, predictions, seeds and model sizes
```

The code snippets in this report are illustrative PyTorch modules, not a complete training repository. They assume normalized fixed-size input tokens and have not been executed or benchmarked here.

## 15. Research gap and publication framing

A defensible research question: **Do factorized multiplicative fusion and bidirectional cross-modal conditioning improve image-only colorectal SEL classification relative to capacity-matched conventional fusion, particularly under modality quality variation?**

Possible working title: *Bidirectional Feature Modulation and Factorized Bilinear Fusion for Dual-Modal Colorectal Subepithelial Lesion Classification.*

Possible contributions, conditional on evidence: (i) adaptation and controlled comparison of vision-language fusion operators for complementary endoscopic images; (ii) a lightweight conditional bilinear fusion architecture; (iii) patient-level robustness and modality-specific attribution analysis. Avoid claims of being first, superior or clinically deployable until verified. Search PubMed, IEEE Xplore, Scopus and Google Scholar with combinations of `subepithelial lesion`, `WLE`, `EUS`, `endoscopic ultrasound`, `bilinear pooling`, `FiLM`, `BAN`, `MUTAN`, `Q-Former`, and `multimodal fusion`. Expand to gastric SEL and other dual-image medical domains. Record search dates, screening decisions and full-text findings.

The targeted literature check used for this report establishes relevant clinical precedents and a dataset opportunity; it is not a systematic novelty review. No candidate has been experimentally validated here on WLE–EUS. The actual data available to the project, GPU budget and intended label schema were not supplied; suggested settings are provisional.

## 16. References and reading order

1. Chen et al. (2025). *Multi-modal endoscopic artificial intelligence system improving classification of colorectal subepithelial lesions: a multicenter study.* Digestive and Liver Disease. https://doi.org/10.1016/j.dld.2025.06.003
2. *Multimodal artificial intelligence for subepithelial lesion classification and characterization: a multicenter comparative study (with video).* (2025). BMC Medical Informatics and Decision Making. https://doi.org/10.1186/s12911-025-03147-9 ; full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC12355745/
3. *CAD-SEL: A dual-modal colonoscopy dataset of subepithelial lesion.* (2026). Scientific Data. https://doi.org/10.1038/s41597-026-07331-y
4. Yu et al. (2017). *Multi-modal Factorized Bilinear Pooling with Co-attention Learning for Visual Question Answering.* ICCV. https://doi.org/10.1109/ICCV.2017.202 ; https://arxiv.org/abs/1708.01471
5. Perez et al. (2018). *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI. https://arxiv.org/abs/1709.07871
6. Kim et al. (2018). *Bilinear Attention Networks.* NeurIPS. https://arxiv.org/abs/1805.07932
7. Kim et al. (2017). *Hadamard Product for Low-rank Bilinear Pooling.* ICLR. https://arxiv.org/abs/1610.04325
8. Li et al. (2023). *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models.* ICML. https://arxiv.org/abs/2301.12597
9. Ben-Younes et al. (2017). *MUTAN: Multimodal Tucker Fusion for Visual Question Answering.* ICCV. https://arxiv.org/abs/1705.06676
10. Ben-Younes et al. (2019). *BLOCK: Bilinear Superdiagonal Fusion for Visual Question Answering and Visual Relationship Detection.* AAAI. https://arxiv.org/abs/1902.00038
11. Fukui et al. (2016). *Multimodal Compact Bilinear Pooling for Visual Question Answering and Visual Grounding.* EMNLP. https://arxiv.org/abs/1606.01847
12. Yu et al. *Beyond Bilinear: Generalized Multimodal Factorized High-order Pooling for Visual Question Answering.* https://arxiv.org/abs/1708.03619
13. Yu et al. (2019). *Deep Modular Co-Attention Networks for Visual Question Answering.* CVPR. https://arxiv.org/abs/1906.10770

Read [3], [1], [2], [7], [4], [5] and [6] in that order: dataset and clinical context first, followed by the most practical fusion methods. The clinical references and MFB were checked through targeted web retrieval; the remaining foundational paper links are provided as reading references and were not individually full-text verified during this report.

## Final recommendation

Start with MFB and BiFiLM as independent candidates. Combine them only after individual performance is understood. BAN is the strongest alternative to investigate if spatial interactions are important; the query bottleneck is a useful exploratory transformer comparison. Judge the winner on patient-level generalization, not training accuracy or architectural complexity.
