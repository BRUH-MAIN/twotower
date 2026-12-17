"""Patient-level two-stream fusion of WLE and EUS.

Motivation
----------
CAD-SEL is a dual-modal dataset, but the paper's baselines — and every unimodal
run in this workspace — treat the modalities as two separate problems. All 421 EUS
patients also have WLE frames, so the two views of a lesion can be combined. What
they cannot be is *paired*: there is no frame-to-frame correspondence (median 4 WLE
and 4 EUS frames per patient), so fusion happens at the level of the patient, over
two unordered sets of frames.

That makes this a different task from Table 4/5, which score per image. This module
reports patient-level balanced accuracy and macro-F1 and must not be compared
against an AP number.

Design notes
------------
*Lesion ROI features, not global pooling.* Experiment 3 found the label is 68-95%
recoverable from lesion-*free* crops, so a globally pooled frame descriptor mostly
encodes context. Taking the ROI features of the detector's highest-scoring box
forces the descriptor onto the lesion itself.

*Attention pooling over frames.* Frames of one patient vary in quality; a mean
would let a blurred or off-target frame drag the patient's descriptor. The
attention weights are learned per modality.

*Modality dropout.* EUS was performed on only 421 of 641 patients, so the model
must work when EUS is absent — both to use the 220 WLE-only patients as training
signal and because WLE-only is the common case in the clinic. Dropping a stream at
random during training is what makes the missing-modality path work rather than
merely not crash.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, NamedTuple, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fusion_ops
from .config import MODALITY_NAMES, TASK_CLASSES
from .data import Sample, make_normalizer
from .models import set_active_modality

# Patient-level label spaces. The 5-way subtype task keeps NET_G1/NET_G2 separate
# (they are separate directories); the detection label space collapses them, so
# this is strictly the harder target.
SUBTYPES = ["NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm"]
BINARY = ["NET", "non-NET"]


def patient_classes(task: str) -> list[str]:
    return BINARY if task == "binary" else SUBTYPES


def patient_label(subtype: str, task: str) -> str:
    """Label a patient from its subtype directory.

    Mirrors ``experiments/harness.label_of`` so the fusion numbers sit on the same
    label convention as the shortcut diagnostics.
    """
    if task == "binary":
        return "NET" if subtype.startswith("NET") else "non-NET"
    return subtype


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
@dataclass
class PatientFeatures:
    """Per-patient frame descriptors, grouped by modality."""

    patient_key: str
    subtype: str
    center: str
    # modality -> (n_frames, feature_dim)
    frames: dict[str, np.ndarray]

    def has(self, modality: str) -> bool:
        return modality in self.frames and len(self.frames[modality]) > 0


@torch.no_grad()
def extract_features(
    model,
    samples: Sequence[Sample],
    device: torch.device,
    input_mode: str = "reference",
    per_modality_norm: bool = True,
    img_size: int = 640,
    batch_size: int = 8,
    progress: bool = True,
) -> dict[str, PatientFeatures]:
    """Run the frozen detector over every frame and keep one descriptor each.

    The descriptor is the ROI ``box_head`` output of the highest-scoring detection,
    concatenated with that detection's class posterior. The posterior is included
    because the detector's own opinion is a strong, cheap signal, and the head can
    learn to override it when the two modalities disagree.

    Frames where the detector proposes nothing are represented by a zero vector, so
    "the detector found no lesion here" stays in the record rather than silently
    shrinking the frame set.

    ``model`` is either one shared detector (the Stage 1 joint/FiLM-conditioned
    model this was originally written for -- ``set_active_modality`` selects its
    conditioning per batch) or a ``{"WLE": model, "EUS": model}`` dict of
    *independent* per-modality detectors (e.g. one with an ultrasound-pretrained
    backbone via ``--backbone-weights``, the other not). In the dict case each
    batch is routed to its own modality's model instead, and
    ``set_active_modality`` is skipped since independent models have no shared
    conditioning to select. Both share one ``img_size``/``input_mode`` here
    (the dataset/transform are still built once for every frame) -- train the
    two detectors with matching values if using the dict form.
    """
    from torch.utils.data import DataLoader

    from .data import CadSelDetectionDataset, ModalityBatchSampler, collate_fn

    separate_models = isinstance(model, dict)
    models = model if separate_models else {m: model for m in MODALITY_NAMES}
    for m in models.values():
        m.eval().to(device)
    normalize = make_normalizer(input_mode, per_modality=per_modality_norm)

    dataset = CadSelDetectionDataset(
        samples, task="multiclass", img_size=img_size, train=False,
        input_mode=input_mode,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=ModalityBatchSampler(samples, batch_size, shuffle=False),
        collate_fn=collate_fn, num_workers=0,
    )

    per_frame: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: defaultdict(list)
    )
    n_classes = len(TASK_CLASSES["multiclass"]) + 1
    n_done = 0

    try:
        for images, targets in loader:
            modality = MODALITY_NAMES[int(targets[0]["modality"].item())]
            active_model = models[modality]
            if not separate_models:
                set_active_modality(modality)
            images_dev = normalize(
                [img.to(device, non_blocking=True) for img in images], modality
            )
            outputs = active_model(images_dev)

            for i, (output, target) in enumerate(zip(outputs, targets)):
                sample = samples[int(target["index"].item())]
                scores = output["scores"]

                posterior = np.zeros(n_classes, dtype=np.float32)
                if len(scores):
                    best = int(torch.argmax(scores))
                    posterior[int(output["labels"][best])] = float(scores[best])

                roi = _roi_descriptor(active_model, images_dev[i], output, device)
                per_frame[sample.patient_key][modality].append(
                    np.concatenate([roi, posterior])
                )

            n_done += len(images)
            if progress and n_done % 400 < len(images):
                print(f"    extracted {n_done}/{len(samples)}", flush=True)
    finally:
        if not separate_models:
            set_active_modality(None)

    by_patient: dict[str, PatientFeatures] = {}
    meta = {s.patient_key: s for s in samples}
    for key, frames in per_frame.items():
        by_patient[key] = PatientFeatures(
            patient_key=key,
            subtype=meta[key].subtype,
            center=meta[key].center,
            frames={m: np.stack(v).astype(np.float32) for m, v in frames.items()},
        )
    return by_patient


@torch.no_grad()
def _roi_descriptor(model, image: torch.Tensor, output: dict, device) -> np.ndarray:
    """ROI features of the top-scoring detection for one image.

    Re-runs the backbone and box head on a single image and a single proposal. That
    is more compute than reusing the batch's pooled features, but it is
    unambiguous — the batch tensor mixes every image's proposals together with no
    index back to the source image.
    """
    if len(output["scores"]) == 0:
        dim = model.roi_heads.box_predictor.cls_score.in_features
        return np.zeros(dim, dtype=np.float32)

    best = int(torch.argmax(output["scores"]))
    box = output["boxes"][best:best + 1].to(device)

    features = model.backbone(image.unsqueeze(0))
    pooled = model.roi_heads.box_roi_pool(
        features, [box], [tuple(image.shape[-2:])]
    )
    descriptor = model.roi_heads.box_head(pooled)
    return descriptor.squeeze(0).float().cpu().numpy()


def save_features(path: Path, features: dict[str, PatientFeatures]) -> None:
    """Cache to a single npz. Extraction is the expensive part; the head trains in
    seconds, so every ablation reuses one extraction pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    meta: list[str] = []
    for key, pf in sorted(features.items()):
        for modality, arr in pf.frames.items():
            payload[f"{key}|{modality}"] = arr
        meta.append(f"{key}\t{pf.subtype}\t{pf.center}")
    payload["__meta__"] = np.array(meta)
    np.savez_compressed(path, **payload)


def load_features(path: Path) -> dict[str, PatientFeatures]:
    blob = np.load(path, allow_pickle=False)
    meta = {}
    for line in blob["__meta__"]:
        key, subtype, center = str(line).split("\t")
        meta[key] = (subtype, center)

    frames: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for name in blob.files:
        if name == "__meta__":
            continue
        key, modality = name.rsplit("|", 1)
        frames[key][modality] = blob[name]

    return {
        key: PatientFeatures(key, meta[key][0], meta[key][1], dict(mods))
        for key, mods in frames.items()
    }


# ---------------------------------------------------------------------------
# The fusion head
# ---------------------------------------------------------------------------
class AttentionPool(nn.Module):
    """Attention-weighted mean over a patient's frames for one modality.

    ``mode="mean"`` takes the plain mean over the real frames instead (the pooling
    ablation, experiment 87). The scoring MLP is still built there, unused, so every
    other parameter of the model initialises exactly as in the attention model of the
    same seed, and checkpoints keep the same keys."""

    MODES = ("attention", "mean")

    def __init__(self, in_dim: int, hidden: int = 128, mode: str = "attention") -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown pooling mode {mode!r}; expected one of {self.MODES}")
        self.mode = mode
        self.score = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``frames`` (B, T, D), ``mask`` (B, T) with 1 for real frames."""
        if self.mode == "mean":
            # a patient with no frames in this modality gets a zero vector, as below
            real = (mask > 0.5).to(frames.dtype).unsqueeze(-1)  # (B, T, 1)
            return (frames * real).sum(dim=1) / real.sum(dim=1).clamp(min=1.0)
        logits = self.score(frames).squeeze(-1)              # (B, T)
        logits = logits.masked_fill(mask < 0.5, float("-inf"))
        # A patient with no frames in this modality has an all-masked row; softmax
        # would produce NaN, so give those a uniform (later zeroed) distribution.
        empty = mask.sum(dim=1, keepdim=True) < 0.5
        logits = torch.where(empty.expand_as(logits), torch.zeros_like(logits), logits)
        weights = torch.softmax(logits, dim=1).unsqueeze(-1)  # (B, T, 1)
        pooled = (frames * weights).sum(dim=1)
        return pooled * (~empty).float()


class GatedFusion(nn.Module):
    """Gated combination of two modality descriptors.

    The gate is computed from both streams and from the availability flags, so the
    model can learn to fall back to WLE when EUS is missing rather than averaging
    against a zero vector.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * dim + 2, dim), nn.ReLU(), nn.Linear(dim, dim), nn.Sigmoid()
        )
        self.project = nn.Linear(2 * dim, dim)

    def forward(self, a: torch.Tensor, b: torch.Tensor,
                avail: torch.Tensor) -> torch.Tensor:
        joined = torch.cat([a, b], dim=1)
        gate = self.gate(torch.cat([joined, avail], dim=1))
        return gate * self.project(joined) + (1 - gate) * a


class SymmetricCrossAttentionFusion(nn.Module):
    """Modality-symmetric alternative to GatedFusion: treats the two pooled
    modality vectors as a 2-token sequence mixed by one shared self-attention
    layer, with a learned 'modality absent' embedding replacing a zero vector
    for missing modalities, so neither modality is a hardcoded fallback
    (contrast GatedFusion's (1-gate)*a, which always falls back to WLE
    specifically since MODALITY_NAMES = ["WLE", "EUS"]).

    Readout is a mean over the two post-attention tokens rather than a
    concatenation in a fixed [a, b] order: mean-pooling makes the module's
    output invariant to which physical modality is passed as ``a`` vs ``b``,
    so swapping WLE and EUS at the call site cannot change which stream is
    structurally favoured -- there simply isn't one.
    """

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        # Stands in for a missing stream's zero vector so "absent" has its own
        # learned identity that attention can key off, rather than being
        # indistinguishable from "a real but near-zero descriptor".
        self.absent_embed = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.absent_embed, std=0.02)
        self.attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, a: torch.Tensor, b: torch.Tensor,
                avail: torch.Tensor) -> torch.Tensor:
        """``a``/``b`` (B, dim) pooled per-modality descriptors (already zeroed
        by ``FusionHead`` when absent); ``avail`` (B, 2), 1 where present, in
        the same order as ``MODALITY_NAMES``.

        The attention/layernorm block runs forced fp32 regardless of any
        surrounding ``torch.amp.autocast`` context: ``nn.MultiheadAttention``'s
        internal softmax can overflow to inf/nan under fp16 once training has
        moved the weights away from their init distribution (observed
        empirically training ``cadsel.joint_fusion_model.JointTwoTowerModel``
        with ``--fusion symmetric`` -- val_loss went NaN from epoch 2 onward).
        ``cadsel.train_fusion``'s own training loop never uses autocast at
        all, so this is a no-op there -- purely a robustness fix for a caller
        that does.
        """
        avail_a, avail_b = avail[:, 0:1], avail[:, 1:2]
        tok_a = a * avail_a + self.absent_embed * (1 - avail_a)
        tok_b = b * avail_b + self.absent_embed * (1 - avail_b)
        tokens = torch.stack([tok_a, tok_b], dim=1)              # (B, 2, dim)

        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = tokens.float()
            attended, _ = self.attn(tokens, tokens, tokens, need_weights=False)
            tokens = self.norm1(tokens + attended)
            tokens = self.norm2(tokens + self.ff(tokens))
            out = self.out_proj(tokens.mean(dim=1))
        return out


class PairLogits(NamedTuple):
    """``FusionHead(pair_views=True)``'s training output: one logit vector per (first-stream frame,
    second-stream frame) pair. ``logits`` (B, Ta, Tb, C); ``valid`` (B, Ta, Tb) bool, the pairs of real
    frames (an absent or dropped stream contributes its one null slot, index 0); ``avail`` (B, 2), each
    stream's availability after modality dropout."""

    logits: torch.Tensor
    valid: torch.Tensor
    avail: torch.Tensor


def pair_log_mean_probs(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B, Ta, Tb, C) pair logits -> (B, C) log of the mean softmax over each patient's valid pairs, so that
    ``softmax`` of the result is that mean exactly (computed with logsumexp, so it stays finite)."""
    logp = F.log_softmax(logits.float(), dim=-1).masked_fill(~valid.unsqueeze(-1), float("-inf"))
    n = valid.flatten(1).sum(1).clamp(min=1).to(logp.dtype)
    return torch.logsumexp(logp.flatten(1, 2), dim=1) - n.log().unsqueeze(1)


def pair_views_loss(out: PairLogits, labels: torch.Tensor, weight: torch.Tensor | None = None,
                    keep: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy averaged over each patient's valid pairs first, then the class-weighted mean over patients,
    the way ``F.cross_entropy(weight=...)`` weights patients: each patient's pairs carry total weight
    ``w_y / sum(w)`` whatever their number. (Counting pairs as examples would give a patient with EUS 4 times the
    weight of a WLE-only one, and EUS availability is linked to the label.) ``keep`` (B, Ta, Tb) bool restricts
    the pairs further (experiment 114's one-to-one matching)."""
    B, Ta, Tb, C = out.logits.shape
    valid = out.valid if keep is None else out.valid & keep
    target = labels[:, None, None].expand(B, Ta, Tb).reshape(-1)
    ce = F.cross_entropy(out.logits.float().reshape(-1, C), target, reduction="none").reshape(B, Ta, Tb)
    return patient_mean_loss(ce, valid, labels, weight)


def patient_mean_loss(ce: torch.Tensor, valid: torch.Tensor, labels: torch.Tensor,
                      weight: torch.Tensor | None = None) -> torch.Tensor:
    """(B, ...) per-view losses -> the mean over each patient's valid views, then the class-weighted mean over
    patients (``sum_b w_{y_b} l_b / sum_b w_{y_b}``)."""
    per_patient = ce.masked_fill(~valid, 0.0).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp(min=1)
    w = torch.ones_like(per_patient) if weight is None else weight[labels].to(per_patient.dtype)
    return (w * per_patient).sum() / w.sum()


class FusionHead(nn.Module):
    """Two-stream patient-level classifier.

    ``modality_dropout`` randomly zeroes a stream during training. Availability
    is decided for both streams together, so a patient always keeps at least
    one stream: a patient with one modality keeps it, and when both draws fire
    for a paired patient one stream survives at random.

    ``modalities`` names the streams, first = the one GatedFusion falls back
    to. With a single modality there is nothing to fuse: the pooled, encoded
    stream goes straight to the classifier (the single-backbone model, kept on
    the same code path so its protocol matches the two-tower runs).

    ``aux_heads`` adds one linear classifier per modality on that stream's
    encoded descriptor (``forward(..., return_aux=True)`` returns their
    logits). Trained with the main loss they are auxiliary unimodal losses;
    with ``aux_detach`` they only read the stream, as the per-modality
    confidence probes OGM-GE needs.

    ``in_dim`` is one feature size for every stream, or ``{modality: size}``
    when the towers differ (e.g. a DINOv3 WLE tower and a ViT-B EUS tower).

    ``pool`` is each stream's pooling over its frames: ``"attention"`` (the
    default) or ``"mean"`` (see ``AttentionPool``).

    ``pair_views`` (experiment 114, gated fusion of two streams only) skips the
    pooling: every frame is encoded on its own, and every valid (frame of stream
    1, frame of stream 2) pair is fused and classified. A stream that is absent,
    or dropped by modality dropout (still drawn once per patient), is one zero
    null slot, so a WLE-only patient has one view per WLE frame. Training
    returns ``PairLogits`` (loss: ``pair_views_loss``); evaluation returns the
    log of the mean softmax over the valid pairs, so ``softmax``/``argmax``
    downstream need no change. The attention pools are still built, unused, so
    initialisation and checkpoint keys match the pooled model of the same seed.
    """

    def __init__(
        self,
        in_dim: int | Mapping[str, int],
        n_classes: int,
        hidden: int = 256,
        modality_dropout: float = 0.3,
        dropout: float = 0.3,
        fusion: str = "gated",
        modalities: Sequence[str] = tuple(MODALITY_NAMES),
        aux_heads: bool = False,
        aux_detach: bool = False,
        align_dim: int = 0,
        film: bool = False,
        pool: str = "attention",
        pair_views: bool = False,
    ) -> None:
        super().__init__()
        if len(modalities) not in (1, 2):
            raise ValueError(f"FusionHead takes one or two modalities, got {list(modalities)}")
        if pool != "attention" and fusion == "xattn":
            raise ValueError("fusion 'xattn' pools its attended tokens with attention; it takes no pool option")
        if pair_views and (len(modalities) != 2 or fusion != "gated" or pool != "attention" or film
                           or aux_heads or align_dim):
            raise ValueError("pair_views needs two modalities, fusion 'gated' and the default pools, and takes no "
                             "FiLM, auxiliary heads or alignment")
        self.pair_views = pair_views
        self.modalities = list(modalities)
        self.modality_dropout = modality_dropout
        dims = {m: in_dim[m] if isinstance(in_dim, Mapping) else in_dim for m in self.modalities}
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(dims[m], hidden), nn.ReLU(), nn.Dropout(dropout))
            for m in self.modalities
        })
        self.pools = nn.ModuleDict({m: AttentionPool(dims[m], mode=pool) for m in self.modalities})
        if len(self.modalities) == 1:
            self.fuse = None
        elif fusion == "gated":
            self.fuse = GatedFusion(hidden)
        elif fusion == "symmetric":
            self.fuse = SymmetricCrossAttentionFusion(hidden)
        elif fusion == "xattn":
            # frame-level cross-attention (fusion_ops.FrameCrossAttention), its own
            # pooling over the attended tokens, then the gated fusion
            self.fuse = GatedFusion(hidden)
        elif fusion in fusion_ops.FUSIONS:
            self.fuse = fusion_ops.make_fusion(fusion, hidden)
        else:
            raise ValueError(f"unknown fusion type {fusion!r}; expected 'gated', 'symmetric', 'xattn' "
                             f"or one of {fusion_ops.FUSIONS}")
        self.xattn = None
        if fusion == "xattn" and self.fuse is not None:
            if film or aux_heads or align_dim:
                raise ValueError("fusion 'xattn' takes no FiLM, auxiliary heads or alignment")
            self.xattn = fusion_ops.FrameCrossAttention(dims, hidden, self.modalities)
            self.xpools = nn.ModuleDict({m: AttentionPool(hidden) for m in self.modalities})
        if film and self.fuse is None:
            raise ValueError("FiLM conditioning needs two modalities")
        # frame-level cross-modal conditioning before pooling (cadsel.fusion_ops.BiFiLM)
        self.film = fusion_ops.BiFiLM(dims, hidden, self.modalities) if film else None
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
        if aux_heads and self.fuse is None:
            raise ValueError("auxiliary heads need two modalities")
        self.aux_detach = aux_detach
        self.aux = (nn.ModuleDict({m: nn.Linear(hidden, n_classes) for m in self.modalities})
                    if aux_heads else None)
        if align_dim and self.fuse is None:
            raise ValueError("cross-modal alignment needs two modalities")
        # projections for a cross-modal contrastive loss on each stream's descriptor
        self.align = (nn.ModuleDict({m: nn.Linear(hidden, align_dim) for m in self.modalities})
                      if align_dim else None)

    def _drop_streams(self, present: dict) -> dict:
        """Zero whole streams at random, leaving every patient at least one."""
        a, b = self.modalities
        paired = (present[a] * present[b]) > 0.5
        drop_a = torch.rand_like(present[a]) < self.modality_dropout
        drop_b = torch.rand_like(present[b]) < self.modality_dropout
        both, keep_a = drop_a & drop_b, torch.rand_like(present[a]) < 0.5
        drop_a, drop_b = drop_a & ~(both & keep_a), drop_b & ~(both & ~keep_a)
        return {a: present[a] * (~(drop_a & paired)).float(),
                b: present[b] * (~(drop_b & paired)).float()}

    def forward(self, batch: dict, return_aux: bool = False, return_embed: bool = False):
        """``return_aux``: also the per-stream auxiliary logits and availability.
        ``return_embed``: also each stream's L2-normalised alignment embedding,
        computed before modality dropout, and which patients have both streams."""
        pooled = {}
        if self.fuse is None:
            m = self.modalities[0]
            return self.classifier(self.encoders[m](self.pools[m](batch[m], batch[f"{m}_mask"])))
        avail = {m: (batch[f"{m}_mask"].sum(dim=1) > 0.5).float() for m in self.modalities}
        has_both = (avail[self.modalities[0]] * avail[self.modalities[1]]) > 0.5
        if self.training and self.modality_dropout > 0:
            avail = self._drop_streams(avail)
        if self.pair_views:
            if return_aux or return_embed:
                raise ValueError("pair_views returns pair logits only")
            return self._pair_forward(batch, avail)
        full = {}
        if self.xattn is not None:
            masks = {m: batch[f"{m}_mask"] for m in self.modalities}
            tokens = self.xattn({m: batch[m] for m in self.modalities}, masks, avail)
            for modality in self.modalities:
                pooled[modality] = self.xpools[modality](tokens[modality], masks[modality]) * \
                    avail[modality].unsqueeze(1)
        for modality in ([] if self.xattn is not None else self.modalities):
            present = avail[modality]
            # pooled over the stream's own frames; a dropped stream is zeroed after,
            # so the fused input is as before and the alignment sees the undropped stream
            full[modality] = self.encoders[modality](
                self.pools[modality](batch[modality], batch[f"{modality}_mask"]))
            pooled[modality] = full[modality] * present.unsqueeze(1)
        if self.film is not None:
            # each stream's frames conditioned on the other's unmodulated descriptor,
            # then pooled and encoded again; alignment keeps the unmodulated ones
            masks = {m: batch[f"{m}_mask"] for m in self.modalities}
            frames = self.film({m: batch[m] for m in self.modalities}, masks, full, avail)
            for modality in self.modalities:
                pooled[modality] = self.encoders[modality](
                    self.pools[modality](frames[modality], masks[modality])) * avail[modality].unsqueeze(1)

        a, b = (pooled[m] for m in self.modalities)
        flags = torch.stack([avail[m] for m in self.modalities], dim=1)
        logits = self.classifier(self.fuse(a, b, flags))
        if return_embed:
            emb = {m: F.normalize(self.align[m](full[m]).float(), dim=1) for m in self.modalities}
            return logits, emb, has_both
        if not return_aux:
            return logits
        aux = {m: self.aux[m](pooled[m].detach() if self.aux_detach else pooled[m]) for m in self.modalities}
        return logits, aux, avail

    def _pair_forward(self, batch: dict, avail: dict):
        """Every (stream-1 frame, stream-2 frame) pair through the gated fusion and the classifier."""
        slots = []
        for m in self.modalities:
            present = avail[m] > 0.5                                       # (B,), after modality dropout
            real = (batch[f"{m}_mask"] > 0.5) & present.unsqueeze(1)        # (B, T)
            null = torch.zeros_like(real)
            null[:, 0] = ~present                                           # absent or dropped: one null slot
            # each frame encoded on its own; the null slot and padding are zero, as a pooled absent stream is
            enc = self.encoders[m](batch[m])
            enc = enc * real.unsqueeze(-1).to(enc.dtype)
            slots.append((enc, real | null))
        (a, valid_a), (b, valid_b) = slots
        B, Ta, Tb, H = a.shape[0], a.shape[1], b.shape[1], a.shape[2]
        flags = torch.stack([avail[m] for m in self.modalities], dim=1)    # (B, 2)
        fused = self.fuse(a.unsqueeze(2).expand(B, Ta, Tb, H).reshape(-1, H),
                          b.unsqueeze(1).expand(B, Ta, Tb, H).reshape(-1, H),
                          flags[:, None, None, :].expand(B, Ta, Tb, 2).reshape(-1, 2))
        logits = self.classifier(fused).reshape(B, Ta, Tb, -1)
        valid = valid_a.unsqueeze(2) & valid_b.unsqueeze(1)
        if self.training:
            return PairLogits(logits, valid, flags)
        return pair_log_mean_probs(logits, valid)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
def make_batch(
    patients: Sequence[PatientFeatures],
    task: str,
    device: torch.device,
    max_frames: int = 12,
    use_modalities: Sequence[str] = MODALITY_NAMES,
    rng: np.random.Generator | None = None,
) -> tuple[dict, torch.Tensor]:
    """Pad each patient's frame sets to ``max_frames`` and build the masks.

    ``use_modalities`` drives the unimodal ablations: restricting it to one
    modality gives exactly the WLE-only / EUS-only comparison, through the same
    code path as the fused model.
    """
    classes = patient_classes(task)
    index = {c: i for i, c in enumerate(classes)}
    dim = next(
        arr.shape[1] for p in patients for arr in p.frames.values() if len(arr)
    )

    batch: dict[str, torch.Tensor] = {}
    for modality in MODALITY_NAMES:
        frames = np.zeros((len(patients), max_frames, dim), dtype=np.float32)
        mask = np.zeros((len(patients), max_frames), dtype=np.float32)
        if modality in use_modalities:
            for i, patient in enumerate(patients):
                arr = patient.frames.get(modality)
                if arr is None or not len(arr):
                    continue
                if len(arr) > max_frames:
                    pick = (rng.choice(len(arr), max_frames, replace=False)
                            if rng is not None else np.arange(max_frames))
                    arr = arr[np.sort(pick)]
                frames[i, :len(arr)] = arr
                mask[i, :len(arr)] = 1.0
        batch[modality] = torch.from_numpy(frames).to(device)
        batch[f"{modality}_mask"] = torch.from_numpy(mask).to(device)

    labels = torch.tensor(
        [index[patient_label(p.subtype, task)] for p in patients],
        dtype=torch.long, device=device,
    )
    return batch, labels
