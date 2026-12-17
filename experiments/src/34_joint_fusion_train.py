"""Experiment 34 -- joint end-to-end two-tower WLE+EUS fusion.

Unlike ``cadsel/train_fusion.py`` (trains ``cadsel.fusion.FusionHead`` on
FROZEN, pre-extracted per-modality features -- the backbones never see a
fusion-loss gradient) and ``experiments/src/33_classifier_fusion.py`` (same
frozen-feature pattern, using a DINOv3 classifier checkpoint as the frozen
extractor instead of a detector), this trains two EfficientNet-B0 backbones
(``cadsel.joint_fusion_model.JointTwoTowerModel``) end-to-end together with
the same ``FusionHead``, each modality independently augmented every step
(``cadsel.joint_fusion_data.JointPatientDataset``).

Compute cost forces one deliberate simplification vs. ``train_fusion.py``'s
4-way ``ABLATIONS`` protocol: rather than training 4 separate models per fold
(``wle_only`` / ``eus_only`` / ``fused`` / ``fused_moddrop``, each from
scratch), this trains ONE joint model per fold with modality dropout active
throughout training (matching ``train_fusion.py``'s ``fused_moddrop`` regime,
since that is the setting that lets the 220 WLE-only patients contribute
training signal), then reports ``wle_only``/``eus_only``/``fused`` as three
*masked-inference* views of that single trained model (``model.eval()``
already disables modality dropout, so this is not the same experiment as
``train_fusion.py``'s separately-trained ``fused`` vs. ``fused_moddrop`` rows
-- flagged here rather than silently conflated). Both the "unpaired" (all val
patients) and "paired-only" (patients with both modalities) denominators are
reported for every ablation, mirroring FINDINGS.md's established §5i/§14.4
convention; ``eus_only`` is always restricted to patients who actually have
EUS frames, since a WLE-masked prediction for a WLE-only patient is a
zero-padding artifact, not a real "EUS-only" read (same restriction
``train_fusion.py`` already applies).

``--inner-val-fraction`` > 0 switches to the leak-free nested protocol (same
split as ``38_classifier_fusion_nested.py``): each outer-train fold is split
into *fit* / *select* patients, the model trains on fit, and the best
checkpoint, ``ReduceLROnPlateau`` and early stopping all run on select; the
ablations are then scored on the untouched outer fold. The default (0) keeps
the original protocol, where the scored fold also picks the checkpoint --
an optimistic estimate.

Strategies against the EUS tower being under-trained (two modalities only):
``--aux-weight`` adds a unimodal loss on each tower's descriptor, ``--ogm-alpha``
applies OGM-GE gradient modulation (Peng et al., CVPR 2022), and
``--warm-start`` starts each tower from the single-modality run of the same
backbone, task, seed and fold. ``--input-variant`` trains and tests on
lesion-free (``bg_patch``) or box-only (``boxmap``) frames.

Mixed towers: ``--eus-backbone`` gives the EUS tower its own backbone (e.g. an
ultrasound-pretrained ViT beside a DINOv3 WLE tower); with ``--warm-start``
each tower starts from the single-modality run of its own backbone.
``--frozen-towers`` then keeps both warm-started backbones fixed and trains
only the attention pools, encoders and fusion head.

Cross-modal alignment: ``--align-weight`` adds a symmetric InfoNCE loss that
pulls a patient's WLE and EUS descriptors together (projected to
``ALIGN_DIM``, temperature ``ALIGN_TEMP``), against the other patients in the
batch plus a queue of the last ``ALIGN_QUEUE`` descriptors of each stream.
Only patients with both streams take part; it is computed before modality
dropout.

Pooling ablation (experiment 87, Claude 2026-12-06): ``--pool mean`` replaces
each stream's attention pooling over frames with a plain mean over its real
frames (run tag ``__poolmean``). With ``--warm-start`` the towers then come from
the ``__poolmean`` single-modality runs.

Frame views (experiment 114, Claude 2026-12-17; all off by default, training only):
``--resample-frames`` (tag ``__rsf``) redraws each training patient's frames on every
access instead of the fixed per-patient draw (distinct frames, then repeats);
``--geo-aug`` (tag ``__geo``) rotates WLE crops by a random multiple of 90 degrees and
flips EUS crops vertically with p 0.5 (``cadsel.joint_fusion_data``); ``--pair-views``
(tag ``__p16``) fuses and classifies every WLE x EUS frame pair instead of pooling
each stream first, with the cross-entropy averaged over a patient's pairs before the
class-weighted mean over patients, and the softmax averaged over pairs at evaluation
(``cadsel.fusion.FusionHead``). With ``--warm-start`` these runs start from the plain
single-modality runs. ``--warm-start-dir`` names where those are (default
``--output-dir``); ``--warm-start-from MODALITY=hf://REPO/FOLDER`` reads one modality's
run (``run.json``, ``fold<k>_best.pt``) from a Hugging Face folder into memory instead.

    python -m experiments.src.34_joint_fusion_train --task subtype --seed 42
    python -m experiments.src.34_joint_fusion_train --task binary --backbone resnet50 \\
        --freeze none --lesion-crop --epochs 100 --early-stop-patience 20 --inner-val-fraction 0.2
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadsel.config import MODALITY_NAMES, PROJECT_ROOT
from cadsel.data import patient_level_folds
from cadsel.external_datasets import SPECS, get_spec, modality_views as ablation_views
from cadsel.fusion import pair_views_loss
from cadsel.joint_fusion_data import JointPatientDataset, joint_collate
from cadsel.fusion_ops import FUSIONS
from cadsel.joint_fusion_model import (TOWERS, JointTwoTowerModel, hierarchical_balanced_softmax_loss,
                                       model_normalizers)
from cadsel.offline_augmentation import INNER_FRACTION, N_FOLDS, SEEDS, OfflineAugmentation, fit_select_split
from cadsel.train_fusion import score
from finetune_classifier import compute_classification_class_weights
from probes import balanced_accuracy

OUT_DEFAULT = PROJECT_ROOT / "experiments" / "results" / "joint_fusion_runs"
ABLATION_MODALITIES = {"wle_only": ["WLE"], "eus_only": ["EUS"], "fused": MODALITY_NAMES}
OGM_LAST_EPOCH = 50   # OGM-GE's default modulation window: epochs 0-50


def keep_modalities(samples, modalities: list[str]) -> list:
    return [s for s in samples if s.modality in modalities]


def _normalize_frames(images: dict, normalizers: dict, device: torch.device) -> dict:
    """``images[m]``: (B, T, C, H, W) uint8 -> (B, T, C, H, W) normalised float."""
    out = {}
    for m in images:
        x = images[m].to(device, non_blocking=True)
        B, T, C, H, W = x.shape
        flat = normalizers[m](x.reshape(B * T, C, H, W).float())
        out[m] = flat.reshape(B, T, C, H, W)
    return out


ALIGN_DIM, ALIGN_TEMP, ALIGN_QUEUE = 128, 0.1, 64


class AlignQueue:
    """The last ``size`` detached embeddings of each stream, as extra negatives."""

    def __init__(self, mods: list[str], size: int = ALIGN_QUEUE) -> None:
        self.size, self.items = size, {m: None for m in mods}

    def get(self, m: str, like: torch.Tensor) -> torch.Tensor:
        q = self.items[m]
        return like.new_zeros(0, like.shape[1]) if q is None else q

    def push(self, emb: dict) -> None:
        for m, e in emb.items():
            q = e.detach() if self.items[m] is None else torch.cat([e.detach(), self.items[m]])
            self.items[m] = q[: self.size]


def align_loss(emb: dict, both: torch.Tensor, queue: AlignQueue, mods: list[str]) -> torch.Tensor:
    """Symmetric InfoNCE between the two streams of the patients that have both:
    a patient's other stream is the positive; the other patients in the batch
    and the queue are negatives."""
    a, b = (emb[m][both] for m in mods)
    if len(a) == 0:
        return emb[mods[0]].sum() * 0.0
    target = torch.arange(len(a), device=a.device)
    loss_a = F.cross_entropy(a @ torch.cat([b, queue.get(mods[1], b)]).T / ALIGN_TEMP, target)
    loss_b = F.cross_entropy(b @ torch.cat([a, queue.get(mods[0], a)]).T / ALIGN_TEMP, target)
    queue.push({mods[0]: a, mods[1]: b})
    return (loss_a + loss_b) / 2


def masked_ce(logits, labels, keep, weight):
    """Class-weighted CE averaged over the patients where ``keep`` is 1."""
    ce = F.cross_entropy(logits, labels, weight=weight, reduction="none")
    norm = keep if weight is None else keep * weight[labels]
    return (ce * keep).sum() / norm.sum().clamp(min=1e-6)


def ogm_coefficients(aux: dict, avail: dict, labels, alpha: float, mods: list[str]) -> dict:
    """OGM-GE's gradient coefficients, as in the authors' code: the stream whose
    probe gives the true class more probability is scaled by
    1 - tanh(alpha * ratio), the other keeps 1. Scored on the patients that
    still have both streams after modality dropout."""
    a, b = mods
    both = (avail[a] * avail[b]) > 0.5
    if not both.any():
        return {a: 1.0, b: 1.0}
    score = {m: torch.softmax(aux[m][both].float(), 1).gather(1, labels[both, None]).sum() for m in mods}
    ratio = float(score[a] / score[b].clamp(min=1e-8))
    if ratio > 1:
        return {a: 1 - math.tanh(alpha * ratio), b: 1.0}
    return {a: 1.0, b: 1 - math.tanh(alpha / max(ratio, 1e-8))}


def modulate_gradients(model, coeff: dict, mods: list[str]) -> None:
    """Scale each tower's weight gradients and add OGM-GE's Gaussian noise
    (std = the gradient's own). The authors' code touches conv kernels only;
    here every weight matrix or kernel of the tower (ndim >= 2), so ViT towers
    are modulated too.

    Left alone on a step whose unscaled gradients are not finite: the fp16
    GradScaler skips that step anyway, and noise with a NaN std would raise."""
    grads = {m: [p for p in model.tower_parameters(m) if p.grad is not None and p.grad.ndim >= 2]
             for m in mods}
    if not all(torch.isfinite(p.grad).all() for ps in grads.values() for p in ps):
        return
    for m, ps in grads.items():
        for p in ps:
            p.grad = p.grad * coeff[m] + torch.zeros_like(p.grad).normal_(0, p.grad.std().item() + 1e-8)


HF_PREFIX = "hf://"


def _hf_fs():
    from huggingface_hub import HfFileSystem
    return HfFileSystem()   # token from HF_TOKEN


def single_run_json(args, modality: str, name: str) -> dict | None:
    """The finished single-modality run ``name``'s JSON, from its Hugging Face folder (--warm-start-from) or
    from --warm-start-dir; None if it is not there."""
    if modality in args.warm_hf:
        fs, path = _hf_fs(), f"{args.warm_hf[modality]}/run.json"
        if not fs.exists(path):
            return None
        single = json.loads(fs.read_text(path, encoding="utf-8"))
        if single.get("run_name") != name:
            raise SystemExit(f"--warm-start-from {modality}: {HF_PREFIX}{path} holds {single.get('run_name')}, "
                             f"expected {name}")
        return single
    path = args.warm_start_dir / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def single_run_checkpoint(args, modality: str, fold_idx: int) -> tuple[dict, str]:
    """(checkpoint, where it came from). A Hugging Face checkpoint is streamed into memory, never written to
    disk; a dropped connection is retried."""
    if modality in args.warm_hf:
        path = f"{args.warm_hf[modality]}/fold{fold_idx}_best.pt"
        for attempt in range(5):
            try:
                with _hf_fs().open(path, "rb", block_size=0) as fh:
                    data = fh.read()
                break
            except OSError as exc:
                if attempt == 4:
                    raise SystemExit(f"--warm-start-from {modality}: reading {HF_PREFIX}{path} failed: {exc}")
                print(f"    {HF_PREFIX}{path}: {exc}; retry {attempt + 1}", flush=True)
                time.sleep(30)
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False), HF_PREFIX + path
    path = args.warm_start_dir / args.single_runs[modality] / f"fold{fold_idx}_best.pt"
    if not path.exists():
        raise SystemExit(f"--warm-start: {path} missing")
    return torch.load(path, map_location="cpu", weights_only=False), str(path)


def warm_start(model, args, fold_idx: int) -> None:
    """Load each tower (backbone, attention pool, encoder) from the single-
    modality run of the same backbone, task, seed and fold. Those runs use
    the same outer and inner splits, so no select or test patient leaks in."""
    for m in args.mods:
        ck, path = single_run_checkpoint(args, m, fold_idx)
        state = ck["model_state_dict"]
        del ck
        prefixes = (f"backbones.{m}.", f"head.pools.{m}.", f"head.encoders.{m}.")
        part = {k: v for k, v in state.items() if k.startswith(prefixes)}
        unexpected = model.load_state_dict(part, strict=False).unexpected_keys
        missing = [k for k in model.state_dict() if k.startswith(prefixes) and k not in part]
        if not part or unexpected or missing:
            raise SystemExit(f"--warm-start: {path} does not match this model "
                             f"(unexpected {unexpected[:3]}, missing {missing[:3]})")
        source = f" via {path}" if path.startswith(HF_PREFIX) else ""
        print(f"    fold {fold_idx}: {m} tower from {args.single_runs[m]}{source} ({len(part)} tensors)", flush=True)


class WeightEMA:
    """--ema DECAY (weight-editing lead 4, Claude 2026-12-07): an exponential moving average of the
    trainable weights, ema = DECAY * ema + (1 - DECAY) * weight after every optimizer step, starting
    from the weights before the first step (the warm start, if any). Every select-split evaluation runs
    on the averaged weights, so they pick the best epoch, drive the LR plateau schedule and early
    stopping, and are what fold<k>_best.pt holds; training itself continues on the live weights.
    Float buffers (BatchNorm running statistics in CNN towers) are averaged too; integer buffers
    follow the live model. The trainable set is fixed when the average is created, before --lp-epochs
    freezes the backbones for the head-only epochs."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        live = model.state_dict(keep_vars=True)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        buffers = {n for n, _ in model.named_buffers()}
        self.live = {n: t for n, t in live.items()
                     if n in trainable or (n in buffers and t.is_floating_point())}
        self.shadow = {n: t.detach().clone() for n, t in self.live.items()}
        self.backup = None

    @torch.no_grad()
    def update(self) -> None:
        for n, t in self.live.items():
            self.shadow[n].lerp_(t.detach(), 1.0 - self.decay)

    @torch.no_grad()
    def apply(self) -> None:
        """Put the averaged weights into the model (keeping the live ones for restore)."""
        self.backup = {n: t.detach().clone() for n, t in self.live.items()}
        for n, t in self.live.items():
            t.data.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self) -> None:
        for n, t in self.live.items():
            t.data.copy_(self.backup[n])
        self.backup = None

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        if state["decay"] != self.decay or state["shadow"].keys() != self.shadow.keys():
            raise SystemExit("--ema: the resume state was written with another decay or trainable set")
        for n, t in state["shadow"].items():
            self.shadow[n].copy_(t)


def run_fold(train_samples, val_samples, args, task: str, classes: list[str],
             device: torch.device, fold_idx: int, ckpt_dir: Path | None) -> dict:
    n_classes = len(classes)
    spec, mods = args.spec, args.mods
    # Outer-fold patients are the test set either way; under the nested
    # protocol, selection moves to a select split carved out of train.
    test_samples = val_samples
    if args.inner_val_fraction > 0:
        train_samples, val_samples = fit_select_split(
            train_samples, test_samples, seed=args.seed, fold=fold_idx,
            fraction=args.inner_val_fraction, strata_key=spec.strata_key,
        )
    offline_variants = None
    if args.offline_cache is not None:
        offline_variants = args.offline_cache.for_fold(fold_idx, train_samples, val_samples, test_samples, mods)
    # Splits are made on every modality, then reduced to this run's, so a
    # single-modality run scores exactly the patients of the full run's folds.
    same_split = test_samples is val_samples
    train_samples, test_samples = keep_modalities(train_samples, mods), keep_modalities(test_samples, mods)
    val_samples = test_samples if same_split else keep_modalities(val_samples, mods)
    data_kw = dict(modalities=mods, classes=classes, label_of=spec.label_of)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # --resample-frames / --geo-aug are training-only: select and test keep the fixed draw and plain resize
    frame_kw = {k: True for k, on in (("resample_frames", args.resample_frames), ("geo_aug", args.geo_aug)) if on}
    train_ds = JointPatientDataset(train_samples, task, img_size=args.img_size,
                                    max_frames=args.max_frames, train=True, seed=args.seed,
                                    lesion_crop=args.lesion_crop, bg_remove_prob=args.bg_remove_prob,
                                    input_variant=args.input_variant, offline_variants=offline_variants,
                                    **frame_kw, **data_kw)
    val_ds = JointPatientDataset(val_samples, task, img_size=args.img_size,
                                  max_frames=args.max_frames, train=False, seed=args.seed,
                                  lesion_crop=args.lesion_crop, bg_remove_prob=args.bg_remove_prob,
                                    input_variant=args.input_variant, **data_kw)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=joint_collate,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=joint_collate,
        num_workers=min(2, args.num_workers), pin_memory=device.type == "cuda",
    )
    if test_samples is val_samples:
        test_ds, test_loader = val_ds, val_loader
    else:
        test_ds = JointPatientDataset(test_samples, task, img_size=args.img_size,
                                       max_frames=args.max_frames, train=False, seed=args.seed,
                                       lesion_crop=args.lesion_crop, bg_remove_prob=args.bg_remove_prob,
                                       input_variant=args.input_variant, **data_kw)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=joint_collate,
            num_workers=min(2, args.num_workers), pin_memory=device.type == "cuda",
        )

    model = JointTwoTowerModel(
        n_classes, backbone=args.backbone, freeze=args.freeze, fusion=args.fusion,
        modality_dropout=args.modality_dropout, dropout=args.dropout,
        unfreeze_last_n=args.unfreeze_last_n, modalities=mods,
        aux_heads=args.aux_weight > 0 or args.ogm_alpha > 0, aux_detach=args.ogm_alpha > 0,
        tower_backbones=args.tower_backbones, align_dim=ALIGN_DIM if args.align_weight > 0 else 0,
        film=args.film, hierarchical=args.loss == "hier_balanced_softmax", pool=args.pool,
        **({"pair_views": True} if args.pair_views else {}),
    ).to(device)
    queue = AlignQueue(mods) if args.align_weight > 0 else None
    if args.frozen_towers:
        # before the optimizer is built, so it never holds the backbone weights
        model.backbones.requires_grad_(False)
    use_aux = args.aux_weight > 0 or args.ogm_alpha > 0
    n_params = {"total": sum(p.numel() for p in model.parameters()),
                "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    normalizers = model_normalizers(args.tower_backbones, spec.modality_stats(),
                                    imagenet_for_modality=offline_variants is not None)

    ytr = np.array([
        classes.index(spec.label_of(train_ds.subtype[k], task)) for k in train_ds.patient_keys
    ])
    weight_tensor = None
    if args.loss == "weighted_ce":
        w = compute_classification_class_weights(ytr, n_classes)
        weight_tensor = torch.tensor(w, dtype=torch.float32, device=device)
    log_prior = None
    if args.loss == "balanced_softmax":
        counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
        log_prior = torch.tensor(np.log(np.maximum(counts, 1) / counts.sum()), dtype=torch.float32,
                                 device=device)
    fit_counts = None
    if args.loss == "hier_balanced_softmax":
        fit_counts = torch.tensor(np.bincount(ytr, minlength=n_classes), dtype=torch.float32, device=device)

    if args.backbone_lr is not None and args.backbone_lr != args.lr:
        backbone_params = [p for p in model.backbones.parameters() if p.requires_grad]
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": backbone_params, "lr": args.backbone_lr},
             {"params": head_params, "lr": args.lr}],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr,
            weight_decay=args.weight_decay,
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    # --lp-epochs (LP-FT): the optimizer already holds the trainable backbone weights; they get
    # no gradient during the head-only epochs, so AdamW leaves them (and their state) untouched
    lp_params = [p for p in model.backbones.parameters() if p.requires_grad] if args.lp_epochs else []
    initial_lrs = [g["lr"] for g in optimizer.param_groups]

    best = {"bal": -1.0, "acc": 0.0, "epoch": 0}
    history = []
    start_epoch = 0
    resume_path = (ckpt_dir / f"fold{fold_idx}_resume.pt") if ckpt_dir is not None else None
    rs = None
    if resume_path is not None and resume_path.exists():
        rs = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_checkpoint_state(rs["model_state_dict"])
        optimizer.load_state_dict(rs["optimizer_state_dict"])
        scheduler.load_state_dict(rs["scheduler_state_dict"])
        scaler.load_state_dict(rs["scaler_state_dict"])
        best, history, start_epoch = rs["best"], rs["history"], rs["epoch"]
        print(f"    fold {fold_idx}: resuming from epoch {start_epoch+1}/{args.epochs} "
              f"(best so far: bal={best['bal']:.4f} @ epoch {best['epoch']})", flush=True)
    elif args.warm_start:
        warm_start(model, args, fold_idx)
    ema = WeightEMA(model, args.ema) if args.ema > 0 else None
    if ema is not None and rs is not None:
        ema.load_state_dict(rs["ema_state"])
    if start_epoch < args.lp_epochs:
        for p in lp_params:
            p.requires_grad_(False)

    for epoch in range(start_epoch, args.epochs):
        epoch_t0 = time.time()
        if lp_params and epoch == args.lp_epochs:
            # fine-tuning stage: unfreeze, and restart the learning rate and its plateau schedule
            for p in lp_params:
                p.requires_grad_(True)
            for g, lr0 in zip(optimizer.param_groups, initial_lrs):
                g["lr"] = lr0
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)
            print(f"    fold {fold_idx}: LP-FT unfreezes {sum(p.numel() for p in lp_params):,} backbone "
                  f"weights at epoch {epoch + 1}", flush=True)
        model.train()
        if args.frozen_towers:
            model.backbones.eval()   # fixed towers: no dropout / BatchNorm updates
        train_loss_sum, train_n = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, (images, masks, labels) in enumerate(train_loader):
            images_norm = _normalize_frames(images, normalizers, device)
            masks_dev = {m: masks[m].to(device, non_blocking=True) for m in mods}
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                if args.align_weight > 0:
                    logits, emb, both = model(images_norm, masks_dev, return_embed=True)
                    main_loss = F.cross_entropy(logits, labels, weight=weight_tensor)
                    loss = main_loss + args.align_weight * align_loss(emb, both, queue, mods)
                elif use_aux:
                    logits, aux, avail = model(images_norm, masks_dev, return_aux=True)
                    main_loss = F.cross_entropy(logits, labels, weight=weight_tensor)
                    # OGM-GE's probes read detached streams, so their loss trains only them
                    aux_loss = sum(masked_ce(aux[m].float(), labels, avail[m], weight_tensor) for m in mods)
                    loss = main_loss + (args.aux_weight if args.aux_weight > 0 else 1.0) * aux_loss
                else:
                    logits = model(images_norm, masks_dev)
                    if args.pair_views:
                        # mean over each patient's pairs, then the class-weighted mean over patients
                        loss = main_loss = pair_views_loss(logits, labels, weight_tensor)
                    elif fit_counts is not None:
                        loss = main_loss = hierarchical_balanced_softmax_loss(logits, labels, fit_counts)
                    else:
                        loss = main_loss = F.cross_entropy(logits if log_prior is None else logits + log_prior,
                                                           labels, weight=weight_tensor)
            scaler.scale(loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0 or step + 1 == len(train_loader):
                if args.ogm_alpha > 0 and epoch <= OGM_LAST_EPOCH:
                    scaler.unscale_(optimizer)
                    modulate_gradients(model, ogm_coefficients(aux, avail, labels, args.ogm_alpha, mods), mods)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update()
            train_loss_sum += float(main_loss.item()) * len(labels)
            train_n += len(labels)
        train_loss = train_loss_sum / max(train_n, 1)

        model.eval()
        if ema is not None:
            ema.apply()   # select on the averaged weights; restored after the best checkpoint is saved
        val_loss_sum, val_n = 0.0, 0
        all_probs, all_labels = [], []
        with torch.no_grad():
            for images, masks, labels in val_loader:
                images_norm = _normalize_frames(images, normalizers, device)
                masks_dev = {m: masks[m].to(device, non_blocking=True) for m in mods}
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(images_norm, masks_dev)
                    loss = F.cross_entropy(logits, labels)
                val_loss_sum += float(loss.item()) * len(labels)
                val_n += len(labels)
                all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        val_loss = val_loss_sum / max(val_n, 1)
        probs = np.concatenate(all_probs) if all_probs else np.zeros((0, n_classes))
        yva = np.concatenate(all_labels) if all_labels else np.zeros(0, dtype=np.int64)
        pred = probs.argmax(1) if len(probs) else np.zeros(0, dtype=np.int64)
        acc = float((pred == yva).mean()) if len(pred) else 0.0
        bal = balanced_accuracy(yva, pred, n_classes)
        scheduler.step(bal)
        lr = optimizer.param_groups[-1]["lr"]   # head LR; also last group in the single-group case
        backbone_lr = optimizer.param_groups[0]["lr"]

        improved = bal > best["bal"]
        if improved:
            best = {"bal": bal, "acc": acc, "epoch": epoch + 1}
            if ckpt_dir is not None:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state_dict": model.checkpoint_state(), "task": task,
                    "backbone": args.backbone, "unfreeze_last_n": args.unfreeze_last_n,
                    "freeze": args.freeze, "fusion": args.fusion,
                    "modality_dropout": args.modality_dropout, "img_size": args.img_size,
                    "max_frames": args.max_frames, "fold": fold_idx, "bal": bal,
                    "inner_val_fraction": args.inner_val_fraction,
                    "lesion_crop": args.lesion_crop, "bg_remove_prob": args.bg_remove_prob,
                    "input_variant": args.input_variant, "aux_heads": use_aux, "aux_detach": args.ogm_alpha > 0,
                    "dataset": spec.name, "modalities": mods,
                    "tower_backbones": args.tower_backbones, "frozen_towers": args.frozen_towers,
                    "align_dim": ALIGN_DIM if args.align_weight > 0 else 0, "film": args.film,
                    "hierarchical": args.loss == "hier_balanced_softmax", "pool": args.pool,
                    "ema": args.ema, "resample_frames": args.resample_frames, "geo_aug": args.geo_aug,
                    "pair_views": args.pair_views,
                }, ckpt_dir / f"fold{fold_idx}_best.pt")
        if ema is not None:
            ema.restore()
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                         "lr": lr, "backbone_lr": backbone_lr, "acc": acc, "bal": bal})
        marker = " *" if improved else ""
        print(f"    fold {fold_idx} epoch {epoch+1:3d}/{args.epochs}  "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  lr={lr:.2e}  bb_lr={backbone_lr:.2e}  "
              f"acc={acc:.4f}  bal={bal:.4f}  ({time.time()-epoch_t0:.0f}s){marker}", flush=True)

        if resume_path is not None:
            torch.save({
                "epoch": epoch + 1, "model_state_dict": model.checkpoint_state(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best": best, "history": history,
                **({"ema_state": ema.state_dict()} if ema is not None else {}),
            }, resume_path)

        # with --lp-epochs, patience counts from the start of fine-tuning at the earliest
        if args.early_stop_patience > 0 and (epoch + 1) - max(best["epoch"], args.lp_epochs) >= args.early_stop_patience:
            break

    # Fold finished cleanly (full budget or early stop, not a crash) -- the
    # per-epoch resume state is no longer needed for this fold.
    if resume_path is not None and resume_path.exists():
        resume_path.unlink()

    # Reload the best checkpoint for the masked-inference ablation pass -- the
    # in-memory `model` is whatever epoch the loop last left it at, not
    # necessarily the best one.
    if ckpt_dir is not None:
        ck = torch.load(ckpt_dir / f"fold{fold_idx}_best.pt", map_location=device, weights_only=False)
        model.load_checkpoint_state(ck["model_state_dict"])
    model.eval()
    peak_mem_gb = (round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                   if device.type == "cuda" else None)

    views = ablation_views(mods)
    per_patient = []
    with torch.no_grad():
        for images, masks, labels in test_loader:
            images_norm = _normalize_frames(images, normalizers, device)
            present = {m: (masks[m].sum(dim=1) > 0.5) for m in mods}
            paired = torch.stack(list(present.values())).all(dim=0)
            for name, use_modalities in views.items():
                masks_dev = {
                    m: (masks[m].to(device) if m in use_modalities
                        else torch.zeros_like(masks[m]).to(device))
                    for m in mods
                }
                logits = model(images_norm, masks_dev)
                pred_b = torch.softmax(logits.float(), dim=1).argmax(1).cpu().numpy()
                for i in range(len(labels)):
                    per_patient.append({
                        "ablation": name, "y_true": int(labels[i]), "y_pred": int(pred_b[i]),
                        "paired": bool(paired[i]),
                        "has_input": bool(all(present[m][i] for m in use_modalities)),
                    })

    def _agg(ablation: str, restrict_paired: bool):
        # a single-modality view is only scored where that modality exists
        # (CAD-SEL: EUS-only on the patients with EUS)
        sel = [r for r in per_patient if r["ablation"] == ablation
               and (not restrict_paired or r["paired"])
               and (ablation == "fused" or r["has_input"])]
        if not sel:
            return None
        pred_arr = np.array([r["y_pred"] for r in sel])
        truth_arr = np.array([r["y_true"] for r in sel])
        return {**score(pred_arr, truth_arr, n_classes), "n": len(sel)}

    ablation_results = {
        ablation: {"unpaired": _agg(ablation, False), "paired_only": _agg(ablation, True)}
        for ablation in views
    }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "fold": fold_idx, "n_train": len(train_ds.patient_keys), "n_val": len(val_ds), "n_test": len(test_ds),
        **({"n_train_examples": len(train_ds)} if offline_variants is not None else {}),
        "best": best, "history": history, "ablations": ablation_results,
        "n_params": n_params, "peak_mem_gb": peak_mem_gb,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="subtype",
                   help="a task of --dataset (cadsel: binary/subtype; limuc: mayo/remission; ...)")
    p.add_argument("--dataset", choices=sorted(SPECS), default="cadsel",
                   help="dataset spec from cadsel.external_datasets (default: CAD-SEL)")
    p.add_argument("--modalities", default=None,
                   help="comma-separated subset of the dataset's modalities, e.g. WLE for a CAD-SEL "
                        "single-backbone run; folds are still built on all of them")
    p.add_argument("--freeze", choices=["none", "partial", "lora"], default="partial")
    p.add_argument("--fusion", choices=["gated", "symmetric", "xattn", *FUSIONS], default="gated",
                   help="two-stream fusion operator (cadsel.fusion_ops: concat, mlb, mfb, mfb_res; "
                        "xattn: frame-level cross-attention, then the gated fusion)")
    p.add_argument("--film", action="store_true",
                   help="two-tower only: bidirectional FiLM, each stream's per-frame features scaled and "
                        "shifted from the other stream's descriptor before pooling (cadsel.fusion_ops.BiFiLM)")
    p.add_argument("--modality-dropout", type=float, default=0.3)
    p.add_argument("--loss", choices=["ce", "weighted_ce", "balanced_softmax", "hier_balanced_softmax"],
                   default="weighted_ce",
                   help="balanced_softmax: unweighted CE on logits + log(train prior), raw logits at test "
                        "(run tag __bsm). hier_balanced_softmax (CAD-SEL subtype): 7-logit head, balanced "
                        "softmax on NET vs other, NET grade and other subtype; at eval the 5 combined "
                        "log-probabilities (run tag __hierbsm; experiment 64's loss, fine-tuned)")
    p.add_argument("--pool", choices=["attention", "mean"], default="attention",
                   help="each stream's pooling over its frames: attention (default) or a plain mean over the "
                        "real frames (run tag __poolmean; experiment 87's ablation)")
    p.add_argument("--resample-frames", action="store_true",
                   help="training only: redraw each patient's frames on every access from torch's RNG, distinct "
                        "frames first, repeats only to fill --max-frames (run tag __rsf; experiment 114). Default: "
                        "the same per-patient draw every epoch; select and test always keep it")
    p.add_argument("--geo-aug", action="store_true",
                   help="CAD-SEL, training only: after the lesion crop and before the standard transforms, rotate each "
                        "WLE frame by a random multiple of 90 degrees and flip each EUS frame vertically with p 0.5, "
                        "per frame (run tag __geo; experiment 114)")
    p.add_argument("--pair-views", action="store_true",
                   help="two-tower, gated fusion, plain loss only: no pooling over frames; every WLE x EUS frame pair "
                        "is fused and classified, the loss averaged over each patient's pairs before the class-"
                        "weighted mean over patients, the softmax averaged over pairs at evaluation (run tag __p16; "
                        "experiment 114)")
    p.add_argument("--ema", type=float, default=0.0, metavar="DECAY",
                   help="select, early-stop and checkpoint on an exponential moving average of the trainable "
                        "weights with this per-step decay, e.g. 0.99 (run tag __ema<DECAY>; weight-editing lead 4). "
                        "Default 0: off")
    p.add_argument("--max-frames", type=int, default=4)
    p.add_argument("--lesion-crop", action="store_true",
                    help="crop each frame to its lesion box + 10%% context padding before "
                         "the standard augmentation pipeline, instead of feeding the whole "
                         "frame -- global average pooling over the whole frame otherwise "
                         "mostly encodes context (cadsel/fusion.py's own rationale for using "
                         "ROI features instead, in the original detector-based fusion)")
    p.add_argument("--bg-remove-prob", type=float, default=0.0,
                    help="stochastic train-time augmentation (mutually exclusive with "
                         "--lesion-crop): with this probability per frame, erase everything "
                         "outside the lesion box (filled with the frame's own mean colour) "
                         "before the standard augmentation pipeline, forcing that frame to "
                         "be classified without background signal -- directly targets "
                         "Experiment 3's finding that labels are 68-95%% recoverable from "
                         "lesion-free crops alone. Default 0.0 (off).")
    p.add_argument("--input-variant", choices=["bg_patch", "boxmap"], default=None,
                    help="train and test on lesion-free frames: the largest strip no box touches "
                         "(bg_patch) or the boxes drawn white on black (boxmap). Excludes --lesion-crop")
    p.add_argument("--aux-weight", type=float, default=0.0,
                    help="two-tower only: add this weight times a unimodal CE on each tower's descriptor")
    p.add_argument("--ogm-alpha", type=float, default=0.0,
                    help="two-tower only: OGM-GE gradient modulation with this alpha (epochs 0-50)")
    p.add_argument("--warm-start", action="store_true",
                    help="two-tower only: start each tower from the finished single-modality run "
                         "(__mod-<M>) of the same backbone, task, seed and fold in --warm-start-dir")
    p.add_argument("--warm-start-dir", type=Path, default=None,
                    help="with --warm-start: the folder holding the single-modality runs (default: --output-dir)")
    p.add_argument("--warm-start-from", action="append", default=[], metavar="MODALITY=hf://REPO/FOLDER",
                    help="with --warm-start: read this modality's single-modality run from a Hugging Face folder "
                         "holding run.json and fold<k>_best.pt, streamed into memory (never written to disk); "
                         "{task} and {seed} are filled in, e.g. "
                         "WLE=hf://RohanRamesh/cadsel-twotower/gutcore_wle/{task}/seed{seed}. run.json's run_name "
                         "must be the expected single-modality run. Repeatable, one per modality")
    p.add_argument("--align-weight", type=float, default=0.0,
                    help="two-tower only: weight of a cross-modal InfoNCE loss pulling each patient's "
                         "WLE and EUS descriptors together")
    p.add_argument("--frozen-towers", action="store_true",
                    help="with --warm-start: keep both warm-started backbones fixed; train only the "
                         "attention pools, encoders and fusion head")
    p.add_argument("--lp-epochs", type=int, default=0,
                    help="LP-FT (Kumar et al. 2022): train only the head (pools, encoders, fusion) on "
                         "frozen towers for this many epochs, then unfreeze the --freeze partial/lora "
                         "weights and restart the learning rate schedule (tag __lpft<N>)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--offline-augmentation", type=Path, metavar="CACHE",
                   help="cache built by 53_two_tower_offline_augment for nested CAD-SEL CV")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4,
                    help="AdamW weight decay (default: every prior confirmed result "
                         "in this project used 1e-4)")
    p.add_argument("--dropout", type=float, default=0.3,
                    help="FusionHead encoder/classifier dropout (default: 0.3, the "
                         "value every prior confirmed result used)")
    p.add_argument("--backbone-lr", type=float, default=None,
                    help="discriminative LR for the two backbone towers, separate from "
                         "--lr (used for the FusionHead) -- e.g. 1e-5 while the head trains "
                         "at 1e-4. Default None means one shared LR for everything (the "
                         "original behaviour).")
    p.add_argument("--batch-size", type=int, default=8, help="patients per batch")
    p.add_argument("--grad-accum", type=int, default=1,
                    help="optimizer step every N batches (e.g. --batch-size 4 --grad-accum 2 "
                         "keeps an effective 8 patients when a large tower doesn't fit)")
    p.add_argument("--backbone", choices=sorted(TOWERS), default="efficientnet_b0",
                    help="tower backbone, same for both modalities (see cadsel.joint_fusion_model.TOWERS)")
    p.add_argument("--eus-backbone", choices=sorted(TOWERS), default=None,
                    help="two-tower only: a different backbone for the EUS tower (--backbone is then "
                         "the WLE tower's)")
    p.add_argument("--unfreeze-last-n", type=int, default=4,
                    help="ViT towers with --freeze partial: trainable transformer blocks from the end")
    p.add_argument("--inner-val-fraction", type=float, default=None,
                    help="required. > 0 (0.2 for every reported result): leak-free nested protocol -- this "
                         "share of each outer-train fold becomes the select set (checkpoint, LR plateau, early "
                         "stop) and the outer fold is only ever scored. 0: the original protocol, where the "
                         "scored fold also picks the checkpoint; only to reproduce legacy runs. No default, so "
                         "the legacy protocol is never used by omission (leakage audit, 2026-12-04).")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=None, help="stop after this many folds (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--paired-only", action="store_true",
                    help="restrict to the 421 patients that have both modalities")
    p.add_argument("--external-test-centres", default=None,
                    help="comma-separated centres (e.g. Center-2,Center-3,Center-4,Center-5,Center-6) held "
                         "out as one external test set; training / selection use only the other "
                         "centres' patients. Replaces the k-fold split.")
    p.add_argument("--early-stop-patience", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--save-checkpoint", action="store_true", default=True)
    p.add_argument("--no-save-checkpoint", dest="save_checkpoint", action="store_false")
    return p


PATIENT_CENTRE_CSV = Path(__file__).resolve().parent.parent / "data" / "patient_centre.csv"


def _centre_tag(centres: str) -> str:
    """'Center-2,Center-3,...,Center-6' -> 'C2-6' (or 'C2.4' when not contiguous)."""
    nums = sorted(int(c.rsplit("-", 1)[1]) for c in centres.split(","))
    contiguous = nums == list(range(nums[0], nums[-1] + 1))
    return f"C{nums[0]}-{nums[-1]}" if contiguous and len(nums) > 1 else "C" + ".".join(map(str, nums))


def patient_centres(samples) -> dict[str, str]:
    """patient_key -> centre. The figshare layout carries the centre in the
    path; the Hugging Face mirror does not ('Full'), so fall back to the
    committed map exported from a figshare-layout manifest."""
    if all(s.center != "Full" for s in samples):
        return {s.patient_key: s.center for s in samples}
    with open(PATIENT_CENTRE_CSV) as fh:
        mapping = dict(row for row in csv.reader(fh) if row[0] != "patient_key")
    missing = {s.patient_key for s in samples} - set(mapping)
    if missing:
        raise SystemExit(f"{len(missing)} patients missing from {PATIENT_CENTRE_CSV}")
    return mapping


def main() -> None:
    args = build_parser().parse_args()
    if args.inner_val_fraction is None:
        raise SystemExit("--inner-val-fraction is required: 0.2 for the nested protocol, 0 only to reproduce "
                         "legacy runs whose scored fold also picked the checkpoint")
    args.spec = get_spec(args.dataset)
    args.mods = (list(args.spec.modalities) if args.modalities is None
                 else [m for m in args.spec.modalities if m in args.modalities.split(",")])
    if not args.mods or (args.modalities and len(args.mods) != len(args.modalities.split(","))):
        raise SystemExit(f"--modalities {args.modalities!r} must name modalities of {args.spec.name}: "
                         f"{list(args.spec.modalities)}")
    if args.freeze == "lora" and (args.backbone, args.mods) not in (("gutcore_vitl14", ["WLE"]),
                                                                    ("usfm_vitb16", ["EUS"])):
        raise SystemExit("--freeze lora needs --backbone gutcore_vitl14 --modalities WLE "
                         "or --backbone usfm_vitb16 --modalities EUS")
    if args.external_test_centres and args.dataset != "cadsel":
        raise SystemExit("--external-test-centres is defined for CAD-SEL's centres only")
    if args.input_variant and (args.lesion_crop or args.bg_remove_prob > 0):
        raise SystemExit("--input-variant replaces the frame; drop --lesion-crop / --bg-remove-prob")
    if (args.aux_weight > 0 or args.ogm_alpha > 0 or args.warm_start) and len(args.mods) != 2:
        raise SystemExit("--aux-weight, --ogm-alpha and --warm-start need two modalities")
    if sum([args.aux_weight > 0, args.ogm_alpha > 0, args.warm_start]) > 1:
        raise SystemExit("--aux-weight, --ogm-alpha and --warm-start are separate strategies; use one")
    if args.ogm_alpha > 0 and args.grad_accum != 1:
        raise SystemExit("--ogm-alpha needs --grad-accum 1")
    # --external-test-centres is allowed: the single-modality runs carry the same __ext- tag, so
    # warm_start loads towers trained on the same training centres, with the same fit/select split
    # (made before the modality filter); no held-out-centre patient reaches them (Claude, 2026-11-29)
    if args.warm_start and (args.paired_only or args.input_variant):
        raise SystemExit("--warm-start needs the single-modality runs' own k-fold splits and inputs")
    if args.align_weight > 0 and (len(args.mods) != 2 or args.aux_weight > 0 or args.ogm_alpha > 0):
        raise SystemExit("--align-weight needs two modalities and no --aux-weight / --ogm-alpha")
    if args.loss in ("balanced_softmax", "hier_balanced_softmax") and (
            args.align_weight > 0 or args.aux_weight > 0 or args.ogm_alpha > 0):
        raise SystemExit(f"--loss {args.loss} is implemented for the plain loss only")
    if args.loss == "hier_balanced_softmax" and (args.dataset != "cadsel" or args.task != "subtype"
                                                 or args.warm_start):
        raise SystemExit("--loss hier_balanced_softmax needs CAD-SEL --task subtype and no --warm-start "
                         "(its 7-logit head differs from the single-modality runs')")
    if args.film and len(args.mods) != 2:
        raise SystemExit("--film conditions one stream on the other; it needs two modalities")
    if args.pool != "attention" and args.fusion == "xattn":
        raise SystemExit("--fusion xattn pools its attended tokens with attention; it takes no --pool option")
    if args.frozen_towers and not args.warm_start:
        raise SystemExit("--frozen-towers keeps warm-started towers fixed; add --warm-start")
    if args.lp_epochs and (args.freeze == "none" or args.frozen_towers or args.warm_start
                           or not 0 < args.lp_epochs < args.epochs):
        raise SystemExit("--lp-epochs needs --freeze partial/lora, no --warm-start/--frozen-towers, "
                         "and fewer epochs than --epochs")
    if not 0 <= args.ema < 1:
        raise SystemExit("--ema: the decay must be in [0, 1)")
    if args.pair_views and (len(args.mods) != 2 or args.fusion != "gated"
                            or args.loss not in ("ce", "weighted_ce") or args.pool != "attention"
                            or args.aux_weight > 0 or args.ogm_alpha > 0 or args.align_weight > 0 or args.film):
        raise SystemExit("--pair-views needs a two-tower run with --fusion gated and the plain loss (--loss ce or "
                         "weighted_ce, attention pools, no --aux-weight / --ogm-alpha / --align-weight / --film)")
    if (args.resample_frames or args.geo_aug) and args.offline_augmentation is not None:
        raise SystemExit("--resample-frames / --geo-aug are defined for online augmentation, not "
                         "--offline-augmentation")
    if args.geo_aug and args.dataset != "cadsel":
        raise SystemExit("--geo-aug is defined for CAD-SEL's WLE and EUS frames only")
    if (args.warm_start_dir is not None or args.warm_start_from) and not args.warm_start:
        raise SystemExit("--warm-start-dir / --warm-start-from need --warm-start")
    args.warm_start_dir = args.output_dir if args.warm_start_dir is None else args.warm_start_dir
    args.warm_hf = {}
    for item in args.warm_start_from:
        m, sep, src = item.partition("=")
        if not sep or m not in args.mods or not src.startswith(HF_PREFIX) or m in args.warm_hf:
            raise SystemExit(f"--warm-start-from {item!r}: expected MODALITY=hf://REPO/FOLDER, once per modality "
                             f"of {args.mods}")
        args.warm_hf[m] = src[len(HF_PREFIX):].rstrip("/").format(task=args.task, seed=args.seed)
    if args.eus_backbone == args.backbone:
        args.eus_backbone = None
    if args.eus_backbone and (len(args.mods) != 2 or "EUS" not in args.mods):
        raise SystemExit("--eus-backbone needs a two-tower run with an EUS stream (EUS-only: use --backbone)")
    args.tower_backbones = {m: args.eus_backbone if m == "EUS" and args.eus_backbone else args.backbone
                            for m in args.mods}
    args.offline_cache = None
    offline_tag = ""
    if args.offline_augmentation is not None:
        if (args.dataset != "cadsel" or args.inner_val_fraction != INNER_FRACTION
                or args.n_splits != N_FOLDS or args.seed not in SEEDS):
            raise SystemExit("--offline-augmentation needs CAD-SEL, 5 folds, --inner-val-fraction 0.2 "
                             "and seed 42, 123 or 7")
        if (args.warm_start or args.paired_only or args.external_test_centres or args.input_variant
                or args.bg_remove_prob != 0):
            raise SystemExit("--offline-augmentation is incompatible with warm starts, paired-only filtering, "
                             "held-out centres, input variants and background removal")
    samples = args.spec.manifest()
    if args.offline_augmentation is not None:
        try:
            args.offline_cache = OfflineAugmentation(
                args.offline_augmentation, samples, seed=args.seed, img_size=args.img_size,
                lesion_crop=args.lesion_crop,
            )
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit(f"--offline-augmentation: {exc}") from exc
        offline_tag = (f"__offlineaug{args.offline_cache.recipe}-{args.offline_cache.factor}x-i{args.img_size}-"
                       f"{args.offline_cache.cache_id[:16]}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_name = (
        f"joint_{args.backbone}__{args.task}__freeze-{args.freeze}__fusion-{args.fusion}"
        f"__loss-{args.loss}__moddrop{args.modality_dropout:g}__mf{args.max_frames}"
        f"{'' if args.epochs == 30 else f'__ep{args.epochs}'}"
        f"{'' if args.early_stop_patience == 0 else f'__es{args.early_stop_patience}'}"
        f"{'' if args.backbone_lr is None or args.backbone_lr == args.lr else f'__blr{args.backbone_lr:g}'}"
        f"{'__lesioncrop' if args.lesion_crop else ''}"
        f"{'' if args.bg_remove_prob == 0.0 else f'__bgremove{args.bg_remove_prob:g}'}"
        f"{'' if args.weight_decay == 1e-4 else f'__wd{args.weight_decay:g}'}"
        f"{'' if args.dropout == 0.3 else f'__drop{args.dropout:g}'}"
        f"{'' if args.unfreeze_last_n == 4 or args.freeze != 'partial' else f'__unfreeze{args.unfreeze_last_n}'}"
        f"{'' if args.batch_size == 8 else f'__bs{args.batch_size}'}"
        f"{'' if args.grad_accum == 1 else f'__ga{args.grad_accum}'}"
        f"{'' if args.inner_val_fraction == 0 else f'__nested{args.inner_val_fraction:g}'}"
        f"{'__lora-r8-a16' if args.freeze == 'lora' else ''}"
        f"{'__bsm' if args.loss == 'balanced_softmax' else ''}"
        f"{'__hierbsm' if args.loss == 'hier_balanced_softmax' else ''}"
        f"{'' if args.lp_epochs == 0 else f'__lpft{args.lp_epochs}'}"
        f"{'__poolmean' if args.pool == 'mean' else ''}"
        f"{'__rsf' if args.resample_frames else ''}"
        f"{'__geo' if args.geo_aug else ''}"
        f"{'__p16' if args.pair_views else ''}"
        f"{'' if args.ema == 0 else f'__ema{args.ema:g}'}"
        f"{'__paired' if args.paired_only else ''}"
        f"{'' if not args.external_test_centres else '__ext-' + _centre_tag(args.external_test_centres)}"
        f"{'' if args.dataset == 'cadsel' else '__ds-' + args.dataset}"
        f"{'' if args.mods == list(args.spec.modalities) else '__mod-' + '+'.join(args.mods)}"
        f"{'' if args.input_variant is None else '__input-' + args.input_variant}"
        f"{'' if args.aux_weight == 0 else f'__aux{args.aux_weight:g}'}"
        f"{'' if args.ogm_alpha == 0 else f'__ogmge{args.ogm_alpha:g}'}"
        f"{'' if not args.eus_backbone else '__eus-' + args.eus_backbone}"
        f"{'__warmstart' if args.warm_start else ''}"
        f"{'__frozentowers' if args.frozen_towers else ''}"
        f"{'' if args.align_weight == 0 else f'__align{args.align_weight:g}'}"
        f"{'__film' if args.film else ''}"
        f"{offline_tag}"
        f"{'__keep1' if len(args.mods) == 2 else ''}"
        f"__s{args.seed}"
    )
    out_path = args.output_dir / f"{run_name}.json"
    args.single_runs = None
    if args.warm_start:
        head = run_name
        # experiment 114's frame-view runs start from the plain single-modality runs
        for tag in ("__warmstart", "__frozentowers", "__keep1", f"__eus-{args.eus_backbone}",
                    f"__align{args.align_weight:g}", "__film", "__bsm", "__rsf", "__geo", "__p16"):
            head = head.replace(tag, "")
        # a balanced-softmax two-tower starts from the weighted-CE single-modality runs
        head = head.replace("__loss-balanced_softmax__", "__loss-weighted_ce__")
        # single-modality runs have no fusion step and are named with the default
        head = head.replace(f"__fusion-{args.fusion}__", "__fusion-gated__")
        head, seed_tail = head.rsplit("__s", 1)
        prefix = f"joint_{args.backbone}__"
        assert head.startswith(prefix)
        # each tower from the single-modality run of its own backbone
        args.single_runs = {m: f"joint_{args.tower_backbones[m]}__{head[len(prefix):]}__mod-{m}__s{seed_tail}"
                            for m in args.mods}
        for m, name in args.single_runs.items():
            single = single_run_json(args, m, name)
            if single is None or single["folds_done"] != single["n_splits"]:
                raise SystemExit(f"--warm-start: finished single-modality run {name} not found")
            if single.get("external_test_centres") != args.external_test_centres:
                raise SystemExit(f"--warm-start: {name} was trained with other held-out centres")
    ckpt_dir = (args.output_dir / run_name) if args.save_checkpoint else None
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.paired_only:
        have = {}
        for s in samples:
            have.setdefault(s.patient_key, set()).add(s.modality)
        samples = [s for s in samples if have[s.patient_key] >= set(args.spec.modalities)]

    classes = args.spec.classes(args.task)
    if args.external_test_centres:
        held_out = set(args.external_test_centres.split(","))
        centre = patient_centres(samples)
        test = [s for s in samples if centre[s.patient_key] in held_out]
        train = [s for s in samples if centre[s.patient_key] not in held_out]
        folds = [(train, test)]
        args.n_splits = 1
        print(f"external test: {len({s.patient_key for s in test})} patients from {sorted(held_out)}, "
              f"{len({s.patient_key for s in train})} for training / selection")
    else:
        folds = patient_level_folds(samples, n_folds=args.n_splits, seed=args.seed,
                                     strata_key=args.spec.strata_key)
    n_patients = len({s.patient_key for s in keep_modalities(samples, args.mods)})

    # Resume support: reuse folds a prior (interrupted) run of this exact
    # run_name already completed, rather than re-training them from scratch --
    # combined with run_fold's own per-epoch resume state, a job killed
    # mid-fold (session restart, etc.) picks back up at the next epoch rather
    # than losing the whole fold, and a job killed between folds skips
    # straight to the first incomplete one.
    fold_results = []
    completed = set()
    if out_path.exists():
        try:
            prior = json.loads(out_path.read_text())
            fold_results = prior.get("folds", [])
            completed = {f["fold"] for f in fold_results}
        except (json.JSONDecodeError, KeyError):
            fold_results = []
    if completed:
        print(f"[{run_name}] resuming: fold(s) {sorted(completed)} already complete, skipping")

    def _summarize(ablation: str, denom: str):
        vals = [f["ablations"][ablation][denom] for f in fold_results
                if f["ablations"][ablation][denom] is not None]
        if not vals:
            return None
        out = {}
        for metric in ("acc", "bal", "macro_f1"):
            arr = [v[metric] for v in vals]
            out[metric] = {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr)), 4)}
        return out

    def _write_result() -> dict:
        summary = {
            ablation: {denom: _summarize(ablation, denom) for denom in ("unpaired", "paired_only")}
            for ablation in ablation_views(args.mods)
        }
        result = {
            "run_name": run_name, "backbone": args.backbone, "task": args.task,
            "freeze": args.freeze, "unfreeze_last_n": args.unfreeze_last_n,
            "fusion": args.fusion, "loss": args.loss,
            "modality_dropout": args.modality_dropout, "keep_one_stream": len(args.mods) == 2,
            "max_frames": args.max_frames, "img_size": args.img_size, "epochs": args.epochs, "lr": args.lr,
            "weight_decay": args.weight_decay, "dropout": args.dropout,
            "backbone_lr": args.backbone_lr, "early_stop_patience": args.early_stop_patience,
            "lesion_crop": args.lesion_crop, "bg_remove_prob": args.bg_remove_prob,
            "input_variant": args.input_variant, "aux_weight": args.aux_weight, "ogm_alpha": args.ogm_alpha,
            "warm_start_from": args.single_runs,
            "warm_start_sources": ({m: (HF_PREFIX + args.warm_hf[m] if m in args.warm_hf else str(args.warm_start_dir))
                                    for m in args.mods} if args.warm_start else None),
            "resample_frames": args.resample_frames, "geo_aug": args.geo_aug, "pair_views": args.pair_views,
            "eus_backbone": args.eus_backbone, "tower_backbones": args.tower_backbones,
            "frozen_towers": args.frozen_towers, "align_weight": args.align_weight, "film": args.film,
            "lp_epochs": args.lp_epochs, "pool": args.pool, "ema": args.ema,
            "align": ({"dim": ALIGN_DIM, "temperature": ALIGN_TEMP, "queue": ALIGN_QUEUE}
                      if args.align_weight > 0 else None),
            "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "n_splits": args.n_splits, "seed": args.seed,
            "paired_only": args.paired_only, "n_patients": n_patients,
            "external_test_centres": args.external_test_centres,
            "dataset": args.dataset, "modalities": args.mods, "unit": args.spec.unit,
            "inner_val_fraction": args.inner_val_fraction,
            "protocol": ("nested: checkpoint/LR/early-stop chosen on an inner select split, "
                         "summary scored on the outer fold only") if args.inner_val_fraction > 0
                        else "original: checkpoint chosen on the scored fold (optimistic)",
            "chance": round(1 / len(classes), 4),
            "folds_done": len(fold_results),
            "summary": summary,
            "folds": fold_results,
            "elapsed_sec": round(sum(f.get("elapsed_sec", 0.0) for f in fold_results), 1),
        }
        if args.offline_cache is not None:
            result["offline_augmentation"] = {
                "recipe": args.offline_cache.recipe,
                "factor": args.offline_cache.factor,
                "cache_sha256": args.offline_cache.cache_id,
                "cnn_normalization": "imagenet",
            }
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    print(f"[{run_name}] device={device} {n_patients} patients, {args.n_splits}-fold CV")
    for k, (train_samples, val_samples) in enumerate(folds):
        if args.max_folds is not None and k >= args.max_folds:
            break
        if k in completed:
            continue
        t0 = time.time()
        r = run_fold(train_samples, val_samples, args, args.task, classes, device, k, ckpt_dir)
        r["elapsed_sec"] = round(time.time() - t0, 1)
        fold_results.append(r)
        fused = r["ablations"]["fused"]["unpaired"]
        print(f"  fold {k}: select bal={r['best']['bal']:.4f} (epoch {r['best']['epoch']})  "
              f"test fused bal={fused['bal']:.4f}  n_train={r['n_train']} n_val={r['n_val']} "
              f"n_test={r['n_test']}  peak_mem={r['peak_mem_gb']}GB  {r['elapsed_sec']:.0f}s")
        _write_result()

    result = _write_result()
    print(f"\n[{run_name}] {result['folds_done']}-fold summary (mean +/- std, chance={result['chance']:.3f}):")
    for ablation in ablation_views(args.mods):
        for denom in ("unpaired", "paired_only"):
            s = result["summary"][ablation][denom]
            if s is not None:
                print(f"  {ablation:<10} {denom:<12} bal {s['bal']['mean']:.4f} +/- {s['bal']['std']:.4f}  "
                      f"macroF1 {s['macro_f1']['mean']:.4f} +/- {s['macro_f1']['std']:.4f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
