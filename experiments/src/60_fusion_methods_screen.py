"""Experiment 60 -- screen of cross-modal fusion methods on frozen features (2026-11-28).

Which way of combining the WLE and EUS streams works best when every method sees
exactly the same frozen features? 54 screened bilinear operators (MLB, MFB) and
FiLM against the two-tower's gated head, and 55 the gate without availability
flags, EUS->WLE distillation and balanced softmax. This screens the families
those left out:

  vector level (FusionHead with its ``fuse`` swapped; pooling, encoders,
  modality dropout and classifier unchanged)
    * ``gmu``      gated multimodal unit (Arevalo et al., ICLR-W 2017): a
                   symmetric gate between the two tanh-projected streams.
    * ``lmf``      low-rank multimodal fusion (Liu et al., ACL 2018), rank 4,
                   each stream with an appended 1, so the fused vector keeps
                   unimodal as well as bimodal terms.
    * ``tfn``      tensor fusion (Zadeh et al., EMNLP 2017): the outer product
                   of the [stream; 1] vectors (each projected to 32-d).
  frame-token level (every frame a token, after a per-modality projection
  with a modality embedding)
    * ``xattn``    bidirectional cross-attention: each modality's frames query
                   the other's frames (plus a learned null key), then
                   attention pooling and the gated fusion.
    * ``joint_tf`` one transformer (2 layers) over a CLS token and all frames
                   of both modalities.
    * ``mbt``      attention bottlenecks (Nagrani et al., NeurIPS 2021): one
                   transformer per modality over its CLS and frames plus 4
                   shared bottleneck tokens, the only route between the
                   modalities, averaged across modalities after each of 2
                   layers.
  decision level, trained jointly
    * ``poe``      product of experts: one classifier per stream, the
                   prediction their renormalised product.
    * ``moe``      mixture of experts: WLE, EUS and a gated joint classifier,
                   mixed by a learned per-patient gate.
    * ``tmc``      trusted multi-view classification (Han et al., ICLR 2021):
                   Dirichlet evidence per stream, combined with Dempster's
                   rule; evidential loss with KL annealing over 10 epochs.
  post hoc, from the two unimodal heads (no OOF labels used)
    * ``late_avg``     their mean (54's late fusion);
    * ``late_learned`` a weighted mean, the weight (0, 0.05, ..., 1) chosen on
                       the fold's inner select split;
    * ``late_conf``    per-patient weights from each head's certainty
                       (1 - normalised entropy).

References: ``wle_only``, ``eus_only`` and ``gated`` (FusionHead, as 54/55/59
train them; with every option off the training loop is 55's call for call).

Features (``--features``): ``gutcore`` (GutCore ViT-L/14 WLE, experiment 59's
cache) or ``dinov3`` (DINOv3 ViT-S/16 WLE, 54's cache); EUS is USFM in both.
Protocol: 54's nested patient-level 5-fold CV, 20% inner select split, seeds
42 / 123 / 7, AdamW 1e-4, class-weighted CE (evidential loss for ``tmc``),
early stop after 20 epochs on select balanced accuracy.

Report: ``scores.csv`` (3-seed ensembles) and ``versus.csv`` (each fusion
method minus ``gated``, minus ``late_avg`` and minus ``wle_only``; paired
patient bootstrap, Holm over methods per task x population x metric x
reference), in ``experiments/results/60_fusion_methods/<features>/``.

    python -m experiments.src.60_fusion_methods_screen --features gutcore
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.data import patient_level_folds, patient_level_split
from cadsel.external_datasets import get_spec
from cadsel.fusion import AttentionPool, FusionHead, GatedFusion
from finetune_classifier import compute_classification_class_weights

e54 = importlib.import_module("experiments.src.54_fusion_operator_screen")
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
exp44, exp49 = e54.exp44, e54.exp49

RESULTS = PROJECT_ROOT / "experiments" / "results" / "60_fusion_methods"
BOTH = ["WLE", "EUS"]
HIDDEN = 256
MODDROP = 0.3
FEATURES = {"gutcore": lambda: e59.cache_path("gutcore"), "dinov3": lambda: e54.cache_path(4)}
TRAINED = {"wle_only": ("fh", ["WLE"]), "eus_only": ("fh", ["EUS"]), "gated": ("fh", BOTH),
           "gmu": ("vector", BOTH), "lmf": ("vector", BOTH), "tfn": ("vector", BOTH),
           "xattn": ("token", BOTH), "joint_tf": ("token", BOTH), "mbt": ("token", BOTH),
           "poe": ("decision", BOTH), "moe": ("decision", BOTH), "tmc": ("decision", BOTH)}
POSTHOC = ("late_avg", "late_learned", "late_conf")
METHODS = [c for c in TRAINED if c not in ("wle_only", "eus_only")] + list(POSTHOC)
REFERENCES = ("gated", "late_avg", "wle_only")


def drop_streams(avail: dict, p: float) -> dict:
    """FusionHead._drop_streams: zero whole streams at random, a paired patient
    always keeps one."""
    a, b = BOTH
    paired = (avail[a] * avail[b]) > 0.5
    drop_a, drop_b = torch.rand_like(avail[a]) < p, torch.rand_like(avail[b]) < p
    both, keep_a = drop_a & drop_b, torch.rand_like(avail[a]) < 0.5
    drop_a, drop_b = drop_a & ~(both & keep_a), drop_b & ~(both & ~keep_a)
    return {a: avail[a] * (~(drop_a & paired)).float(), b: avail[b] * (~(drop_b & paired)).float()}


def classifier(n_classes: int) -> nn.Module:
    return nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(0.3), nn.Linear(HIDDEN, n_classes))


# ---------------------------------------------------------------------------
# vector-level operators: drop-in replacements for FusionHead.fuse(a, b, flags)
# ---------------------------------------------------------------------------
class GMU(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.ha, self.hb, self.z = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(2 * d, d)

    def forward(self, a, b, flags):
        fa, fb = flags[:, :1], flags[:, 1:]
        z = torch.sigmoid(self.z(torch.cat([a, b], 1)))
        z = z * fa * fb + fa * (1 - fb)          # one stream present: that stream alone
        return z * torch.tanh(self.ha(a)) + (1 - z) * torch.tanh(self.hb(b))


class LMF(nn.Module):
    def __init__(self, d: int, rank: int = 4) -> None:
        super().__init__()
        self.fa, self.fb = (nn.Parameter(nn.init.xavier_normal_(torch.empty(rank, d + 1, d))) for _ in range(2))
        self.w = nn.Parameter(nn.init.xavier_normal_(torch.empty(1, rank)))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, a, b, flags):
        one = a.new_ones(a.shape[0], 1)
        za = torch.matmul(torch.cat([a, one], 1), self.fa)          # (rank, B, d)
        zb = torch.matmul(torch.cat([b, one], 1), self.fb)
        return torch.matmul(self.w, (za * zb).permute(1, 0, 2)).squeeze(1) + self.bias


class TFN(nn.Module):
    def __init__(self, d: int, k: int = 32) -> None:
        super().__init__()
        self.pa, self.pb = nn.Linear(d, k), nn.Linear(d, k)
        self.out = nn.Sequential(nn.Linear((k + 1) ** 2, d), nn.ReLU())

    def forward(self, a, b, flags):
        one = a.new_ones(a.shape[0], 1)
        za = torch.cat([self.pa(a) * flags[:, :1], one], 1)
        zb = torch.cat([self.pb(b) * flags[:, 1:], one], 1)
        return self.out(torch.bmm(za.unsqueeze(2), zb.unsqueeze(1)).flatten(1))


VECTOR = {"gmu": GMU, "lmf": LMF, "tfn": TFN}


# ---------------------------------------------------------------------------
# frame-token heads
# ---------------------------------------------------------------------------
def _layer() -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(HIDDEN, 4, 2 * HIDDEN, dropout=0.1, batch_first=True, norm_first=True)


class TokenHead(nn.Module):
    def __init__(self, dims: dict, n_classes: int, kind: str, layers: int = 2, n_bottleneck: int = 4) -> None:
        super().__init__()
        self.kind = kind
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(dims[m], HIDDEN), nn.LayerNorm(HIDDEN)) for m in BOTH})
        self.mod_emb = nn.Parameter(torch.randn(2, HIDDEN) * 0.02)
        if kind == "xattn":
            self.null = nn.Parameter(torch.randn(1, 1, HIDDEN) * 0.02)
            self.qnorm = nn.ModuleDict({m: nn.LayerNorm(HIDDEN) for m in BOTH})
            self.cross = nn.ModuleDict({m: nn.MultiheadAttention(HIDDEN, 4, dropout=0.1, batch_first=True) for m in BOTH})
            self.ff = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, 2 * HIDDEN), nn.GELU(),
                                                      nn.Dropout(0.1), nn.Linear(2 * HIDDEN, HIDDEN)) for m in BOTH})
            self.pools = nn.ModuleDict({m: AttentionPool(HIDDEN) for m in BOTH})
            self.fuse = GatedFusion(HIDDEN)
        elif kind == "joint_tf":
            self.cls = nn.Parameter(torch.randn(1, 1, HIDDEN) * 0.02)
            self.enc = nn.TransformerEncoder(_layer(), layers, enable_nested_tensor=False)
            self.out_norm = nn.LayerNorm(HIDDEN)
        elif kind == "mbt":
            self.cls = nn.Parameter(torch.randn(2, 1, HIDDEN) * 0.02)
            self.bn = nn.Parameter(torch.randn(1, n_bottleneck, HIDDEN) * 0.02)
            self.blocks = nn.ModuleList([nn.ModuleDict({m: _layer() for m in BOTH}) for _ in range(layers)])
            self.out_norm = nn.LayerNorm(HIDDEN)
        else:
            raise ValueError(kind)
        self.classifier = classifier(n_classes)

    def forward(self, batch):
        masks = {m: batch[f"{m}_mask"] for m in BOTH}
        avail = {m: (masks[m].sum(1) > 0.5).float() for m in BOTH}
        if self.training:
            avail = drop_streams(avail, MODDROP)
        masks = {m: masks[m] * avail[m].unsqueeze(1) for m in BOTH}
        tok = {m: self.proj[m](batch[m]) + self.mod_emb[i] for i, m in enumerate(BOTH)}
        B = masks["WLE"].shape[0]
        no = torch.zeros(B, 1, dtype=torch.bool, device=masks["WLE"].device)
        if self.kind == "xattn":
            pooled = {}
            for m, o in (("WLE", "EUS"), ("EUS", "WLE")):
                keys = torch.cat([self.null.expand(B, -1, -1), tok[o]], 1)
                att, _ = self.cross[m](self.qnorm[m](tok[m]), keys, keys, need_weights=False,
                                       key_padding_mask=torch.cat([no, masks[o] < 0.5], 1))
                x = tok[m] + att
                x = x + self.ff[m](x)
                pooled[m] = self.pools[m](x, masks[m]) * avail[m].unsqueeze(1)
            z = self.fuse(pooled["WLE"], pooled["EUS"], torch.stack([avail[m] for m in BOTH], 1))
        elif self.kind == "joint_tf":
            x = torch.cat([self.cls.expand(B, -1, -1), tok["WLE"], tok["EUS"]], 1)
            pad = torch.cat([no, masks["WLE"] < 0.5, masks["EUS"] < 0.5], 1)
            z = self.out_norm(self.enc(x, src_key_padding_mask=pad)[:, 0])
        else:   # mbt
            nb = self.bn.shape[1]
            bn = self.bn.expand(B, -1, -1)
            x = {m: torch.cat([self.cls[i].expand(B, -1, -1), tok[m]], 1) for i, m in enumerate(BOTH)}
            pads = {m: torch.cat([no, masks[m] < 0.5, no.expand(B, nb)], 1) for m in BOTH}
            n_av = sum(avail[m] for m in BOTH).clamp_min(1).view(B, 1, 1)
            for blk in self.blocks:
                shared = 0
                for m in BOTH:
                    y = blk[m](torch.cat([x[m], bn], 1), src_key_padding_mask=pads[m])
                    x[m] = y[:, :-nb]
                    shared = shared + y[:, -nb:] * avail[m].view(B, 1, 1)
                bn = shared / n_av                   # mean over the modalities present
            z = self.out_norm(sum(x[m][:, 0] * avail[m].unsqueeze(1) for m in BOTH) / n_av.view(B, 1))
        return self.classifier(z)


# ---------------------------------------------------------------------------
# decision-level heads
# ---------------------------------------------------------------------------
def kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha) || Dir(1, ..., 1)) per row."""
    K, S = alpha.shape[1], alpha.sum(1, keepdim=True)
    return (torch.lgamma(S).squeeze(1) - torch.lgamma(alpha).sum(1) - math.lgamma(K)
            + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(S))).sum(1))


def evidential_loss(alpha: torch.Tensor, y1h: torch.Tensor, lam: float) -> torch.Tensor:
    """Han et al. (2021): expected cross-entropy under Dir(alpha) plus the annealed
    KL of the misleading evidence to the uniform Dirichlet; per row."""
    S = alpha.sum(1, keepdim=True)
    ace = (y1h * (torch.digamma(S) - torch.digamma(alpha))).sum(1)
    return ace + lam * kl_to_uniform(y1h + (1 - y1h) * alpha)


def dempster(a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
    """Dempster's rule for two Dirichlet opinions (Han et al. 2021, eqs. 2-4)."""
    K = a1.shape[1]
    S1, S2 = a1.sum(1, keepdim=True), a2.sum(1, keepdim=True)
    b1, b2, u1, u2 = (a1 - 1) / S1, (a2 - 1) / S2, K / S1, K / S2
    conflict = b1.sum(1, keepdim=True) * b2.sum(1, keepdim=True) - (b1 * b2).sum(1, keepdim=True)
    b = (b1 * b2 + b1 * u2 + b2 * u1) / (1 - conflict)
    u = u1 * u2 / (1 - conflict)
    return b * (K / u) + 1


class DecisionHead(nn.Module):
    def __init__(self, dims: dict, n_classes: int, kind: str) -> None:
        super().__init__()
        self.kind, self.n_classes = kind, n_classes
        self.pools = nn.ModuleDict({m: AttentionPool(dims[m]) for m in BOTH})
        self.enc = nn.ModuleDict({m: nn.Sequential(nn.Linear(dims[m], HIDDEN), nn.ReLU(), nn.Dropout(0.3))
                                  for m in BOTH})
        self.experts = nn.ModuleDict({m: classifier(n_classes) for m in BOTH})
        if kind == "moe":
            self.fuse, self.joint = GatedFusion(HIDDEN), classifier(n_classes)
            self.gate = nn.Linear(2 * HIDDEN + 2, 3)
        self.steps, self.anneal_steps, self._last = 0, 1, None

    def forward(self, batch):
        avail = {m: (batch[f"{m}_mask"].sum(1) > 0.5).float() for m in BOTH}
        if self.training:
            avail = drop_streams(avail, MODDROP)
        h = {m: self.enc[m](self.pools[m](batch[m], batch[f"{m}_mask"])) * avail[m].unsqueeze(1) for m in BOTH}
        logits = {m: self.experts[m](h[m]) for m in BOTH}
        if self.kind == "poe":   # cross-entropy renormalises the summed log-probabilities
            return sum(F.log_softmax(logits[m], 1) * avail[m].unsqueeze(1) for m in BOTH)
        if self.kind == "moe":
            flags = torch.stack([avail[m] for m in BOTH], 1)
            joint = self.joint(self.fuse(h["WLE"], h["EUS"], flags))
            allowed = torch.stack([avail["WLE"], avail["EUS"], avail["WLE"] * avail["EUS"]], 1) > 0.5
            g = self.gate(torch.cat([h["WLE"], h["EUS"], flags], 1)).masked_fill(~allowed, -1e4).log_softmax(1)
            lp = torch.stack([F.log_softmax(x, 1) for x in (logits["WLE"], logits["EUS"], joint)], 1)
            return torch.logsumexp(g.unsqueeze(2) + lp, 1)          # log of the mixture
        # tmc
        alpha = {m: F.softplus(logits[m]) + 1 for m in BOTH}
        both = (avail["WLE"] * avail["EUS"]).unsqueeze(1)
        single = avail["WLE"].unsqueeze(1) * alpha["WLE"] + avail["EUS"].unsqueeze(1) * alpha["EUS"]
        fused = both * dempster(alpha["WLE"], alpha["EUS"]) + (1 - both) * single
        self._last = (alpha, avail, fused)
        return torch.log(fused / fused.sum(1, keepdim=True))

    def loss(self, out, y, weight):
        if self.kind != "tmc":
            return F.cross_entropy(out, y, weight=weight)
        alpha, avail, fused = self._last
        self.steps += 1
        lam = min(1.0, self.steps / self.anneal_steps)
        y1h = F.one_hot(y, self.n_classes).float()
        per = evidential_loss(fused, y1h, lam)
        for m in BOTH:
            per = per + avail[m] * evidential_loss(alpha[m], y1h, lam)
        w = weight[y]
        return (w * per).sum() / w.sum()


# ---------------------------------------------------------------------------
# training (55's train_head loop, any head)
# ---------------------------------------------------------------------------
def make_head(cond: str, dims: dict, n_classes: int, device) -> nn.Module:
    kind, mods = TRAINED[cond]
    if kind == "fh":
        return FusionHead({m: dims[m] for m in mods}, n_classes, fusion="gated", film=False, modalities=mods).to(device)
    if kind == "vector":
        head = FusionHead({m: dims[m] for m in BOTH}, n_classes, fusion="gated", film=False, modalities=BOTH)
        head.fuse = VECTOR[cond](HIDDEN)
        return head.to(device)
    if kind == "token":
        return TokenHead(dims, n_classes, cond).to(device)
    return DecisionHead(dims, n_classes, cond).to(device)


def train(feats, cond, fit, sel, test, labels, n_classes, seed, fold, predict=None, *, head_factory=None, test_variants=None):
    """55's ``train_head`` loop (same seeds, batches, optimiser, schedule and early
    stop) for any head; a head's own ``loss`` replaces the weighted CE if it has one."""
    mods = TRAINED[cond][1]
    torch.manual_seed(seed * 100 + fold)
    rng = np.random.default_rng(seed * 100 + fold)
    head = (make_head(cond, feats.dims, n_classes, feats.device) if head_factory is None
            else head_factory(feats.dims, n_classes, feats.device))
    ytr = np.array([labels[k] for k in fit])
    weight = torch.tensor(compute_classification_class_weights(ytr, n_classes), dtype=torch.float32,
                          device=feats.device)
    if isinstance(head, DecisionHead):
        head.anneal_steps = 10 * math.ceil(len(fit) / e54.BATCH)    # KL annealed over 10 epochs
    opt = torch.optim.AdamW(head.parameters(), lr=e54.LR, weight_decay=e54.WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    ysel = np.array([labels[k] for k in sel])
    sel_batch = feats.batch(sel, mods, False, rng)
    best, best_state = {"bal": -1.0, "epoch": 0}, None
    fit = np.array(fit)
    for epoch in range(e54.EPOCHS):
        head.train()
        keys = fit[rng.permutation(len(fit))]
        for start in range(0, len(fit), e54.BATCH):
            chunk = keys[start:start + e54.BATCH]
            y = torch.tensor([labels[k] for k in chunk], device=feats.device)
            out = head(feats.batch(chunk, mods, True, rng))
            loss = head.loss(out, y, weight) if hasattr(head, "loss") else F.cross_entropy(out, y, weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            pred = head(sel_batch).argmax(1).cpu().numpy()
        bal = e54.bal_acc(ysel, pred, n_classes)
        sched.step(bal)
        if bal > best["bal"]:
            best = {"bal": bal, "epoch": epoch + 1}
            best_state = copy.deepcopy(head.state_dict())
        if (epoch + 1) - best["epoch"] >= e54.PATIENCE:
            break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        probs = torch.softmax(head(feats.batch(test, mods, False, rng)).float(), 1).cpu().numpy()
        extra = (torch.softmax(head(feats.batch(predict, mods, False, rng)).float(), 1).cpu().numpy()
                 if predict else None)
        variants = {name: torch.softmax(head(view.batch(test, mods, False, rng)).float(), 1).cpu().numpy()
                    for name, view in (test_variants or {}).items()}
    assert np.isfinite(probs).all() and all(np.isfinite(p).all() for p in variants.values()), cond
    info = {**best, "epochs_run": epoch + 1}
    if variants:
        info["test_variants"] = variants
    return probs, extra, info


def combine(pw: np.ndarray, pe: np.ndarray, how: str, w: float = 0.5) -> np.ndarray:
    if how == "conf":
        c = [1 - (-(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(p.shape[1])) + 1e-6 for p in (pw, pe)]
        return (c[0][:, None] * pw + c[1][:, None] * pe) / (c[0] + c[1])[:, None]
    return w * pw + (1 - w) * pe


def posthoc(wle, eus, sel_w, sel_e, sel, test, labels, n_classes) -> dict:
    """Late fusion of the unimodal heads' test probabilities; ``late_learned``'s
    weight is the one that maximises select balanced accuracy (nearest 0.5 on ties)."""
    ysel = np.array([labels[k] for k in sel])
    def fuse(pw_all, pe_map, keys, how, w=0.5):
        out = pw_all.copy()
        for i, k in enumerate(keys):
            if k in pe_map:
                out[i] = combine(pw_all[i:i + 1], pe_map[k][None], how, w)[0]
        return out
    best_w, best_bal = 0.5, -1.0
    for w in sorted(np.round(np.arange(0, 1.0001, 0.05), 2), key=lambda v: abs(v - 0.5)):
        bal = e54.bal_acc(ysel, fuse(sel_w, sel_e, sel, "mean", w).argmax(1), n_classes)
        if bal > best_bal + 1e-12:
            best_w, best_bal = w, bal
    return {"late_avg": fuse(wle, eus, test, "mean"), "late_conf": fuse(wle, eus, test, "conf"),
            "late_learned": fuse(wle, eus, test, "mean", best_w), "_w": best_w}


def run(features: str, tasks, seeds, conds) -> None:
    out_dir = RESULTS / features
    (out_dir / "oof").mkdir(parents=True, exist_ok=True)
    spec = get_spec("cadsel")
    samples = spec.manifest()
    feats = e54.Features(FEATURES[features](), torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    subtype = {s.patient_key: s.subtype for s in samples}
    for task in tasks:
        classes = spec.classes(task)
        n = len(classes)
        labels = {k: classes.index(spec.label_of(st, task)) for k, st in subtype.items()}
        for seed in seeds:
            todo = [c for c in conds if not (out_dir / "oof" / f"{c}__{task}__s{seed}.npz").exists()]
            if not todo:
                continue
            folds = patient_level_folds(samples, n_folds=e54.N_FOLDS, seed=seed, strata_key=spec.strata_key)
            rows = {c: [] for c in todo}
            info = {c: [] for c in todo}
            t0 = time.time()
            for k, (outer_train, test_s) in enumerate(folds):
                fit_s, sel_s = patient_level_split(outer_train, val_fraction=e54.INNER, seed=seed + 1000 + k,
                                                   strata_key=spec.strata_key)
                fit, sel, test = ([p for p in sorted({s.patient_key for s in part}) if p in feats.frames["WLE"]
                                   or p in feats.frames["EUS"]] for part in (fit_s, sel_s, test_s))
                eus_of = lambda part: [p for p in part if p in feats.frames["EUS"]]   # noqa: E731
                uni = {}
                for c in [c for c in TRAINED if c in todo or (c in ("wle_only", "eus_only")
                                                             and any(p in todo for p in POSTHOC))]:
                    if c == "eus_only":
                        args = (eus_of(fit), eus_of(sel), eus_of(test))
                    else:
                        args = (fit, sel, test)
                    probs, extra, best = train(feats, c, *args, labels, n, seed, k,
                                               predict=args[1] if c in ("wle_only", "eus_only") else None)
                    uni[c] = (args, probs, extra)
                    if c in todo:
                        rows[c] += [(p, k, labels[p], pr) for p, pr in zip(args[2], probs)]
                        info[c].append({"fold": k, **best})
                if any(p in todo for p in POSTHOC):
                    (_, sel_w_keys, test_w), pw, sw = uni["wle_only"]
                    (_, sel_e_keys, test_e), pe, se = uni["eus_only"]
                    late = posthoc(pw, dict(zip(test_e, pe)), sw, dict(zip(sel_e_keys, se)), sel_w_keys, test_w,
                                   labels, n)
                    for c in POSTHOC:
                        if c in todo:
                            rows[c] += [(p, k, labels[p], pr) for p, pr in zip(test_w, late[c])]
                            info[c].append({"fold": k, "w_wle": late["_w"]} if c == "late_learned" else {"fold": k})
            for c in todo:
                keys = np.array([r[0] for r in rows[c]])
                y, pr = np.array([r[2] for r in rows[c]]), np.stack([r[3] for r in rows[c]])
                path = out_dir / "oof" / f"{c}__{task}__s{seed}.npz"
                np.savez(path, patient_key=keys, fold=np.array([r[1] for r in rows[c]]), y=y, probs=pr,
                         paired=np.array([all(p in feats.frames[m] for m in BOTH) for p in keys]))
                path.with_suffix(".json").write_text(json.dumps(info[c]))
                print(f"[{features} {task} s{seed}] {c:12s} bal={e54.bal_acc(y, pr.argmax(1), n):.4f}", flush=True)
            print(f"[{features} {task} s{seed}] {len(todo)} conditions in {time.time() - t0:.0f}s", flush=True)


def load_ens(out_dir: Path, cond: str, task: str) -> dict:
    runs = []
    for s in e54.SEEDS:
        d = np.load(out_dir / "oof" / f"{cond}__{task}__s{s}.npz")
        o = np.argsort(d["patient_key"])
        runs.append({k: d[k][o] for k in ("patient_key", "y", "probs", "paired")})
    assert all(np.array_equal(r["patient_key"], runs[0]["patient_key"]) for r in runs)
    return {**runs[0], "probs": np.mean([r["probs"] for r in runs], axis=0)}


def report(features: str) -> None:
    out_dir = RESULTS / features
    meta = exp49.load_metadata()
    has_eus = {s.patient_key for s in get_spec("cadsel").manifest() if s.modality == "EUS"}
    scores, versus = [], []
    for task in ("binary", "subtype"):
        n = 2 if task == "binary" else 5
        ens = {c: load_ens(out_dir, c, task) for c in ["wle_only", "eus_only", *METHODS]}
        keys = ens["gated"]["patient_key"]
        for c in METHODS + ["wle_only"]:
            assert np.array_equal(ens[c]["patient_key"], keys) and np.array_equal(ens[c]["y"], ens["gated"]["y"]), c
        eus = np.array([k in has_eus for k in keys])
        for pop in ("all", "eus", "rectum"):
            m = exp49.population_mask(pop, keys, eus, meta)
            y = ens["gated"]["y"][m]
            idx = exp44.boot_indices(y, np.random.default_rng(0))
            for c in ["wle_only", *METHODS]:
                r = exp49.score_row(y, ens[c]["probs"][m], idx, n)
                scores.append({"features": features, "task": task, "population": pop, "condition": c,
                               "n": int(m.sum()), **{k: r[k] for k in ("bal", "bal_lo", "bal_hi", "auroc", "macro_f1")}})
            for metric in (("bal", "auroc") if n == 2 else ("bal",)):
                boot = {}
                for c in ["wle_only", *METHODS]:
                    p = ens[c]["probs"][m]
                    boot[c] = (exp49.boot_bal(y, p.argmax(1), idx, n) if metric == "bal"
                               else exp49.boot_auroc(y, p[:, 0], idx))
                for ref in REFERENCES:
                    panel = []
                    for c in METHODS:
                        if c == ref:
                            continue
                        d, lo, hi, p = exp49.delta(boot[c], boot[ref])
                        point = {cc: exp49.score_row(y, ens[cc]["probs"][m], idx, n)[metric] for cc in (c, ref)}
                        panel.append({"features": features, "task": task, "population": pop, "metric": metric,
                                      "reference": ref, "method": c, "n": int(m.sum()), "ref_score": point[ref],
                                      "score": point[c], "delta": d, "lo": lo, "hi": hi, "p": p})
                    for r, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                        r["p_holm"] = ph
                    versus += panel
    for name, rows in (("scores.csv", scores), ("versus.csv", versus)):
        with (out_dir / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in versus:
        if r["reference"] != "wle_only":
            print(f"{r['task']:7s} {r['population']:6s} {r['metric']:5s} vs {r['reference']:8s} {r['method']:12s} "
                  f"{r['ref_score']:.3f} -> {r['score']:.3f}  d={r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
                  f"holm={r['p_holm']:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", choices=list(FEATURES), required=True)
    p.add_argument("--step", choices=["train", "report", "all"], default="all")
    p.add_argument("--conditions", default=",".join([*TRAINED, *POSTHOC]))
    p.add_argument("--seeds", default=",".join(str(s) for s in e54.SEEDS))
    p.add_argument("--tasks", default="binary,subtype")
    a = p.parse_args()
    conds = a.conditions.split(",")
    unknown = set(conds) - set(TRAINED) - set(POSTHOC)
    if unknown:
        raise SystemExit(f"unknown conditions {sorted(unknown)}")
    if a.step in ("train", "all"):
        run(a.features, a.tasks.split(","), [int(s) for s in a.seeds.split(",")], conds)
    if a.step in ("report", "all"):
        report(a.features)


if __name__ == "__main__":
    main()
