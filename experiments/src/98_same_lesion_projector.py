"""Experiment 98: a small projector on frozen WLE features trained with same-lesion positives
(literature round 6, lead 9; Codex G1, after Parolari et al. MICCAI 2026 and MICLe; Claude, 2026-12-09).

Frozen GutCore ViT-L/14 frame features (59's cache: eval view + 4 training-augmented
views per frame). A residual projector z = x + W2 relu(W1 x) (1024 -> 256 ->
1024, W2 initialised at zero, so training starts at the identity) is trained with
InfoNCE (temperature 0.1) on the fit split's patients only, label-free:

  * same_patient: the two positives are views of two DIFFERENT frames of one
    patient (patients with >= 2 WLE frames); negatives are the other patients
    in the batch (Center-1 dominates the cohort, so most negatives share the
    anchor's centre, which keeps a centre signature from solving the task);
  * same_image: the positives are two augmented views of ONE frame (the
    capacity-matched augmentation control);
  * identity: no training.

Each arm's projected eval-view frame features are averaged per patient and read
out with a standardised logistic head (C on select). The SSL checkpoint (100,
300 or 1000 steps) is chosen on select by the head's balanced accuracy. 63's
nested folds, seeds 42/123/7; folds are the same for both tasks, so one
projector per fold serves both. Paired bootstrap + Holm (63's compare).

    python -m experiments.src.98_same_lesion_projector
"""
from __future__ import annotations

import csv
import importlib
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54 = screen.e54
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
e94 = importlib.import_module("experiments.src.94_eus_correction")
OUT = screen.PROJECT_ROOT / "experiments/results/98_same_lesion_projector"
ARMS = ("identity", "same_image", "same_patient")
CHECKPOINTS = (100, 300, 1000)
BATCH, TAU, LR = 128, 0.1, 1e-3


class Projector(nn.Module):
    def __init__(self, d=1024, h=256):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, h), nn.Linear(h, d)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x):
        return x + self.w2(torch.relu(self.w1(x)))


def load():
    with np.load(e59.cache_path("gutcore")) as d:
        feats = d["WLE_feats"].astype(np.float32)            # (frames, 5 views, 1024)
        patients = d["WLE_patient"].astype(str)
    frames = defaultdict(list)
    for i, p in enumerate(patients):
        frames[p].append(i)
    return feats, frames


def train(feats, frames, fit, arm, seed, device):
    """Projector snapshots at CHECKPOINTS steps."""
    rng = np.random.default_rng(seed)
    mu = feats[[i for k in fit for i in frames[k]], 0].mean(0)
    sd = feats[[i for k in fit for i in frames[k]], 0].std(0) + 1e-6
    X = torch.tensor((feats - mu) / sd, device=device)
    pool = [k for k in fit if len(frames[k]) >= 2] if arm == "same_patient" else list(fit)
    proj = Projector().to(device)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(proj.parameters(), lr=LR, weight_decay=1e-4)
    snaps = {}
    for step in range(1, max(CHECKPOINTS) + 1):
        batch = rng.choice(len(pool), size=min(BATCH, len(pool)), replace=False)
        a_idx, b_idx = [], []
        for j in batch:
            fr = frames[pool[j]]
            if arm == "same_patient":
                f1, f2 = rng.choice(fr, size=2, replace=False)
            else:
                f1 = f2 = rng.choice(fr)
            v1, v2 = rng.choice(np.arange(1, 5), size=2, replace=arm == "same_patient")
            a_idx.append((f1, v1))
            b_idx.append((f2, v2))
        a = X[[i for i, _ in a_idx], [v for _, v in a_idx]]
        b = X[[i for i, _ in b_idx], [v for _, v in b_idx]]
        za, zb = nn.functional.normalize(proj(a), dim=1), nn.functional.normalize(proj(b), dim=1)
        logits = za @ zb.T / TAU
        target = torch.arange(len(za), device=device)
        loss = (nn.functional.cross_entropy(logits, target) + nn.functional.cross_entropy(logits.T, target)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in CHECKPOINTS:
            snaps[step] = {k: v.detach().clone() for k, v in proj.state_dict().items()}
    return snaps, (mu, sd)


@torch.no_grad()
def project(feats, frames, keys, state, norm, device):
    mu, sd = norm
    proj = Projector().to(device)
    if state is not None:
        proj.load_state_dict(state)
    out = {}
    for k in keys:
        x = torch.tensor((feats[frames[k], 0] - mu) / sd, device=device)
        out[k] = proj(x).mean(0).cpu().numpy().astype(np.float64)
    return out


def head(P, fit, select, test, labels, n, seed):
    Xf, Xs, Xt = (np.stack([P[k] for k in part]) for part in (fit, select, test))
    yf, ys = np.array([labels[k] for k in fit]), np.array([labels[k] for k in select])
    sc = StandardScaler().fit(Xf)
    C = e94.choose_C(sc.transform(Xf), yf, sc.transform(Xs), ys, n, seed, (0.001, 0.01, 0.1, 1.0))
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed).fit(sc.transform(Xf), yf)
    sel = e54.bal_acc(ys, m.predict(sc.transform(Xs)), n)
    p = np.zeros((len(test), n))
    p[:, m.classes_] = m.predict_proba(sc.transform(Xt))
    return sel, p


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats, frames = load()
    tasks = ("binary", "subtype")
    for seed in e54.SEEDS:
        if all((OUT / "oof" / f"{a}__{t}__s{seed}.npz").exists() for a in ARMS for t in tasks):
            continue
        rows = {(a, t): [] for a in ARMS for t in tasks}
        splits = {t: list(screen.splits(t, seed)) for t in tasks}
        for fold in range(len(splits["binary"])):
            _, fit, select, test, _, _ = splits["binary"][fold]
            assert tuple(splits["subtype"][fold][1:4]) == (fit, select, test), "task folds differ"
            keys = fit + select + test
            for arm in ARMS:
                if arm == "identity":
                    mu = feats[[i for k in fit for i in frames[k]], 0].mean(0)
                    sd = feats[[i for k in fit for i in frames[k]], 0].std(0) + 1e-6
                    cands = {0: (None, (mu, sd))}
                else:
                    snaps, norm = train(feats, frames, fit, arm, seed * 100 + fold, device)
                    cands = {s: (st, norm) for s, st in snaps.items()}
                for t in tasks:
                    _, _, _, _, labels, paired = splits[t][fold]
                    n = len(screen.patient_classes(t))
                    best = None
                    for step, (state, norm) in cands.items():
                        P = project(feats, frames, keys, state, norm, device)
                        sel, p = head(P, fit, select, test, labels, n, seed)
                        if best is None or sel > best[0] + 1e-12:
                            best = (sel, step, p)
                    rows[(arm, t)].extend(zip(test, [fold] * len(test), [labels[k] for k in test],
                                              [k in paired for k in test], best[2]))
                    print(f"s{seed} fold {fold} {arm:12s} {t:7s}: step {best[1]} select bal {best[0]:.3f}", flush=True)
        for (a, t), data in rows.items():
            screen.save_oof(OUT, a, t, seed, data)
    for t in tasks:
        sources = {a: (lambda s, a=a, t=t: screen.read_oof(OUT / "oof" / f"{a}__{t}__s{s}.npz")) for a in ARMS}
        screen.compare(OUT / t, t, sources, [("same_patient", "identity"), ("same_image", "identity"),
                                             ("same_patient", "same_image")],
                       recall_classes=screen.patient_classes(t))
        with (OUT / t / "scores.csv").open() as fh:
            for r in csv.DictReader(fh):
                print(f"{t:8s} {r['population']:7s} {r['condition']:13s} bal {float(r['bal']):.3f} "
                      f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}] auroc {float(r['auroc']):.3f}")
        with (OUT / t / "versus.csv").open() as fh:
            for r in csv.DictReader(fh):
                if r["metric"] in ("bal", "auroc"):
                    print(f"  {r['population']:7s} {r['metric']:6s} {r['method']:13s} - {r['reference']:10s} "
                          f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")


if __name__ == "__main__":
    main()
