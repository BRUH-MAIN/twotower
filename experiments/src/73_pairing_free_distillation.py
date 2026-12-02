"""Pairing-free class-prototype distillation from EUS into the WLE head (round-3 lead G6, 2026-11-29).

After PaGKD's group-level prototype distillation (Hu et al., AAAI 2026,
arXiv 2601.09209), which teaches a white-light classifier from NBI without
paired images. Here the frozen GutCore WLE head (60's ``wle_only`` head and
trainer) gets an extra loss: in each batch, the projected, L2-normalised mean
WLE embedding of each class present is classified against fixed EUS class
prototypes (InfoNCE, temperature 0.1, weight 0.5), which pulls each class
towards its own EUS prototype and away from the others. Prototypes are class
means of standardised patient-level EUS descriptors of the fold's fit patients
only (no select or test patient), from one of two teachers: frozen USFM
features (the 60 cache) or the 74 echogenicity features. At test time the
model is WLE-only, so it applies to all 641 patients, including the 220
without EUS.

    python -m experiments.src.73_pairing_free_distillation [--device cuda]
"""
from __future__ import annotations

import argparse
import importlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cadsel.fusion import FusionHead

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60, e49 = screen.e54, screen.e60, screen.e49
e74 = importlib.import_module("experiments.src.74_eus_echo_features")
OUT = screen.PROJECT_ROOT / "experiments/results/73_pairing_free_distillation"
LAMBDA, TAU = 0.5, 0.1


class ProtoDistillHead(nn.Module):
    def __init__(self, dims, n_classes, prototypes: torch.Tensor):
        super().__init__()
        self.fh = FusionHead({"WLE": dims["WLE"]}, n_classes, fusion="gated", film=False, modalities=["WLE"])
        self.proj = nn.Linear(e60.HIDDEN, prototypes.shape[1])
        self.register_buffer("prototypes", F.normalize(prototypes, dim=1))

    def forward(self, batch):
        z = self.fh.encoders["WLE"](self.fh.pools["WLE"](batch["WLE"], batch["WLE_mask"]))
        logits = self.fh.classifier(z)
        return (logits, z) if self.training else logits

    def loss(self, out, y, weight):
        logits, z = out
        ce = F.cross_entropy(logits, y, weight=weight)
        q = F.normalize(self.proj(z), dim=1)
        present = torch.unique(y)
        means = F.normalize(torch.stack([q[y == c].mean(0) for c in present]), dim=1)
        proto = F.cross_entropy(means @ self.prototypes.T / TAU, present)
        return ce + LAMBDA * proto


def teachers():
    with np.load(e60.FEATURES["gutcore"](), allow_pickle=False) as d:
        pats, x = d["EUS_patient"].astype(str), d["EUS_feats"][:, 0].astype(np.float64)    # eval view
    usfm = {k: x[pats == k].mean(0) for k in np.unique(pats)}
    return {"usfm": usfm, "echo": e74.patient_features()}


def prototypes(feats: dict, fit, labels, n_classes, device):
    keys = [k for k in fit if k in feats]
    X = np.stack([feats[k] for k in keys])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    y = np.array([labels[k] for k in keys])
    P = np.stack([Z[y == c].mean(0) if (y == c).any() else np.zeros(Z.shape[1]) for c in range(n_classes)])
    return torch.tensor(P, dtype=torch.float32, device=device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    feats = e54.Features(e60.FEATURES["gutcore"](), device, modalities=("WLE",))
    teach = teachers()
    for task in e49.TASKS:
        n_classes = len(screen.patient_classes(task))
        for name, tfeats in teach.items():
            for seed in e54.SEEDS:
                if (OUT / "oof" / f"pkd_{name}__{task}__s{seed}.npz").exists():
                    continue
                ref = screen.frozen_oof("wle_only", task, seed)
                rows = []
                for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                    idx = ref["fold"] == fold
                    screen.verify_reference({k: v[idx] for k, v in ref.items()}, test, [labels[k] for k in test],
                                            [fold] * len(test), [k in paired for k in test])
                    P = prototypes(tfeats, fit, labels, n_classes, device)
                    probs, _, info = e60.train(feats, "wle_only", fit, select, test, labels, n_classes, seed, fold,
                                               head_factory=lambda dims, n, dev, P=P: ProtoDistillHead(dims, n, P).to(dev))
                    rows.extend(zip(test, [fold] * len(test), [labels[k] for k in test],
                                    [k in paired for k in test], probs))
                    print(f"{task} {name} seed={seed} fold={fold}: select bal {info['bal']:.4f}", flush=True)
                screen.save_oof(OUT, f"pkd_{name}", task, seed, rows)
    for task in e49.TASKS:
        screen.compare(OUT / task, task, {
            "wle_only": lambda s: screen.frozen_oof("wle_only", task, s),
            "pkd_usfm": lambda s: screen.read_oof(OUT / "oof" / f"pkd_usfm__{task}__s{s}.npz"),
            "pkd_echo": lambda s: screen.read_oof(OUT / "oof" / f"pkd_echo__{task}__s{s}.npz"),
        }, [("pkd_usfm", "wle_only"), ("pkd_echo", "wle_only")])


if __name__ == "__main__":
    main()
