"""Flat and hierarchical subtype heads on frozen GutCore WLE + USFM EUS."""
from __future__ import annotations

import argparse
import importlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cadsel.fusion import SUBTYPES, FusionHead

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60 = screen.e54, screen.e60
OUT = screen.PROJECT_ROOT / "experiments/results/64_hierarchical_subtype"
CONDITIONS = ("flat_weighted_ce", "flat_balanced_softmax",
              "hierarchical_weighted_ce", "hierarchical_balanced_softmax")


class SubtypeHead(FusionHead):
    def __init__(self, dims, counts, hierarchical, balanced):
        super().__init__(dims, 7 if hierarchical else 5, modalities=e60.BOTH)
        self.register_buffer("counts", torch.as_tensor(counts, dtype=torch.float32))
        self.hierarchical = hierarchical
        self.balanced = balanced

    def forward(self, batch):
        logits = super().forward(batch)
        if not self.hierarchical or self.training:
            return logits
        binary, net, other = (part.log_softmax(dim=1) for part in logits.split((2, 2, 3), dim=1))
        return torch.cat((binary[:, :1] + net, binary[:, 1:] + other), dim=1)

    def classification_loss(self, logits, y, counts):
        if not len(y):
            return logits.sum() * 0
        if self.balanced:
            return F.cross_entropy(logits + counts.log(), y)
        return F.cross_entropy(logits, y, weight=counts.reciprocal())

    def loss(self, logits, y, _):
        if not self.hierarchical:
            return self.classification_loss(logits, y, self.counts)
        binary, net, other = logits.split((2, 2, 3), dim=1)
        is_net = y < 2
        binary_counts = torch.stack((self.counts[:2].sum(), self.counts[2:].sum()))
        return (self.classification_loss(binary, (~is_net).long(), binary_counts)
                + self.classification_loss(net[is_net], y[is_net], self.counts[:2])
                + self.classification_loss(other[~is_net], y[~is_net] - 2, self.counts[2:]))


def run(seed, device):
    if SUBTYPES != ["NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm"]:
        raise ValueError("Hierarchy requires the first two subtype labels to be NET grades")
    # The existing 60 gated control is the flat weighted-CE condition.
    ref = screen.frozen_oof("gated", "subtype", seed)
    images = e54.Features(e60.FEATURES["gutcore"](), device)
    rows = {c: [] for c in CONDITIONS[1:]}
    for fold, fit, select, test, labels, paired in screen.splits("subtype", seed):
        ytest = [labels[k] for k in test]
        paired_test = [k in paired for k in test]
        screen.verify_reference({k: v[ref["fold"] == fold] for k, v in ref.items()},
                                test, ytest, [fold] * len(test), paired_test)
        counts = np.bincount([labels[k] for k in fit], minlength=5)
        if not counts.all():
            raise ValueError(f"Missing fit class for seed {seed}, fold {fold}")
        for condition in rows:
            probs, _, info = e60.train(
                images, "gated", fit, select, test, labels, 5, seed, fold,
                head_factory=lambda dims, n, dev: SubtypeHead(
                    dims, counts, condition.startswith("hierarchical"), condition.endswith("balanced_softmax")
                ).to(dev),
            )
            rows[condition].extend(zip(test, [fold] * len(test), ytest, paired_test, probs))
            print(f"seed={seed} fold={fold} {condition} select={info['bal']:.4f}", flush=True)
    for condition, data in rows.items():
        screen.save_oof(OUT, condition, "subtype", seed, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=e54.SEEDS)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.report:
        for seed in (e54.SEEDS if args.seed is None else (args.seed,)):
            run(seed, torch.device(args.device))
    if args.report or args.seed is None:
        sources = {"flat_weighted_ce": lambda s: screen.frozen_oof("gated", "subtype", s)}
        sources.update({c: (lambda s, c=c: screen.read_oof(OUT / "oof" / f"{c}__subtype__s{s}.npz"))
                        for c in CONDITIONS[1:]})
        flat_ce, flat_bsm, hier_ce, hier_bsm = CONDITIONS
        screen.compare(OUT, "subtype", sources,
                       [(hier_ce, flat_ce), (hier_bsm, flat_bsm), (flat_bsm, flat_ce), (hier_bsm, hier_ce)],
                       recall_classes=("NET_G2",))


if __name__ == "__main__":
    main()
