"""Fold-local DIET-CP on CAD-SEL WLE images followed by the frozen WLE head.

The encoder learns frame identity on unlabeled fit-patient images (up to 1,000
per fold). Select and test frames only enter a frozen encoder in eval mode.
Both tasks share the same fold encoder, since the partitions are task
independent. Both arms use the same feature views and nested head training.

``--backbone gutcore_vitl14`` (2026-11-29, Claude) runs the same recipe on the
GI-endoscopy-pretrained GutCore ViT-L/14 at 224 px (needs CADSEL_GUTCORE_SRC
and CADSEL_GUTCORE_WEIGHTS; see cadsel.joint_fusion_model). Its outputs go to
``gutcore_epochs<N>/`` and its unadapted baseline to ``gutcore_wle_base.npz``;
the default DINOv3 paths are unchanged.
"""
from __future__ import annotations

import argparse
import importlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from cadsel.external_datasets import get_spec
from cadsel.joint_fusion_data import _lesion_crop
from cadsel.joint_fusion_model import TOWERS, build_tower, dinov3_blocks, tower_normalizers

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60 = screen.e54, screen.e60
BACKBONE = "dinov3_vits16"          # --backbone overrides it
BACKBONES = ("dinov3_vits16", "gutcore_vitl14")


def tower_blocks(tower):
    """Transformer blocks of a 34 tower: GutCore's DinoVisionTransformer keeps them
    at ``.blocks``; the Hugging Face DINOv3 wrapper at ``dinov3_blocks(.model)``."""
    return tower.blocks if hasattr(tower, "blocks") else dinov3_blocks(tower.model)
OUT = screen.PROJECT_ROOT / "experiments/results/68_diet_cp"


class IdentityViews(Dataset):
    def __init__(self, frames):
        self.crops = []
        for sample in frames:
            with Image.open(sample.image) as raw:
                self.crops.append(_lesion_crop(raw.convert("RGB"), sample))
        self.aug = T.Compose([
            T.RandomResizedCrop(224, antialias=True), T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(.4, .4, .4, .2)], p=.3),
            T.RandomGrayscale(p=.2), T.RandomApply([T.GaussianBlur(3, (1., 2.))], p=.2),
            T.PILToTensor(),
        ])

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, index):
        return self.aug(self.crops[index]), index


def pretrain(tower, frames, normalizer, device, seed, epochs, workers):
    loader = DataLoader(IdentityViews(frames), batch_size=32, shuffle=True, num_workers=workers,
                        persistent_workers=workers > 0, generator=torch.Generator().manual_seed(seed),
                        pin_memory=device.type == "cuda")
    head = nn.Linear(TOWERS[BACKBONE][0], len(frames)).to(device)
    # The existing builder's partial policy also includes the final norm.
    # The DIET-CP recipe updates only the last two blocks and the identity head.
    params = list(tower_blocks(tower)[-2:].parameters())
    tower.requires_grad_(False)
    opt = torch.optim.AdamW([*head.parameters(), *params], lr=1e-4, weight_decay=.05)
    total_steps = epochs * len(loader)
    warmup_steps = max(1, math.ceil(.1 * total_steps))

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(epochs):
        started = time.monotonic()
        if epoch == math.ceil(.05 * epochs):
            for param in params:
                param.requires_grad_(True)
        tower.train()
        loss_sum = 0.
        for images, indices in loader:
            images = normalizer(images.to(device, non_blocking=True).float())
            indices = indices.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = nn.functional.cross_entropy(head(tower(images)), indices)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.detach())
        mean_loss = loss_sum / len(loader)
        if not math.isfinite(mean_loss):
            raise ValueError("Non-finite DIET-CP loss")
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"  diet epoch {epoch + 1}/{epochs} identity_ce={mean_loss:.4f} "
                  f"({time.monotonic() - started:.1f}s)", flush=True)


@torch.no_grad()
def extract(path, tower, samples, normalizer, device, workers):
    if path.is_file():
        return
    tower.eval()
    loader = DataLoader(e54.FrameViews(samples, 4), batch_size=12, num_workers=workers)
    features = []
    for views in loader:
        b, v = views.shape[:2]
        x = normalizer(views.flatten(0, 1).to(device).float())
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            feats = tower(x)
        features.append(feats.float().reshape(b, v, -1).cpu().numpy().astype(np.float16))
    tmp = path.with_suffix(".new.npz")
    np.savez(tmp, WLE_feats=np.concatenate(features), WLE_patient=[s.patient_key for s in samples])
    tmp.replace(path)


def run(seed, epochs, device, workers, max_folds, out, baseline_only):
    samples = sorted((s for s in get_spec("cadsel").manifest() if s.modality == "WLE"), key=lambda s: s.image)
    normalizer = tower_normalizers(BACKBONE, ["WLE"])["WLE"]
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    baseline = out.parent / f"{BACKBONE.split('_')[0]}_wle_base.npz"
    if not baseline.exists():
        tower = build_tower(BACKBONE, "partial", 2).to(device)
        extract(baseline, tower, samples, normalizer, device, workers)
        del tower
    if baseline_only:
        return
    arms = ("base", "diet")
    rows = {(task, arm): [] for task in screen.e49.TASKS for arm in arms}
    all_splits = [list(screen.splits(task, seed)) for task in screen.e49.TASKS]
    for binary, subtype in zip(*all_splits):
        fold, fit, select, test, _, paired = binary
        if fold >= max_folds:
            break
        if binary[:4] != subtype[:4]:
            raise ValueError("Tasks differ in fold membership")
        adapted = cache / f"diet_s{seed}_fold{fold}.npz"
        if not adapted.exists():
            torch.manual_seed(seed * 100 + fold)
            fit_keys = set(fit)
            unlabeled = [s for s in samples if s.patient_key in fit_keys]
            generator = np.random.default_rng(seed * 100 + fold)
            picked = generator.choice(len(unlabeled), min(1000, len(unlabeled)), replace=False)
            print(f"seed={seed} fold={fold}: DIET-CP on {len(picked)} WLE fit frames", flush=True)
            tower = build_tower(BACKBONE, "partial", 2).to(device)
            pretrain(tower, [unlabeled[i] for i in picked], normalizer, device, seed * 100 + fold, epochs, workers)
            extract(adapted, tower, samples, normalizer, device, workers)
            del tower
        for arm, path in zip(arms, (baseline, adapted)):
            feats = e54.Features(path, device, modalities=("WLE",))
            for task, split in zip(screen.e49.TASKS, (binary, subtype)):
                labels = split[4]
                ytest = [labels[k] for k in test]
                probs, _, info = e60.train(feats, "wle_only", fit, select, test, labels,
                                          len(screen.patient_classes(task)), seed, fold)
                rows[task, arm].extend(zip(test, [fold] * len(test), ytest, [k in paired for k in test], probs))
                print(f"seed={seed} fold={fold} {task} {arm}: select_bal={info['bal']:.4f}", flush=True)
            del feats
    if max_folds == e54.N_FOLDS:
        for (task, arm), data in rows.items():
            screen.save_oof(out, arm, task, seed, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=e54.SEEDS, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--max-folds", type=int, choices=range(1, e54.N_FOLDS + 1), default=e54.N_FOLDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--backbone", choices=BACKBONES, default="dinov3_vits16")
    args = parser.parse_args()
    globals()["BACKBONE"] = args.backbone
    if args.epochs < 2:
        parser.error("--epochs needs at least two epochs to check the encoder update")
    out = args.out / f"{'' if args.backbone == 'dinov3_vits16' else 'gutcore_'}epochs{args.epochs}"
    torch.set_num_threads(1)
    if args.report:
        for task in screen.e49.TASKS:
            sources = {c: (lambda s, c=c: screen.read_oof(out / "oof" / f"{c}__{task}__s{s}.npz"))
                       for c in ("base", "diet")}
            screen.compare(out / task, task, sources, [("diet", "base")])
    else:
        run(args.seed, args.epochs, torch.device(args.device), args.workers, args.max_folds, out, args.baseline_only)


if __name__ == "__main__":
    main()
