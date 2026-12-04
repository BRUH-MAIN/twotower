"""Screen frozen EUS towers with more context and keep the GutCore WLE arm fixed."""
from __future__ import annotations

import argparse
import csv
import importlib
from cadsel.portable_lock import LOCK_EX, flock
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cadsel.joint_fusion_model import build_tower, tower_normalizers

e67 = importlib.import_module("experiments.src.67_ultrasound_tower_screen")
screen, e54, e60 = e67.screen, e67.e54, e67.e60
OUT = screen.PROJECT_ROOT / "experiments/results/76_eus_context_crop"
CACHE = screen.PROJECT_ROOT / "external_data/76_eus_context_crop"
ENCODERS = ("usfm", "urfm")
PADDING = {"pad05": 0.5, "pad10": 1.0, "whole": None}
VIEWS = (*PADDING, "tight_plus_pad05")


def cache_path(encoder, view):
    return CACHE / f"{encoder}_{view}_v4.npz"


def tight_path(encoder):
    return e60.FEATURES["gutcore"]() if encoder == "usfm" else e67.cache_path("urfm")


def save_cache(path, tight, features):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, EUS_feats=features, **{key: tight[key] for key in ("EUS_patient", "WLE_patient", "WLE_feats")})
    tmp.replace(path)


@torch.no_grad()
def extract(encoder, weights, device, smoke):
    CACHE.mkdir(parents=True, exist_ok=True)
    if not smoke and all(cache_path(encoder, view).is_file() for view in VIEWS):
        print(encoder, "all context caches already present", flush=True)
        return
    spec = screen.get_spec("cadsel")
    frames = sorted((s for s in spec.manifest() if s.modality == "EUS"), key=lambda s: s.image)
    if encoder == "usfm":
        tower = build_tower("usfm_vitb16", "partial")
        normalizer = tower_normalizers("usfm_vitb16", ["EUS"], spec.modality_stats())["EUS"]
    else:
        tower = e67.mae_encoder(weights, pool="avg")
        mean, std = [torch.tensor(v, device=device)[None, :, None, None] for v in e60.e59.IMAGENET]
        def normalizer(x):
            return (x / 255 - mean) / std
    tower.eval().to(device)
    patients = np.array([s.patient_key for s in frames])
    with np.load(tight_path(encoder), allow_pickle=False) as data:
        tight = {k: data[k] for k in data.files}
    if not np.array_equal(patients, tight["EUS_patient"]):
        raise ValueError("EUS frame ordering differs from the existing tight-crop cache")
    if "EUS_image" in tight and not np.array_equal([Path(s.image).name for s in frames], tight["EUS_image"]):
        raise ValueError("EUS frame names differ from the existing tight-crop cache")
    for view, pad in PADDING.items():
        path = cache_path(encoder, view)
        if path.exists() and not smoke:
            continue
        loader = DataLoader(e54.FrameViews(frames, 4, pad_frac=pad), batch_size=12, num_workers=2)
        features = []
        for batch in loader:
            n, v = batch.shape[:2]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = tower(normalizer(batch.flatten(0, 1).to(device).float()))
            f = z.float().cpu().numpy().reshape(n, v, -1).astype(np.float16)
            if not np.isfinite(f).all():
                raise ValueError(f"Nonfinite {encoder} descriptor at {view}")
            if smoke:
                print(encoder, view, f.shape, flush=True)
                break
            features.append(f)
        if not smoke:
            save_cache(path, tight, np.concatenate(features))
            print(encoder, view, len(frames), "frames", flush=True)
    if not smoke:
        with np.load(cache_path(encoder, "pad05"), allow_pickle=False) as broad:
            both = np.concatenate((tight["EUS_feats"], broad["EUS_feats"]), axis=-1)
        save_cache(cache_path(encoder, "tight_plus_pad05"), tight, both)


def report():
    for task in screen.e49.TASKS:
        for arms, name, pops in [
            (("eus_only",), "eus_only", ("eus", "rectum")),
            (("gated", "late_avg"), "fusion", screen.e49.POPULATIONS),
        ]:
            sources = {}
            comparisons = []
            for encoder in ENCODERS:
                for arm in arms:
                    ref = f"{encoder}_tight_{arm}"
                    sources[ref] = lambda seed, e=encoder, a=arm: screen.read_oof(
                        OUT / f"{e}_tight" / "oof" / f"{a}__{task}__s{seed}.npz")
                    for view in VIEWS:
                        method = f"{encoder}_{view}_{arm}"
                        sources[method] = lambda seed, e=encoder, v=view, a=arm: screen.read_oof(
                            OUT / f"{e}_{v}" / "oof" / f"{a}__{task}__s{seed}.npz")
                        comparisons.append((method, ref))
            screen.compare(OUT / name / task, task, sources, comparisons, populations=pops)
    followup()


def followup():
    # The screen triggers this follow-up, so its results are exploratory.
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    e74 = importlib.import_module("experiments.src.74_eus_echo_features")
    groups = e51.load_conditions(("gutcore_vitl14", "usfm_vitb16"))
    for task in screen.e49.TASKS:
        qualifying = set()
        for scope in ("eus_only", "fusion"):
            with (OUT / scope / task / "versus.csv").open() as f:
                for r in csv.DictReader(f):
                    if float(r["delta"]) > 0 and float(r["p_holm"]) < .05:
                        arm = next(suffix for suffix in ("_eus_only", "_gated", "_late_avg")
                                   if r["method"].endswith(suffix))
                        qualifying.add(r["method"].removesuffix(arm))
        if not qualifying:
            print(task, "no context gain reached Holm p < 0.05", flush=True)
            continue

        def late(seed, case, with_echo):
            echo = screen.read_oof(e74.OUT / "oof" / f"echo_only__{task}__s{seed}.npz")
            keys = echo["patient_key"]
            wle = groups["wle_model", "gutcore_vitl14", task][seed]
            pos = np.searchsorted(wle["patient_key"], keys)
            if not all(np.array_equal(wle[k][pos], echo[k]) for k in ("patient_key", "y", "fold")):
                raise ValueError("Fine-tuned WLE does not match the context EUS folds")
            if case == "usfm_ft":
                run = groups["eus_model", "usfm_vitb16", task][seed]
                eus = dict(run, probs=run["probs_fused"])
            else:
                eus = screen.read_oof(OUT / case / "oof" / f"eus_only__{task}__s{seed}.npz")
            if not all(np.array_equal(eus[k], echo[k]) for k in ("patient_key", "y", "fold")):
                raise ValueError("EUS predictions do not match the echo folds")
            parts = [wle["probs_fused"][pos], eus["probs"]]
            if with_echo:
                parts.append(echo["probs"])
            return dict(echo, probs=np.mean(parts, axis=0))

        names = ["usfm_ft", *sorted(qualifying)]
        sources = {f"{case}_{ar}": (lambda s, c=case, echo=ar == "echo": late(s, c, echo))
                   for case in names for ar in ("late", "echo")}
        contrasts = [(f"{case}_{a}", f"usfm_ft_{a}") for case in sorted(qualifying) for a in ("late", "echo")]
        screen.compare(OUT / "fteus_followup" / task, task, sources, contrasts, populations=("eus", "rectum"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "train", "report"))
    parser.add_argument("--encoder", choices=ENCODERS)
    parser.add_argument("--weights", type=Path, default=e67.CACHE / "URFM-ViT-B16-encoder.pth")
    parser.add_argument("--view", choices=("tight", *VIEWS))
    parser.add_argument("--seed", type=int, choices=e54.SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if args.step == "report":
        report()
        return
    if args.encoder is None:
        parser.error("choose an encoder")
    if args.step == "extract":
        extract(args.encoder, args.weights, device, args.smoke)
    else:
        if args.seed is None or args.view is None:
            parser.error("training requires a seed and a view")
        name = f"{args.encoder}_{args.view}"
        feature_path = tight_path(args.encoder) if args.view == "tight" else cache_path(args.encoder, args.view)
        with (CACHE / f"{name}-s{args.seed}.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            e67.run(name, args.seed, device, feature_path=feature_path, out=OUT / name)


if __name__ == "__main__":
    main()
