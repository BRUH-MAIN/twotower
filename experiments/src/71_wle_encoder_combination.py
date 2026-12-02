"""Combine two WLE encoders, GutCore and DINOv3 (round-3 lead G3, 2026-11-29, Claude).

Ensembles of pathology foundation models beat the best single model (ELF,
arXiv 2508.16085; MIDOG 2025, arXiv 2509.02591). Here, with the 59/60 frozen
caches (same frames, same 5 views):

  * ``concat``: one WLE head (60's ``wle_only`` trainer) on [GutCore, DINOv3]
    frame descriptors, each part divided by its mean L2 norm over all WLE
    frames (one label-free scalar per encoder, so neither dominates);
  * ``late_frozen``: the mean of the two frozen WLE heads' probabilities;
  * fine-tuned: ``late_finetuned``, the mean of the fine-tuned GutCore and
    DINOv3 WLE models (34 runs, 3 seeds each).
Each is compared with GutCore alone (paired bootstrap, Holm per panel).

    python -m experiments.src.71_wle_encoder_combination train [--device cuda]
    python -m experiments.src.71_wle_encoder_combination report
"""
from __future__ import annotations

import argparse
import importlib

import numpy as np
import torch

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60 = screen.e54, screen.e60
OUT = screen.PROJECT_ROOT / "experiments/results/71_wle_encoder_combination"
CACHE = e54.CACHE_DIR / "features__gutcore_vitl14+dinov3_vits16__WLE__lesioncrop__v4.npz"


def build_cache():
    if CACHE.exists():
        return
    parts = []
    with np.load(e60.FEATURES["gutcore"](), allow_pickle=False) as g, \
            np.load(e60.FEATURES["dinov3"](), allow_pickle=False) as d:
        for col in ("WLE_patient", "WLE_image"):
            if not np.array_equal(g[col], d[col]):
                raise ValueError(f"The GutCore and DINOv3 caches disagree on {col}")
        if g["WLE_feats"].shape[:2] != d["WLE_feats"].shape[:2]:
            raise ValueError("The caches have different frame or view counts")
        for x in (g["WLE_feats"], d["WLE_feats"]):
            x = x.astype(np.float32)
            parts.append(x / np.linalg.norm(x, axis=-1).mean())
        tmp = CACHE.with_suffix(".tmp.npz")
        np.savez(tmp, WLE_feats=np.concatenate(parts, axis=-1).astype(np.float16),
                 WLE_patient=g["WLE_patient"], WLE_image=g["WLE_image"])
    tmp.replace(CACHE)
    print(f"wrote {CACHE.name}: {parts[0].shape[-1]} + {parts[1].shape[-1]} dimensions", flush=True)


def train(device):
    build_cache()
    feats = e54.Features(CACHE, device, modalities=("WLE",))
    for task in screen.e49.TASKS:
        n_classes = len(screen.patient_classes(task))
        for seed in e54.SEEDS:
            if (OUT / "oof" / f"concat__{task}__s{seed}.npz").exists():
                continue
            ref = screen.frozen_oof("wle_only", task, seed)
            rows = []
            for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                idx = ref["fold"] == fold
                screen.verify_reference({k: v[idx] for k, v in ref.items()}, test, [labels[k] for k in test],
                                        [fold] * len(test), [k in paired for k in test])
                probs, _, info = e60.train(feats, "wle_only", fit, select, test, labels, n_classes, seed, fold)
                rows.extend(zip(test, [fold] * len(test), [labels[k] for k in test], [k in paired for k in test],
                                probs))
                print(f"{task} seed={seed} fold={fold}: select bal {info['bal']:.4f}", flush=True)
            screen.save_oof(OUT, "concat", task, seed, rows)


def report():
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("dinov3_vits16", "usfm_vitb16", "gutcore_vitl14"))
    for task in screen.e49.TASKS:
        def frozen(features, seed):
            return screen.read_oof(e60.RESULTS / features / "oof" / f"wle_only__{task}__s{seed}.npz")

        def late_frozen(seed):
            g, d = frozen("gutcore", seed), frozen("dinov3", seed)
            for col in ("patient_key", "y", "fold", "paired"):
                if not np.array_equal(g[col], d[col]):
                    raise ValueError(f"Frozen GutCore and DINOv3 OOFs disagree on {col}")
            return dict(g, probs=(g["probs"] + d["probs"]) / 2)

        screen.compare(OUT / "frozen" / task, task, {
            "gutcore": lambda s: frozen("gutcore", s), "dinov3": lambda s: frozen("dinov3", s),
            "concat": lambda s: screen.read_oof(OUT / "oof" / f"concat__{task}__s{s}.npz"),
            "late_frozen": late_frozen,
        }, [("concat", "gutcore"), ("late_frozen", "gutcore")])

        gated = groups["mixed_usfm_vitb16", "dinov3_vits16", task]
        ft_g, ft_d = groups["wle_model", "gutcore_vitl14", task], groups["wle_model", "dinov3_vits16", task]

        def ft(run, seed, probs=None):
            if not np.array_equal(gated[seed]["patient_key"], run["patient_key"]):
                raise ValueError(f"Paired-population index changes for {task}, s{seed}")
            return {"patient_key": run["patient_key"], "fold": run["fold"], "y": run["y"],
                    "paired": gated[seed]["paired"], "probs": run["probs_fused"] if probs is None else probs}

        def ft_late(seed):
            g, d = ft_g[seed], ft_d[seed]
            for col in ("patient_key", "y", "fold"):
                if not np.array_equal(g[col], d[col]):
                    raise ValueError(f"Fine-tuned GutCore and DINOv3 runs disagree on {col}")
            return ft(g, seed, (g["probs_fused"] + d["probs_fused"]) / 2)

        screen.compare(OUT / "finetuned" / task, task, {
            "gutcore_ft": lambda s: ft(ft_g[s], s), "dinov3_ft": lambda s: ft(ft_d[s], s),
            "late_finetuned": ft_late}, [("late_finetuned", "gutcore_ft")])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("train", "report"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    train(torch.device(args.device)) if args.step == "train" else report()


if __name__ == "__main__":
    main()
