"""Attention pooling vs mean pooling over frames (experiment 87, Claude, 2026-12-05/06).

Question (user): is the attention on each backbone's output needed? The two-tower model pools each
modality's frames (up to 4 per patient) with ABMIL attention pooling (``cadsel.fusion.AttentionPool``)
before the encoder and the gated fusion. The ablation replaces it with a plain mean over the real frames
(``AttentionPool(mode="mean")``; the scoring MLP is still built, unused, so every other parameter starts
exactly as in the attention model of the same seed).

1. ``frozen``: frozen GutCore WLE + USFM EUS features (59's cache), heads trained with 55's ``train_head``
   exactly as 59 does, for WLE only, EUS only and the gated two-tower; the attention arm must reproduce
   59's stored heads. Runs on the laptop.
2. ``finetuned``: the headline recipe fine-tuned with ``34 --pool mean`` (run tag ``__poolmean``): GutCore
   WLE only, USFM EUS only, and the two-tower warm-started from those two (cluster round 8), against the
   attention runs of the same recipe (51 conditions ``wle_model``, ``eus_model``, ``mixed_usfm_vitb16`` vs
   their ``_poolmean`` versions).

Both: nested patient-level 5-fold CV, 20% inner select split, seeds 42/123/7, 3-seed ensembles, paired
patient bootstrap, Holm per panel (WLE only + two-tower on all patients; EUS only on EUS patients), rectal
patients reported. Subtype also reports NET G2 recall.

    python -m experiments.src.87_mean_pooling frozen [--device cuda]
    python -m experiments.src.87_mean_pooling finetuned
"""
from __future__ import annotations

import argparse
import functools
import importlib
import json
import time

import numpy as np
import torch

from cadsel.data import patient_level_folds, patient_level_split
from cadsel.external_datasets import get_spec

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54 = importlib.import_module("experiments.src.54_fusion_operator_screen")
e55 = importlib.import_module("experiments.src.55_leads_screen")
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
OUT = screen.PROJECT_ROOT / "experiments/results/87_mean_pooling"
POOLS = ("attention", "mean")
FROZEN = {"wle_only": ["WLE"], "eus_only": ["EUS"], "gated": ["WLE", "EUS"]}


def _splits(seed):
    spec = get_spec("cadsel")
    samples = spec.manifest()
    folds = patient_level_folds(samples, n_folds=e54.N_FOLDS, seed=seed, strata_key=spec.strata_key)
    for k, (outer, test) in enumerate(folds):
        fit, sel = patient_level_split(outer, val_fraction=e54.INNER, seed=seed + 1000 + k, strata_key=spec.strata_key)
        yield k, *(sorted({s.patient_key for s in part}) for part in (fit, sel, test))


def frozen(device):
    spec = get_spec("cadsel")
    subtype = {s.patient_key: s.subtype for s in spec.manifest()}
    feats = e54.Features(e59.cache_path("gutcore"), device)
    out = OUT / "frozen" / "oof"
    out.mkdir(parents=True, exist_ok=True)
    original = e55.FusionHead
    for task in e54.exp49.TASKS:
        classes = spec.classes(task)
        labels = {k: classes.index(spec.label_of(st, task)) for k, st in subtype.items()}
        for seed in e54.SEEDS:
            splits = list(_splits(seed))
            for cond, mods in FROZEN.items():
                for pool in POOLS:
                    path = out / f"{pool}__{cond}__{task}__s{seed}.npz"
                    if path.exists():
                        continue
                    e55.FusionHead = functools.partial(original, pool=pool)
                    try:
                        has = lambda p: any(p in feats.frames[m] for m in mods)  # noqa: E731
                        t0, rows, info = time.time(), [], []
                        for k, fit, sel, test in splits:
                            fit, sel, test = ([p for p in part if has(p)] for part in (fit, sel, test))
                            probs, _, best = e55.train_head(feats, mods, "gated", "wce", False, fit, sel, test,
                                                            labels, len(classes), seed, k)
                            paired = [all(p in feats.frames[m] for m in ("WLE", "EUS")) for p in test]
                            rows += list(zip(test, [k] * len(test), [labels[p] for p in test], paired, probs))
                            info.append({"fold": k, **best})
                    finally:
                        e55.FusionHead = original
                    screen.save_oof(OUT / "frozen", f"{pool}__{cond}", task, seed, rows)
                    path.with_suffix(".json").write_text(json.dumps(info, default=float))
                    run = screen.read_oof(path)
                    bal = e54.bal_acc(run["y"], run["probs"].argmax(1), len(classes))
                    print(f"[{task} s{seed}] {pool:9s} {cond:8s} bal={bal:.4f} ({time.time() - t0:.0f}s)", flush=True)
    check_reproduces_59()
    for task in e54.exp49.TASKS:
        src = lambda name: lambda s: screen.read_oof(out / f"{name}__{task}__s{s}.npz")  # noqa: E731
        recall = ("NET_G2",) if task == "subtype" else ()
        screen.compare(OUT / "frozen" / "wle_gated" / task, task,
                       {f"{p}_{c}": src(f"{p}__{c}") for c in ("wle_only", "gated") for p in POOLS},
                       [("mean_wle_only", "attention_wle_only"), ("mean_gated", "attention_gated")],
                       recall_classes=recall)
        screen.compare(OUT / "frozen" / "eus" / task, task, {f"{p}_eus_only": src(f"{p}__eus_only") for p in POOLS},
                       [("mean_eus_only", "attention_eus_only")], populations=("eus", "rectum"),
                       recall_classes=recall)


def check_reproduces_59():
    """The attention arm is 59's GutCore + USFM heads retrained: same probabilities up to float noise."""
    worst, n = 0.0, 0
    for task in e54.exp49.TASKS:
        for seed in e54.SEEDS:
            for cond in FROZEN:
                ref = e59.RESULTS / "gutcore" / "oof" / f"{cond}__{task}__s{seed}.npz"
                if not ref.exists():
                    continue
                a = screen.read_oof(OUT / "frozen" / "oof" / f"attention__{cond}__{task}__s{seed}.npz")
                with np.load(ref) as d:
                    order = np.argsort(d["patient_key"])
                    keys, probs = d["patient_key"][order], d["probs"][order]
                if not np.array_equal(keys, a["patient_key"]):
                    raise ValueError(f"87 attention {cond} {task} s{seed} covers other patients than 59")
                worst, n = max(worst, float(np.abs(probs - a["probs"]).max())), n + 1
    print(f"attention arm vs 59's stored heads: {n} archives, max |dp| = {worst:.2e}", flush=True)
    if n == 0 or worst > 1e-4:
        raise SystemExit("87's attention arm does not reproduce 59")


def finetuned():
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("gutcore_vitl14", "usfm_vitb16"))
    for task in e54.exp49.TASKS:
        def arm(condition, backbone):
            runs = groups.get((condition, backbone, task), {})
            if len(runs) != 3:
                raise SystemExit(f"{condition} {backbone} {task}: {len(runs)} of 3 seeds")
            return runs

        arms = {"attention_wle": arm("wle_model", "gutcore_vitl14"), "mean_wle": arm("wle_model_poolmean", "gutcore_vitl14"),
                "attention_mixed": arm("mixed_usfm_vitb16", "gutcore_vitl14"),
                "mean_mixed": arm("mixed_usfm_vitb16_poolmean", "gutcore_vitl14")}
        eus = {"attention_eus": arm("eus_model", "usfm_vitb16"), "mean_eus": arm("eus_model_poolmean", "usfm_vitb16")}
        paired = arms["attention_mixed"]

        def source(name, seed):
            run = arms[name][seed]
            p = paired[seed]["paired"]
            if not np.array_equal(paired[seed]["patient_key"], run["patient_key"]):
                raise ValueError(f"{name} covers other patients than the attention two-tower ({task}, {seed})")
            if name.endswith("_mixed") and not np.array_equal(run["paired"], p):
                raise ValueError(f"EUS availability differs for {name} ({task}, {seed})")
            return {"patient_key": run["patient_key"], "fold": run["fold"], "y": run["y"], "paired": p,
                    "probs": run["probs_fused"]}

        def eus_source(name, seed):
            run = eus[name][seed]
            if not np.array_equal(eus["attention_eus"][seed]["patient_key"], run["patient_key"]):
                raise ValueError(f"{name} covers other EUS patients ({task}, {seed})")
            return {"patient_key": run["patient_key"], "fold": run["fold"], "y": run["y"],
                    "paired": np.ones(len(run["y"]), bool), "probs": run["probs_fused"]}

        recall = ("NET_G2",) if task == "subtype" else ()
        screen.compare(OUT / "finetuned" / "wle_mixed" / task, task,
                       {n: (lambda n: lambda s: source(n, s))(n) for n in arms},
                       [("mean_wle", "attention_wle"), ("mean_mixed", "attention_mixed")], recall_classes=recall)
        screen.compare(OUT / "finetuned" / "eus" / task, task,
                       {n: (lambda n: lambda s: eus_source(n, s))(n) for n in eus},
                       [("mean_eus", "attention_eus")], populations=("eus", "rectum"), recall_classes=recall)
        print(f"87 finetuned {task}: written", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("frozen", "finetuned"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.step == "frozen":
        frozen(torch.device(args.device))
    else:
        finetuned()


if __name__ == "__main__":
    main()
