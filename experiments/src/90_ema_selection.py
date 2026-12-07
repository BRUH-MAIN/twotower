"""Selection on an exponential moving average of the weights (weight-editing lead 4, 2026-12-07, Claude).

User: "start a new research on our project, mainly with the field of model weight editing";
lead 4 of the weight-editing scan (HANDOFF, logs/weight-editing-2026-12-06/).

The headline recipe, retrained with ``34 --ema 0.99`` (run tag ``__ema0.99``): 34 keeps an EMA of
the trainable weights (decay 0.99 per optimizer step, a half-life of about 1.4 epochs at ~51 steps per
epoch) and evaluates the select split, steps the LR plateau, early-stops and saves fold<k>_best.pt on
the averaged weights; training continues on the live weights. Within the 5-fold CV this is the one
form of weight averaging that needs no new split: cross-seed soups would leak, because the outer
folds depend on the seed. Three arms against the same recipe without EMA (51 conditions):
GutCore WLE only (wle_model_ema vs wle_model), USFM EUS only (eus_model_ema vs eus_model), and the
two-tower warm-started from those two (mixed_usfm_vitb16_ema vs mixed_usfm_vitb16; the EMA two-tower
starts from the EMA single runs).

Nested patient-level 5-fold CV, 20% inner select split, seeds 42/123/7, 3-seed ensembles, paired
patient bootstrap, Holm per panel (WLE only + two-tower on all patients; EUS only on EUS patients),
rectal patients reported. Subtype also reports NET G2 recall.

    python -m experiments.src.90_ema_selection
"""
from __future__ import annotations

import importlib

import numpy as np

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e49 = screen.e49
OUT = screen.PROJECT_ROOT / "experiments/results/90_ema_selection"


def main():
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("gutcore_vitl14", "usfm_vitb16"))
    for task in e49.TASKS:
        def arm(condition, backbone):
            runs = groups.get((condition, backbone, task), {})
            if len(runs) != 3:
                raise SystemExit(f"{condition} {backbone} {task}: {len(runs)} of 3 seeds")
            return runs

        arms = {"wle": arm("wle_model", "gutcore_vitl14"), "ema_wle": arm("wle_model_ema", "gutcore_vitl14"),
                "mixed": arm("mixed_usfm_vitb16", "gutcore_vitl14"),
                "ema_mixed": arm("mixed_usfm_vitb16_ema", "gutcore_vitl14")}
        eus = {"eus": arm("eus_model", "usfm_vitb16"), "ema_eus": arm("eus_model_ema", "usfm_vitb16")}
        paired = arms["mixed"]

        def source(name, seed):
            run = arms[name][seed]
            p = paired[seed]["paired"]
            if not np.array_equal(paired[seed]["patient_key"], run["patient_key"]):
                raise ValueError(f"{name} covers other patients than the two-tower ({task}, {seed})")
            if name.endswith("mixed") and not np.array_equal(run["paired"], p):
                raise ValueError(f"EUS availability differs for {name} ({task}, {seed})")
            return {"patient_key": run["patient_key"], "fold": run["fold"], "y": run["y"], "paired": p,
                    "probs": run["probs_fused"]}

        def eus_source(name, seed):
            run = eus[name][seed]
            if not np.array_equal(eus["eus"][seed]["patient_key"], run["patient_key"]):
                raise ValueError(f"{name} covers other EUS patients ({task}, {seed})")
            return {"patient_key": run["patient_key"], "fold": run["fold"], "y": run["y"],
                    "paired": np.ones(len(run["y"]), bool), "probs": run["probs_fused"]}

        recall = ("NET_G2",) if task == "subtype" else ()
        screen.compare(OUT / "wle_mixed" / task, task, {n: (lambda n: lambda s: source(n, s))(n) for n in arms},
                       [("ema_wle", "wle"), ("ema_mixed", "mixed")], recall_classes=recall)
        screen.compare(OUT / "eus" / task, task, {n: (lambda n: lambda s: eus_source(n, s))(n) for n in eus},
                       [("ema_eus", "eus")], populations=("eus", "rectum"), recall_classes=recall)
        print(f"90 {task}: written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
