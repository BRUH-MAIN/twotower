"""Compare fine-tuned cross-attention or GutCore LoRA with matched controls.

Round 6 (Claude, 2026-12-03): ``bsm`` and ``hierbsm`` compare fine-tuned GutCore WLE subtype models
trained with balanced softmax / hierarchical balanced softmax against weighted CE (and hierbsm against
bsm); ``mixed_bsm`` does the same for the warm-started GutCore + USFM two-tower. Subtype only, with
NET G2 recall."""
from __future__ import annotations

import argparse
import importlib

import numpy as np

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e62 = importlib.import_module("experiments.src.62_gutcore_finetuned_compare")
e51 = e62.e51
OUT = screen.PROJECT_ROOT / "experiments/results/66_finetuned_leads"


def source(run, paired, probs=None):
    row = {k: run[k] for k in ("patient_key", "fold", "y")}
    row["paired"] = paired
    row["probs"] = run["probs_fused"] if probs is None else probs
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("xattn", "lora", "lpft", "lora_eus", "bsm", "hierbsm", "mixed_bsm"))
    args = parser.parse_args()
    groups = e51.load_conditions(("dinov3_vits16", "usfm_vitb16", "gutcore_vitl14"))
    for task in screen.e49.TASKS:
        if args.variant in ("bsm", "hierbsm", "mixed_bsm") and task != "subtype":
            continue

        def runs(condition, backbone):
            return groups[condition, backbone, task]

        wle = runs("wle_model", "dinov3_vits16")
        eus = runs("eus_model", "usfm_vitb16")
        gated = runs("mixed_usfm_vitb16", "dinov3_vits16")
        if args.variant == "xattn":
            xattn = runs("mixed_usfm_vitb16_xattn", "dinov3_vits16")

            def late(seed):
                p = gated[seed]["paired"]
                w, e = wle[seed], eus[seed]
                for col in ("patient_key", "y", "fold"):
                    if not np.array_equal(w[col][p], e[col]):
                        raise ValueError(f"Late-fusion control disagrees on {col} for {task}, {seed}")
                return source(w, p, e62.late(w, e))

            sources = {"gated": lambda s: source(gated[s], gated[s]["paired"]),
                       "xattn": lambda s: source(xattn[s], xattn[s]["paired"]),
                       "late": late}
            contrasts = [("xattn", "gated"), ("xattn", "late")]
        elif args.variant == "lora_eus":
            # lora_eus: rank-8 LoRA on the USFM EUS-only model vs its partial fine-tuning (Claude, 2026-11-29)
            lora = runs("eus_model_lora", "usfm_vitb16")

            def eus_source(arm, seed):
                if not np.array_equal(eus[seed]["patient_key"], arm[seed]["patient_key"]):
                    raise ValueError(f"EUS patients change between arms for {task}, {seed}")
                return source(arm[seed], np.ones(len(arm[seed]["y"]), bool))

            sources = {"partial": lambda s: eus_source(eus, s), "lora_eus": lambda s: eus_source(lora, s)}
            screen.compare(OUT / args.variant / task, task, sources, [("lora_eus", "partial")],
                           populations=("eus", "rectum"))
            continue
        elif args.variant in ("bsm", "hierbsm", "mixed_bsm"):
            if args.variant == "mixed_bsm":
                arms = {"weighted_ce": runs("mixed_usfm_vitb16", "gutcore_vitl14"),
                        "bsm": runs("mixed_usfm_vitb16_bsm", "gutcore_vitl14")}
                contrasts = [("bsm", "weighted_ce")]
            else:
                arms = {"weighted_ce": runs("wle_model", "gutcore_vitl14"),
                        "bsm": runs("wle_model_bsm", "gutcore_vitl14")}
                contrasts = [("bsm", "weighted_ce")]
                if args.variant == "hierbsm":
                    arms["hierbsm"] = runs("wle_model_hierbsm", "gutcore_vitl14")
                    contrasts = [("hierbsm", "weighted_ce"), ("hierbsm", "bsm")]

            def arm_source(arm, seed):
                if not np.array_equal(gated[seed]["patient_key"], arm[seed]["patient_key"]):
                    raise ValueError(f"Paired-population index changes for {task}, {seed}")
                return source(arm[seed], gated[seed]["paired"])

            sources = {name: (lambda a: lambda s: arm_source(a, s))(arm) for name, arm in arms.items()}
            screen.compare(OUT / args.variant / task, task, sources, contrasts, recall_classes=("NET_G2",))
            continue
        else:
            partial = runs("wle_model", "gutcore_vitl14")
            # lora: Codex's rank-8 LoRA; lpft: LP-FT, 10 head-only epochs (34 --lp-epochs 10), Claude 2026-11-29
            arm_runs = runs("gutcore_wle_lora" if args.variant == "lora" else "wle_model_lpft10", "gutcore_vitl14")

            def wle_source(arm, seed):
                if not np.array_equal(gated[seed]["patient_key"], arm[seed]["patient_key"]):
                    raise ValueError(f"Paired-population index changes for {task}, {seed}")
                return source(arm[seed], gated[seed]["paired"])

            sources = {"partial": lambda s: wle_source(partial, s),
                       args.variant: lambda s: wle_source(arm_runs, s)}
            contrasts = [(args.variant, "partial")]
        screen.compare(OUT / args.variant / task, task, sources, contrasts)


if __name__ == "__main__":
    main()
