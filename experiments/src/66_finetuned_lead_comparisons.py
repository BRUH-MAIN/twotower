"""Compare fine-tuned cross-attention or GutCore LoRA with matched controls.

Round 6 (Claude, 2026-12-03): ``bsm`` and ``hierbsm`` compare fine-tuned GutCore WLE subtype models
trained with balanced softmax / hierarchical balanced softmax against weighted CE (and hierbsm against
bsm); ``mixed_bsm`` does the same for the warm-started GutCore + USFM two-tower. Subtype only, with
NET G2 recall.

Round 7 (Claude, 2026-12-04): ``hkv_wle`` compares fine-tuned WLE-only towers, ``hkv_mixed`` the
warm-started two-towers with the USFM EUS tower, both tasks: DINOv2-L after 83's continued pretraining
on HyperKvasir (hkv) against GutCore, and, once their runs exist, against the released DINOv2-L (dinov2)
and HyperKvasir + REAL-Colon (hkvrc) against hkv.

Round 7 follow-up (Claude, 2026-12-05): ``hkv_ensemble`` averages the class probabilities of fine-tuned
GutCore and hkv (equal weights, fixed in advance; nothing is tuned on the test folds), for the WLE-only
models and for the warm-started two-towers, and compares each average with GutCore alone. Exploratory:
the idea came from these same CV results (hkv recalls NET G2 far more often than GutCore)."""
from __future__ import annotations

import argparse
import importlib

import numpy as np

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e62 = importlib.import_module("experiments.src.62_gutcore_finetuned_compare")
e51 = e62.e51
OUT = screen.PROJECT_ROOT / "experiments/results/66_finetuned_leads"
# round-7 arm -> WLE tower backbone (cadsel.joint_fusion_model.TOWERS)
ENDO_ARMS = {"gutcore": "gutcore_vitl14", "hkv": "hkv_dinov2_vitl14", "dinov2": "dinov2_vitl14",
             "hkvrc": "hkvrc_dinov2_vitl14"}


def source(run, paired, probs=None):
    row = {k: run[k] for k in ("patient_key", "fold", "y")}
    row["paired"] = paired
    row["probs"] = run["probs_fused"] if probs is None else probs
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("xattn", "lora", "lpft", "lora_eus", "bsm", "hierbsm", "mixed_bsm",
                                            "hkv_wle", "hkv_mixed", "hkv_ensemble"))
    args = parser.parse_args()
    groups = e51.load_conditions(("dinov3_vits16", "usfm_vitb16", "gutcore_vitl14", *ENDO_ARMS.values()))
    for task in screen.e49.TASKS:
        if args.variant in ("bsm", "hierbsm", "mixed_bsm") and task != "subtype":
            continue

        def runs(condition, backbone):
            return groups[condition, backbone, task]

        wle = runs("wle_model", "dinov3_vits16")
        eus = runs("eus_model", "usfm_vitb16")
        gated = runs("mixed_usfm_vitb16", "dinov3_vits16")
        if args.variant in ("hkv_wle", "hkv_mixed"):
            condition = "wle_model" if args.variant == "hkv_wle" else "mixed_usfm_vitb16"
            arms = {name: groups[condition, backbone, task] for name, backbone in ENDO_ARMS.items()
                    if len(groups.get((condition, backbone, task), {})) == 3}
            if "hkv" not in arms:
                print(f"{args.variant} {task}: no 3-seed hkv runs yet")
                continue
            contrasts = [(a, b) for a, b in (("hkv", "gutcore"), ("hkv", "dinov2"), ("hkvrc", "hkv"),
                                             ("hkvrc", "gutcore")) if a in arms and b in arms]

            def arm_source(arm, seed):
                if not np.array_equal(gated[seed]["patient_key"], arm[seed]["patient_key"]):
                    raise ValueError(f"Paired-population index changes for {task}, {seed}")
                paired = gated[seed]["paired"]
                if args.variant == "hkv_mixed" and not np.array_equal(arm[seed]["paired"], paired):
                    raise ValueError(f"EUS availability differs from the DINOv3 two-tower for {task}, {seed}")
                return source(arm[seed], paired)

            sources = {name: (lambda a: lambda s: arm_source(a, s))(arm) for name, arm in arms.items()}
            screen.compare(OUT / args.variant / task, task, sources, contrasts,
                           recall_classes=("NET_G2",) if task == "subtype" else ())
            continue
        if args.variant == "hkv_ensemble":
            arms = {"gutcore": runs("wle_model", "gutcore_vitl14"), "hkv": runs("wle_model", "hkv_dinov2_vitl14"),
                    "gutcore_2t": runs("mixed_usfm_vitb16", "gutcore_vitl14"),
                    "hkv_2t": runs("mixed_usfm_vitb16", "hkv_dinov2_vitl14")}

            def arm_source(name, seed):
                arm = arms[name][seed]
                if not np.array_equal(gated[seed]["patient_key"], arm["patient_key"]):
                    raise ValueError(f"Paired-population index changes for {name}, {task}, {seed}")
                paired = gated[seed]["paired"]
                if name.endswith("_2t") and not np.array_equal(arm["paired"], paired):
                    raise ValueError(f"EUS availability differs from the DINOv3 two-tower for {name}, {task}, {seed}")
                return source(arm, paired)

            def average(a, b, seed):
                x, y = arm_source(a, seed), arm_source(b, seed)
                for col in ("patient_key", "fold", "y"):
                    if not np.array_equal(x[col], y[col]):
                        raise ValueError(f"{a} and {b} disagree on {col} for {task}, {seed}")
                return dict(x, probs=(x["probs"] + y["probs"]) / 2)

            sources = {name: (lambda n: lambda s: arm_source(n, s))(name) for name in arms}
            sources["gutcore+hkv"] = lambda s: average("gutcore", "hkv", s)
            sources["gutcore_2t+hkv_2t"] = lambda s: average("gutcore_2t", "hkv_2t", s)
            screen.compare(OUT / args.variant / task, task, sources,
                           [("gutcore+hkv", "gutcore"), ("gutcore_2t+hkv_2t", "gutcore_2t")],
                           recall_classes=("NET_G2",) if task == "subtype" else ())
            continue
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
