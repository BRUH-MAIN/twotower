"""Experiment 62 -- fine-tuned GutCore WLE tower vs the paper's models (2026-11-28).

59's frozen-feature screen found the GI-endoscopy-pretrained GutCore ViT-L/14
far ahead of DINOv3 ViT-S/16 for WLE (and ahead of a size-matched natural-image
DINOv2 ViT-L/14). The WLE model and the mixed two-tower (USFM EUS tower, warm
start, gated fusion; set J's recipe) were retrained with GutCore
(34 ``--backbone gutcore_vitl14``, 224 px, last 4 blocks trainable). Three
questions, each its own Holm family per task x population x metric:

  tower     GutCore WLE model - DINOv3 WLE model;
            GutCore mixed two-tower - DINOv3 mixed two-tower (set J)
  EUS       with GutCore, does EUS still add anything?
            mixed - WLE model; late fusion (GutCore WLE model + USFM EUS
            model, their mean where a patient has EUS) - WLE model;
            mixed - late fusion
  clinical  GutCore WLE model - clinical logistic model (49: age, sex,
            size, location); GutCore WLE model + clinical (mean of the two)
            - GutCore WLE model

All 3-seed ensembles on the same 641 patients and folds; paired patient
bootstrap; populations all / with EUS / rectal. Output
``experiments/results/62_gutcore_finetuned/{scores,versus}.csv``.

    python -m experiments.src.62_gutcore_finetuned_compare
"""
from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.external_datasets import get_spec
from cadsel.fusion import patient_classes

e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
exp44, exp49 = e51.exp44, e51.exp49

OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "62_gutcore_finetuned"
SEEDS = (42, 123, 7)
RUNS = {   # name: (51 condition, backbone)
    "dinov3_wle": ("wle_model", "dinov3_vits16"),
    "gutcore_wle": ("wle_model", "gutcore_vitl14"),
    "dinov3_mixed": ("mixed_usfm_vitb16", "dinov3_vits16"),
    "gutcore_mixed": ("mixed_usfm_vitb16", "gutcore_vitl14"),
    "usfm_eus": ("eus_model", "usfm_vitb16"),
}
FAMILIES = {
    "tower": (("gutcore_wle", "dinov3_wle"), ("gutcore_mixed", "dinov3_mixed")),
    "eus": (("gutcore_mixed", "gutcore_wle"), ("gutcore_late", "gutcore_wle"), ("gutcore_mixed", "gutcore_late")),
    "clinical": (("gutcore_wle", "clinical"), ("gutcore_wle+clinical", "gutcore_wle")),
}


def late(wle: dict, eus: dict) -> np.ndarray:
    probs = wle["probs_fused"].copy()
    pos = {k: i for i, k in enumerate(wle["patient_key"].tolist())}
    for k, p in zip(eus["patient_key"], eus["probs_fused"]):
        probs[pos[k]] = (probs[pos[k]] + p) / 2
    return probs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = exp49.load_metadata()
    has_eus = {s.patient_key for s in get_spec("cadsel").manifest() if s.modality == "EUS"}
    groups = e51.load_conditions(("dinov3_vits16", "gutcore_vitl14", "usfm_vitb16"))
    scores, versus = [], []
    for task in exp49.TASKS:
        classes = patient_classes(task)
        n = len(classes)
        runs = {}
        for name, key in RUNS.items():
            got = groups[(*key, task)]
            assert sorted(got) == sorted(SEEDS), (name, task, sorted(got))
            runs[name] = got
        ref = runs["dinov3_wle"][42]
        keys, y = ref["patient_key"], ref["y"]
        for name in RUNS:
            if name == "usfm_eus":
                continue
            for r in runs[name].values():
                assert np.array_equal(r["patient_key"], keys) and np.array_equal(r["y"], y), name
        ens = {name: np.mean([runs[name][s]["probs_fused"] for s in SEEDS], axis=0)
               for name in RUNS if name != "usfm_eus"}
        ens["gutcore_late"] = np.mean([late(runs["gutcore_wle"][s], runs["usfm_eus"][s]) for s in SEEDS], axis=0)
        ens["dinov3_late"] = np.mean([late(runs["dinov3_wle"][s], runs["usfm_eus"][s]) for s in SEEDS], axis=0)
        ens["clinical"] = exp49.clinical_sources(meta, task, n)[("clinical", "logreg")]["ens"]
        ens["gutcore_wle+clinical"] = (ens["gutcore_wle"] + ens["clinical"]) / 2
        eus = np.array([k in has_eus for k in keys])
        for pop in ("all", "eus", "rectum"):
            m = exp49.population_mask(pop, keys, eus, meta)
            ym = y[m]
            idx = exp44.boot_indices(ym, np.random.default_rng(0))
            for name, pr in ens.items():
                row = exp49.score_row(ym, pr[m], idx, n)
                pred = pr[m].argmax(1)
                scores.append({"task": task, "model": name, "population": pop, "n": int(m.sum()),
                               "bal": row["bal"], "bal_lo": row["bal_lo"], "bal_hi": row["bal_hi"],
                               "auroc": row["auroc"], "macro_f1": row["macro_f1"],
                               **{f"recall_{c}": float((pred[ym == i] == i).mean()) for i, c in enumerate(classes)}})
            for metric in (("bal", "auroc") if n == 2 else ("bal",)):
                boot = {name: (exp49.boot_bal(ym, pr[m].argmax(1), idx, n) if metric == "bal"
                               else exp49.boot_auroc(ym, pr[m][:, 0], idx)) for name, pr in ens.items()}
                for family, contrasts in FAMILIES.items():
                    panel = []
                    for a, b in contrasts:
                        d, lo, hi, p = exp49.delta(boot[a], boot[b])
                        sa, sb = (exp49.score_row(ym, ens[k][m], idx, n)[metric] for k in (a, b))
                        panel.append({"task": task, "population": pop, "metric": metric, "family": family,
                                      "a": a, "b": b, "n": int(m.sum()), "score_a": sa, "score_b": sb,
                                      "delta": d, "lo": lo, "hi": hi, "p": p})
                    for r, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                        r["p_holm"] = ph
                    versus += panel
    for fname, rows in (("scores", scores), ("versus", versus)):
        with (OUT_DIR / f"{fname}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {OUT_DIR / f'{fname}.csv'}")
    for r in scores:
        rec = " ".join(f"{k[7:]}={v:.2f}" for k, v in r.items() if k.startswith("recall_"))
        print(f"{r['task']:7s} {r['population']:7s} {r['model']:21s} bal={r['bal']:.3f} [{r['bal_lo']:.3f},"
              f"{r['bal_hi']:.3f}] auroc={r['auroc']:.3f}  {rec}")
    for r in versus:
        print(f"{r['task']:7s} {r['population']:7s} {r['metric']:5s} {r['family']:8s} {r['a']:21s} - {r['b']:13s} "
              f"{r['score_a']:.3f} vs {r['score_b']:.3f}  d={r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
              f"holm={r['p_holm']:.3f}")


if __name__ == "__main__":
    main()
