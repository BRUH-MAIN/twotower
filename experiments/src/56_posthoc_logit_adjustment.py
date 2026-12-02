"""Experiment 56 -- post-hoc logit adjustment of the fine-tuned models (2026-11-28).

Can the rare classes (NET G2, 44 patients; leiomyoma, 24) be recovered from the
existing out-of-fold predictions without retraining? The models were trained
with inverse-frequency weighted CE, so they are already roughly balanced. This
asks whether pushing further toward rare classes helps:

    p_adj(c) ∝ p(c) * prior_train(c) ** (-tau),   tau in {0.5, 1} (pre-specified)

``prior_train`` is the class distribution of each outer fold's training
patients (every patient of that seed outside the fold), so nothing is fitted
on test labels: no threshold or tau is chosen from out-of-fold predictions
(the repository review's finding 5 is about exactly that indirect leak).
Each seed is adjusted with its own folds, then the three seeds are averaged.

Models: the separately trained DINOv3 WLE model; mixed two-towers (DINOv3
WLE + USFM / USF-MAE EUS, set J; + FiLM, set L); late fusion of the WLE model
and the USFM EUS model (their mean where a patient has EUS, else WLE alone).

Output ``experiments/results/56_posthoc_logit_adjustment/``: ``scores.csv``
(balanced accuracy, macro-F1, per-class recall; all / eus / rectum) and
``versus.csv`` (tau minus tau 0, paired patient bootstrap, Holm over models x
tau per task x population).

    python -m experiments.src.56_posthoc_logit_adjustment
"""
from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.fusion import patient_classes

e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
exp49, exp44 = e51.exp49, e51.exp44

OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "56_posthoc_logit_adjustment"
TAUS = (0.0, 0.5, 1.0)
SEEDS = (42, 123, 7)
MODELS = {   # name: (condition, backbone)
    "wle_model": ("wle_model", "dinov3_vits16"),
    "mixed_usfm": ("mixed_usfm_vitb16", "dinov3_vits16"),
    "mixed_usfm_film": ("mixed_usfm_vitb16_film", "dinov3_vits16"),
    "mixed_usfmae": ("mixed_usfmae_vitb16", "dinov3_vits16"),
}


def adjust(run: dict, probs: np.ndarray, tau: float, n: int) -> np.ndarray:
    if tau == 0:
        return probs
    out = probs.copy()
    for f in np.unique(run["fold"]):
        prior = np.bincount(run["y"][run["fold"] != f], minlength=n).astype(float)
        prior = np.maximum(prior, 1) / prior.sum()
        m = run["fold"] == f
        out[m] = probs[m] * prior ** (-tau)
    return out / out.sum(1, keepdims=True)


def per_seed_models(groups: dict, task: str) -> dict:
    """name -> {seed: (run, probs)} on all 641 patients."""
    out = {}
    for name, (cond, bb) in MODELS.items():
        runs = groups[(cond, bb, task)]
        assert sorted(runs) == sorted(SEEDS), (name, sorted(runs))
        out[name] = {s: (runs[s], runs[s]["probs_fused"]) for s in SEEDS}
    w, e = groups[("wle_model", "dinov3_vits16", task)], groups[("eus_model", "usfm_vitb16", task)]
    late = {}
    for s in SEEDS:
        probs = w[s]["probs_fused"].copy()
        pos = {k: i for i, k in enumerate(w[s]["patient_key"].tolist())}
        for k, p in zip(e[s]["patient_key"], e[s]["probs_fused"]):
            probs[pos[k]] = (probs[pos[k]] + p) / 2
        late[s] = (w[s], probs)
    out["late_wle_usfm"] = late
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = exp49.load_metadata()
    groups = e51.load_conditions(e51.BACKBONES + e51.US_BACKBONES)
    scores, versus = [], []
    for task in exp49.TASKS:
        classes = patient_classes(task)
        n = len(classes)
        models = per_seed_models(groups, task)
        keys = models["wle_model"][42][0]["patient_key"]
        y = models["wle_model"][42][0]["y"]
        paired = groups[("mixed_usfm_vitb16", "dinov3_vits16", task)][42]["paired"]
        ens = {}
        for name, seeds in models.items():
            for run, _ in seeds.values():
                assert np.array_equal(run["patient_key"], keys) and np.array_equal(run["y"], y)
            for tau in TAUS:
                ens[(name, tau)] = np.mean([adjust(run, p, tau, n) for run, p in seeds.values()], axis=0)
        for pop in ("all", "eus", "rectum"):
            m = exp49.population_mask(pop, keys, paired, meta)
            ym = y[m]
            idx = exp44.boot_indices(ym, np.random.default_rng(0))
            for (name, tau), pr in ens.items():
                row = exp49.score_row(ym, pr[m], idx, n)
                pred = pr[m].argmax(1)
                scores.append({"task": task, "model": name, "tau": tau, "population": pop, "n": int(m.sum()),
                               "bal": row["bal"], "bal_lo": row["bal_lo"], "bal_hi": row["bal_hi"],
                               "macro_f1": row.get("macro_f1"),
                               **{f"recall_{c}": float((pred[ym == i] == i).mean()) for i, c in enumerate(classes)}})
            panel = []
            for name in models:
                base = exp49.boot_bal(ym, ens[(name, 0.0)][m].argmax(1), idx, n)
                for tau in TAUS[1:]:
                    d, lo, hi, p = exp49.delta(exp49.boot_bal(ym, ens[(name, tau)][m].argmax(1), idx, n), base)
                    panel.append({"task": task, "population": pop, "n": int(m.sum()), "model": name,
                                  "tau": tau, "delta_bal": d, "lo": lo, "hi": hi, "p": p})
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
        if r["population"] in ("all", "rectum") and r["task"] == "subtype":
            print(f"{r['population']:7s} {r['model']:16s} tau={r['tau']:.1f} bal={r['bal']:.3f} "
                  f"G1={r['recall_NET_G1']:.2f} G2={r['recall_NET_G2']:.2f} Leio={r['recall_Leiomyoma']:.2f} "
                  f"Lipo={r['recall_Lipoma']:.2f} NonNeo={r['recall_NonNeoplasm']:.2f}")
    for r in versus:
        print(f"{r['task']:7s} {r['population']:7s} {r['model']:16s} tau={r['tau']:.1f} "
              f"d={r['delta_bal']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p']:.3f} holm={r['p_holm']:.3f}")


if __name__ == "__main__":
    main()
