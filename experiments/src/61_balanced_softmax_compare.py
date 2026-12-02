"""Experiment 61 -- balanced softmax at training time vs post-hoc logit adjustment (2026-11-28).

55's frozen-feature screen found balanced softmax helped the WLE head, so the
DINOv3 WLE model and the mixed DINOv3-WLE + USFM-EUS two-tower (set J) were
retrained with it (34 ``--loss balanced_softmax``: unweighted CE on
logits + log(train prior), raw logits at test; the two-tower warm-started from
the weighted-CE single-modality runs). Does training-time balancing beat
(a) the weighted-CE models and (b) 56's post-hoc adjustment of those same
models (tau = 1, pre-specified, training-fold priors)?

Per base model, three 3-seed ensembles on all 641 patients: ``wce`` (as
trained), ``posthoc`` (56's tau = 1) and ``bsm``. Contrasts ``bsm - wce`` and
``bsm - posthoc``: paired patient bootstrap, Holm over models x contrasts per
task x population x metric. Output in
``experiments/results/61_balanced_softmax/``: ``scores.csv`` (balanced
accuracy with CI, binary AUROC, per-class recall) and ``versus.csv``.

    python -m experiments.src.61_balanced_softmax_compare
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
e56 = importlib.import_module("experiments.src.56_posthoc_logit_adjustment")
exp44, exp49 = e51.exp44, e51.exp49

OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "61_balanced_softmax"
SEEDS = (42, 123, 7)
MODELS = {"wle_model": "wle_model", "mixed_usfm": "mixed_usfm_vitb16"}   # name: weighted-CE condition
CONTRASTS = (("bsm", "wce"), ("bsm", "posthoc"))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = exp49.load_metadata()
    groups = e51.load_conditions(e51.BACKBONES + e51.US_BACKBONES)
    scores, versus = [], []
    for task in exp49.TASKS:
        classes = patient_classes(task)
        n = len(classes)
        ens = {}
        keys = y = paired = None
        for name, cond in MODELS.items():
            wce, bsm = groups[(cond, "dinov3_vits16", task)], groups[(f"{cond}_bsm", "dinov3_vits16", task)]
            assert sorted(wce) == sorted(bsm) == sorted(SEEDS), (name, sorted(wce), sorted(bsm))
            for runs in (wce, bsm):
                for r in runs.values():
                    if keys is None:
                        keys, y = r["patient_key"], r["y"]
                    assert np.array_equal(r["patient_key"], keys) and np.array_equal(r["y"], y)
            ens[(name, "wce")] = np.mean([wce[s]["probs_fused"] for s in SEEDS], axis=0)
            ens[(name, "posthoc")] = np.mean([e56.adjust(wce[s], wce[s]["probs_fused"], 1.0, n) for s in SEEDS], axis=0)
            ens[(name, "bsm")] = np.mean([bsm[s]["probs_fused"] for s in SEEDS], axis=0)
        paired = groups[("mixed_usfm_vitb16", "dinov3_vits16", task)][42]["paired"]
        for pop in ("all", "eus", "rectum"):
            m = exp49.population_mask(pop, keys, paired, meta)
            ym = y[m]
            idx = exp44.boot_indices(ym, np.random.default_rng(0))
            for (name, kind), pr in ens.items():
                row = exp49.score_row(ym, pr[m], idx, n)
                pred = pr[m].argmax(1)
                scores.append({"task": task, "model": name, "training": kind, "population": pop, "n": int(m.sum()),
                               "bal": row["bal"], "bal_lo": row["bal_lo"], "bal_hi": row["bal_hi"],
                               "auroc": row["auroc"] if n == 2 else None,
                               **{f"recall_{c}": float((pred[ym == i] == i).mean()) for i, c in enumerate(classes)}})
            for metric in (("bal", "auroc") if n == 2 else ("bal",)):
                boot = {}
                for k, pr in ens.items():
                    boot[k] = (exp49.boot_bal(ym, pr[m].argmax(1), idx, n) if metric == "bal"
                               else exp49.boot_auroc(ym, pr[m][:, 0], idx))
                panel = []
                for name in MODELS:
                    for a, b in CONTRASTS:
                        d, lo, hi, p = exp49.delta(boot[(name, a)], boot[(name, b)])
                        panel.append({"task": task, "population": pop, "metric": metric, "model": name,
                                      "contrast": f"{a} - {b}", "n": int(m.sum()), "delta": d, "lo": lo, "hi": hi,
                                      "p": p})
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
        auc = f" auroc={r['auroc']:.3f}" if r["auroc"] is not None else ""
        print(f"{r['task']:7s} {r['population']:7s} {r['model']:10s} {r['training']:8s} bal={r['bal']:.3f} "
              f"[{r['bal_lo']:.3f},{r['bal_hi']:.3f}]{auc}  {rec}")
    for r in versus:
        print(f"{r['task']:7s} {r['population']:7s} {r['metric']:5s} {r['model']:10s} {r['contrast']:14s} "
              f"d={r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] holm={r['p_holm']:.3f}")


if __name__ == "__main__":
    main()
