"""Experiment 84 -- how much does picking the best design on the same CV inflate its score? (Claude, 2026-12-04)

Part of the leakage / inflation audit. Every result here is a nested-CV estimate for a fixed design, but the
designs themselves (tower, fine-tuning mode, loss, fusion) were chosen by reading these same out-of-fold scores.
This script estimates the optimism of that choice from the committed out-of-fold predictions.

Candidates: every nested-CV configuration (``__nested0.2``) in 41's OOF archives that scores all 641 patients with
all three seeds (WLE-only and two-tower models; held-out-centre, paired-only and EUS-only runs excluded), each as
its 3-seed ensemble. For binary AUROC and balanced accuracy and subtype balanced accuracy:

* ``apparent``: the best candidate's score on all patients, what a results table reports;
* ``optimism``: bootstrap form of Tibshirani & Tibshirani (Ann Appl Stat 2009): the mean over patient resamples of
  [score of the resample's winner - score of the full-data winner], both on the resample; ``corrected`` subtracts it;
* ``oob_selected``: pick the winner on each resample and score it on the patients left out: what "pick the best
  on this CV" delivers on new patients from the same cohort. ``oob_winner`` scores the full-data winner on the
  same left-out patients, so their gap is the selection cost free of the smaller sample.
The rectal columns score the same winners on the 522 rectal patients.

Stratified patient bootstrap, 1000 resamples, seed 0. Earlier design choices made before the nested protocol
(lesion crop, freeze policy, learning rate) are not in the candidate set, so this is a lower bound.

    python -m experiments.src.84_selection_bias
"""
from __future__ import annotations

import csv
import importlib
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

e49 = importlib.import_module("experiments.src.49_clinical_baseline")
e42 = e49.exp42
OUT = e49.PROJECT_ROOT / "experiments/results/84_selection_bias"
SEEDS, B = (42, 123, 7), 1000


def bal(y, p):
    pred = p.argmax(1)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def auroc(y, p):
    return float(roc_auc_score(y == 0, p[:, 0]))          # class 0 is NET


def candidates(task):
    groups = defaultdict(dict)
    for path in e42.OOF_DIR.glob(f"*__{task}__*.npz"):
        m = e42.RUN_RE.match(path.stem)
        if not m or "__nested0.2" not in m["config"] or re.search(r"__ext-|__paired|__mod-EUS", m["config"]):
            continue
        groups[f"{m['backbone']}__{m['config']}"][int(m["seed"])] = path
    out = {}
    for name, seeds in sorted(groups.items()):
        if set(seeds) != set(SEEDS):
            continue
        runs = []
        for s in SEEDS:
            with np.load(seeds[s], allow_pickle=False) as d:
                order = np.argsort(d["patient_key"])
                runs.append({k: d[k][order] for k in ("patient_key", "y", "probs_fused")})
        if len(runs[0]["patient_key"]) == 641 and all(np.array_equal(r["patient_key"], runs[0]["patient_key"])
                                                      for r in runs):
            out[name] = (runs[0]["patient_key"], runs[0]["y"], np.mean([r["probs_fused"] for r in runs], axis=0))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = e49.load_metadata()
    rows, ranks = [], []
    for task, metrics in (("binary", {"auroc": auroc, "bal": bal}), ("subtype", {"bal": bal})):
        cands = candidates(task)
        names = list(cands)
        keys, y = cands[names[0]][:2]
        if not all(np.array_equal(cands[n][0], keys) and np.array_equal(cands[n][1], y) for n in names):
            raise SystemExit(f"{task}: candidates disagree on patients or labels")
        probs = np.stack([cands[n][2] for n in names])
        rect = e49.population_mask("rectum", keys, None, meta)
        rng = np.random.default_rng(0)
        strata = [np.flatnonzero(y == c) for c in np.unique(y)]
        boots = [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(B)]
        for metric, fn in metrics.items():
            full = np.array([fn(y, p) for p in probs])
            best = int(full.argmax())
            optimism, oob, oob_best, oob_rect = [], [], [], []
            for idx in boots:
                s = np.array([fn(y[idx], p[idx]) for p in probs])
                win = int(s.argmax())
                optimism.append(s[win] - s[best])
                out = np.setdiff1d(np.arange(len(y)), idx)
                if len(np.unique(y[out])) == len(np.unique(y)):
                    oob.append(fn(y[out], probs[win][out]))
                    oob_best.append(fn(y[out], probs[best][out]))
                    r = out[rect[out]]
                    if len(np.unique(y[r])) == len(np.unique(y[rect])):
                        oob_rect.append(fn(y[r], probs[win][r]))
            order = np.argsort(-full)
            rows.append(dict(task=task, metric=metric, n_candidates=len(names), winner=names[best],
                             apparent=round(full[best], 4), optimism=round(float(np.mean(optimism)), 4),
                             corrected=round(full[best] - float(np.mean(optimism)), 4),
                             oob_selected=round(float(np.mean(oob)), 4), oob_winner=round(float(np.mean(oob_best)), 4),
                             selection_cost=round(float(np.mean(oob_best) - np.mean(oob)), 4),
                             n_oob=len(oob), runner_up_gap=round(full[best] - full[order[1]], 4),
                             rectal_apparent=round(fn(y[rect], probs[best][rect]), 4),
                             rectal_oob_selected=round(float(np.mean(oob_rect)), 4)))
            ranks += [dict(task=task, metric=metric, rank=i + 1, candidate=names[j], score=round(full[j], 4))
                      for i, j in enumerate(order)]
            print({k: v for k, v in rows[-1].items() if k != "winner"}, flush=True)
    for name, table in (("selection_bias.csv", rows), ("candidates.csv", ranks)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
