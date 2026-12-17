"""Experiment 112: descriptive site and subtype probes for the frozen EUS towers (literature round 7, lead 11 follow-up;
Claude session executor, 2026-12-10).

67 found TUSA far ahead of USFM on EUS-only heads. Is that a stronger site cue or lesion content? On the eval-view
lesion-crop features (patient means), per tower:
  site probe     Centre 1 vs Centres 2-6 among NET G1 patients (the same class, so centre is the only label):
                 StandardScaler + logistic C 0.1, 5-fold stratified CV, probabilities averaged over seeds 42/123/7
                 (97's probe), AUROC
  subtype probe  plain 5-fold stratified CV (seed 42) on all EUS patients, class-balanced logistic C 0.1:
                 balanced accuracy and per-class recall. DESCRIPTIVE ONLY: not the nested harness (67's numbers are)
Towers: USFM (54's cache), TUSA and EchoCare (67's caches, when present), 74's echo features, and tower + echo.
    python -m experiments.src.112_eus_tower_probe
Output: experiments/results/112_eus_tower_probe/probe.csv
"""
from __future__ import annotations

import importlib
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e67 = importlib.import_module("experiments.src.67_ultrasound_tower_screen")
e74 = importlib.import_module("experiments.src.74_eus_echo_features")
e91 = importlib.import_module("experiments.src.91_cross_modal_alignment")
e92 = importlib.import_module("experiments.src.92_size_grading")

OUT = screen.PROJECT_ROOT / "experiments/results/112_eus_tower_probe"
SUB = ["NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm"]


def means(path):
    with np.load(path) as d:
        f, pats = d["EUS_feats"][:, 0].astype(np.float64), d["EUS_patient"]
    by = defaultdict(list)
    for i, p in enumerate(pats):
        by[str(p)].append(i)
    return {p: f[idx].mean(0) for p, idx in by.items()}


def probe(name, feats, centre, sub):
    keys = sorted(k for k in feats if sub[k] == "NET_G1")
    y = np.array([centre[k] == "Center-1" for k in keys], int)
    X = np.stack([feats[k] for k in keys])
    p = np.zeros(len(keys))
    for s in (42, 123, 7):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
            p[te] += m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / 3
    k2 = sorted(feats)
    ys = np.array([SUB.index(sub[k]) for k in k2])
    X2 = np.stack([feats[k] for k in k2])
    pred = np.zeros(len(k2), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X2, ys):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
        pred[te] = m.fit(X2[tr], ys[tr]).predict(X2[te])
    return dict(tower=name, dim=X2.shape[1], n_site=len(keys), n_site_c1=int(y.sum()), site_auroc=roc_auc_score(y, p),
                n_subtype=len(k2), subtype_bal=balanced_accuracy_score(ys, pred),
                **{f"recall_{c}": float((pred[ys == i] == i).mean()) for i, c in enumerate(SUB)})


def main():
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    sub = {s.patient_key: s.subtype for s in samples}
    towers = {"usfm": means(e91.cache_file("gutcore_vitl14"))}
    for name in ("tusa", "echocare"):
        if e67.cache_path(name).exists():
            towers[name] = means(e67.cache_path(name))
    echo = e74.patient_features()
    rows = [probe(n, f, centre, sub) for n, f in towers.items()]
    rows.append(probe("echo74", echo, centre, sub))
    for n, f in towers.items():
        rows.append(probe(f"{n}+echo", {k: np.concatenate([f[k], echo[k]]) for k in f if k in echo}, centre, sub))
    OUT.mkdir(parents=True, exist_ok=True)
    e92.write(OUT / "probe.csv", rows)
    for r in rows:
        print(f"{r['tower']:14s} dim {r['dim']:4d} site AUROC {r['site_auroc']:.3f} subtype bal {r['subtype_bal']:.3f} "
              + " ".join(f"{c} {r[f'recall_{c}']:.2f}" for c in SUB), flush=True)


if __name__ == "__main__":
    main()
