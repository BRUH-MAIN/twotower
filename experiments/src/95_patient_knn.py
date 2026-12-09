"""Experiment 95: patient retrieval baselines next to the linear head (literature round 6, lead 8; Codex F1;
Claude, 2026-12-09).

One normalised vector per fit patient (patient mean of frozen eval-view
features: GutCore WLE from 59's cache, USFM EUS from 54's, optionally with 74's
echo features) forms the bank. On 63's nested folds, seeds 42/123/7:

  * linear: standardised logistic regression, C from 0.001..1 on select;
  * knn: cosine k-nearest neighbours after PCA (fitted on fit), each class's
    vote sum(exp(sim / tau)) divided by that class's bank size (so rare classes
    are not swamped); PCA dimension, k and tau chosen on select;
  * nsc: nearest shrunken centroid on the standardised PCA features, shrink
    threshold chosen on select;
  * linear+knn: equal mean of the two probability vectors;
  * knn_other_centre (sensitivity): the same knn whose bank excludes the
    query's own centre (settings reused from knn).

WLE arms score all 641 patients; EUS arms the 421 with EUS. 3-seed ensembles,
paired patient bootstrap, Holm (63's compare), per-class recall.

    python -m experiments.src.95_patient_knn
"""
from __future__ import annotations

import csv
import importlib

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e94 = screen.e54, importlib.import_module("experiments.src.94_eus_correction")
OUT = screen.PROJECT_ROOT / "experiments/results/95_patient_knn"
ARMS = ("linear", "knn", "nsc", "linear+knn", "knn_other_centre")
DIMS, KS, TAUS = (16, 32, 64, 128), (5, 10, 20, 40), (0.05, 0.1)
SHRINK = (None, 0.1, 0.3, 1.0, 3.0)


def knn_probs(bank, ybank, query, n, k, tau, exclude=None):
    """Class-size-normalised soft votes of the k most similar bank patients (cosine)."""
    sim = query @ bank.T
    if exclude is not None:
        sim = np.where(exclude, -np.inf, sim)
    counts = np.maximum(np.bincount(ybank, minlength=n), 1)
    out = np.zeros((len(query), n))
    top = np.argsort(-sim, axis=1)[:, :k]
    for i, row in enumerate(top):
        row = row[np.isfinite(sim[i, row])]
        np.add.at(out[i], ybank[row], np.exp((sim[i, row] - 1) / tau))
    out /= counts
    s = out.sum(1, keepdims=True)
    return np.where(s > 0, out / np.where(s > 0, s, 1), 1 / n)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def run(task, seed, feats, tag, centre):
    n = len(screen.patient_classes(task))
    rows = {a: [] for a in ARMS}
    for fold, fit, select, test, labels, paired in screen.splits(task, seed):
        fit, select, test = ([k for k in part if k in feats] for part in (fit, select, test))
        yf, ys = np.array([labels[k] for k in fit]), np.array([labels[k] for k in select])
        Xf, Xs, Xt = (np.stack([feats[k] for k in part]) for part in (fit, select, test))
        sc = StandardScaler().fit(Xf)
        Xf, Xs, Xt = sc.transform(Xf), sc.transform(Xs), sc.transform(Xt)
        # linear
        C = e94.choose_C(Xf, yf, Xs, ys, n, seed, (0.001, 0.01, 0.1, 1.0))
        lin = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed).fit(Xf, yf)
        p_lin = np.zeros((len(test), n))
        p_lin[:, lin.classes_] = lin.predict_proba(Xt)
        # knn and nsc on PCA features
        best_knn, best_nsc = None, None
        for d in DIMS:
            pca = PCA(min(d, len(fit) - 1), random_state=seed).fit(Xf)
            Pf, Ps = pca.transform(Xf), pca.transform(Xs)
            for k in KS:
                for tau in TAUS:
                    bal = e54.bal_acc(ys, knn_probs(unit(Pf), yf, unit(Ps), n, k, tau).argmax(1), n)
                    if best_knn is None or bal > best_knn[0] + 1e-12:
                        best_knn = (bal, d, k, tau)
            z = StandardScaler().fit(Pf)
            for s in SHRINK:
                pred = NearestCentroid(shrink_threshold=s).fit(z.transform(Pf), yf).predict(z.transform(Ps))
                bal = e54.bal_acc(ys, pred, n)
                if best_nsc is None or bal > best_nsc[0] + 1e-12:
                    best_nsc = (bal, d, s)
        _, d, k, tau = best_knn
        pca = PCA(min(d, len(fit) - 1), random_state=seed).fit(Xf)
        Pf, Pt = unit(pca.transform(Xf)), unit(pca.transform(Xt))
        p_knn = knn_probs(Pf, yf, Pt, n, k, tau)
        same = np.array([[centre[q] == centre[b] for b in fit] for q in test])
        p_other = knn_probs(Pf, yf, Pt, n, k, tau, exclude=same)
        _, d2, s = best_nsc
        pca2 = PCA(min(d2, len(fit) - 1), random_state=seed).fit(Xf)
        z = StandardScaler().fit(pca2.transform(Xf))
        nsc = NearestCentroid(shrink_threshold=s).fit(z.transform(pca2.transform(Xf)), yf)
        p_nsc = np.eye(n)[nsc.predict(z.transform(pca2.transform(Xt)))]
        for arm, p in zip(ARMS, (p_lin, p_knn, p_nsc, (p_lin + p_knn) / 2, p_other)):
            rows[arm].extend(zip(test, [fold] * len(test), [labels[q] for q in test], [q in paired for q in test], p))
        print(f"{tag} {task} s{seed} fold {fold}: C {C}, knn d={d} k={k} tau={tau}, nsc d={d2} shrink={s}", flush=True)
    for arm, data in rows.items():
        screen.save_oof(OUT / tag, arm, task, seed, data)


def main():
    wle, eus, echo = e94.embeddings()
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    banks = {"wle": wle, "eus": eus,
             "eus_echo": {k: np.concatenate([v, echo[k]]) for k, v in eus.items() if k in echo}}
    for tag, feats in banks.items():
        for task in ("binary", "subtype"):
            for seed in e54.SEEDS:
                if not all((OUT / tag / "oof" / f"{a}__{task}__s{seed}.npz").exists() for a in ARMS):
                    run(task, seed, feats, tag, centre)
            sources = {a: (lambda s, a=a, t=task, g=tag: screen.read_oof(OUT / g / "oof" / f"{a}__{t}__s{s}.npz"))
                       for a in ARMS}
            pops = ("all", "eus", "rectum") if tag == "wle" else ("eus", "rectum")
            screen.compare(OUT / tag / task, task, sources,
                           [("knn", "linear"), ("nsc", "linear"), ("linear+knn", "linear"),
                            ("knn_other_centre", "knn")],
                           populations=pops, recall_classes=screen.patient_classes(task))
    summary()


def summary():
    for tag in ("wle", "eus", "eus_echo"):
        for task in ("binary", "subtype"):
            with (OUT / tag / task / "scores.csv").open() as fh:
                print(f"\n{tag} {task}")
                for r in csv.DictReader(fh):
                    rec = " ".join(f"{c[7:]} {float(r[c]):.2f}" for c in r
                                   if c.startswith("recall_") and not c.endswith(("_lo", "_hi")) and r[c])
                    print(f"  {r['population']:7s} {r['condition']:17s} bal {float(r['bal']):.3f} "
                          f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}]  {rec}")
            with (OUT / tag / task / "versus.csv").open() as fh:
                for r in csv.DictReader(fh):
                    if r["metric"] in ("bal", "auroc", "recall_Leiomyoma", "recall_NET_G2", "recall_non-NET") and \
                            float(r["p_holm"]) < 0.2:
                        print(f"  {r['population']:7s} {r['metric']:16s} {r['method']:17s} - {r['reference']:7s} "
                              f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] "
                              f"Holm {float(r['p_holm']):.3f}")


if __name__ == "__main__":
    main()
