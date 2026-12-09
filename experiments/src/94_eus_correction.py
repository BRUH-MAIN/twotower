"""Experiment 94: EUS as a correction to a fixed WLE prediction, and how much EUS adds once WLE is known
(literature round 6, lead 3; Codex B1/B2; Claude, 2026-12-09).

Late averaging of separately trained towers has beaten every joint fusion head
here. This asks the conditional question directly, on frozen features so that
every second-stage input can be cross-fitted inside the fit split:

  * WLE base: standardised logistic regression on the patient mean of frozen
    GutCore WLE features (eval view; 59's cache). C from 0.001..1 on select.
    Its logits for the fit patients are cross-fitted (5 folds inside fit); for
    select and test they come from the model fitted on all fit patients.
  * EUS correction: on patients with EUS, logits = WLE offset + Z W + b, where Z
    = 32 PCA components of the frozen USFM patient mean plus 74's 11 echo
    features (PCA and scaling fitted on the fit split's EUS patients); class-
    balanced cross-entropy with an L2 penalty lambda on W, lambda chosen on
    select from 1e-3..1e2 or infinity (no correction). Without EUS the
    correction is zero.
  * Comparators on the same folds: WLE alone, EUS alone (logistic on Z, C on
    select), their equal probability average (late, as in the paper), and the
    product of experts (sum of log-probabilities).
  * Incremental information: held-out log loss and Brier score of each arm on
    the EUS patients, and a shuffle control that permutes Z among test
    patients within centre x rectal x size-band (< 1 cm / >= 1 cm) groups (20
    permutations): the loss gap measures patient-specific EUS information
    beyond those groups.

CPU only. 3-seed ensembles, paired patient bootstrap and Holm (63's compare).

    python -m experiments.src.94_eus_correction
"""
from __future__ import annotations

import csv
import importlib
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
OUT = screen.PROJECT_ROOT / "experiments/results/94_eus_correction"
ARMS = ("wle", "eus", "late", "poe", "correction")
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, np.inf)
N_PCA, N_SHUFFLE = 32, 20


def embeddings() -> tuple[dict, dict, dict]:
    e91 = importlib.import_module("experiments.src.91_cross_modal_alignment")
    with np.load(e91.cache_file("gutcore_vitl14")) as d:
        wle = e91.patient_means(d["WLE_feats"][:, 0].astype(np.float64), d["WLE_patient"], d["WLE_image"])
        eus = e91.patient_means(d["EUS_feats"][:, 0].astype(np.float64), d["EUS_patient"], d["EUS_image"])
    echo = importlib.import_module("experiments.src.74_eus_echo_features").patient_features()
    return wle, eus, echo


def logistic(C, seed):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)


def logits(model, X, n):
    """(m, n) logits in class order, from a fitted logistic model (binary: (0, d))."""
    d = model.decision_function(X)
    out = np.full((len(X), n), -30.0)
    if d.ndim == 1:
        out[:, model.classes_[0]], out[:, model.classes_[1]] = 0.0, d
    else:
        out[:, model.classes_] = d
    return out


def choose_C(Xf, yf, Xs, ys, n, seed, grid):
    best = None
    for C in grid:
        m = logistic(C, seed).fit(Xf, yf)
        bal = e54.bal_acc(ys, m.predict(Xs), n)
        if best is None or bal > best[0] + 1e-12:
            best = (bal, C)
    return best[1]


def fit_correction(offset, Z, y, n, lam):
    """argmin of class-balanced CE(softmax(offset + Z W + b)) + lam ||W||^2; returns (W, b)."""
    counts = np.bincount(y, minlength=n).astype(float)
    w = len(y) / (n * np.maximum(counts, 1))[y]
    Y = np.eye(n)[y]
    d = Z.shape[1]

    def f(theta):
        W, b = theta[:d * n].reshape(d, n), theta[d * n:]
        lg = offset + Z @ W + b
        lp = log_softmax(lg, axis=1)
        loss = -(w * (Y * lp).sum(1)).sum() / w.sum() + lam * (W ** 2).sum()
        g = (np.exp(lp) - Y) * w[:, None] / w.sum()
        return loss, np.concatenate([(Z.T @ g + 2 * lam * W).ravel(), g.sum(0)])

    res = minimize(f, np.zeros(d * n + n), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return res.x[:d * n].reshape(d, n), res.x[d * n:]


def run(task: str, seed: int, wle: dict, eus: dict, echo: dict) -> dict:
    n = len(screen.patient_classes(task))
    rows = {a: [] for a in ARMS}
    info = defaultdict(list)
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    meta = e49.load_metadata()
    group = {k: (centre[k], meta[k]["location"] == "rectum", meta[k]["size"] >= 1) for k in meta}
    rng = np.random.default_rng(seed)
    for fold, fit, select, test, labels, paired in screen.splits(task, seed):
        y = {k: labels[k] for k in fit + select + test}
        W = {k: wle[k] for k in fit + select + test}
        Xf, Xs, Xt = (np.stack([W[k] for k in part]) for part in (fit, select, test))
        yf, ys = np.array([y[k] for k in fit]), np.array([y[k] for k in select])
        sc = StandardScaler().fit(Xf)
        Xf, Xs, Xt = sc.transform(Xf), sc.transform(Xs), sc.transform(Xt)
        Cw = choose_C(Xf, yf, Xs, ys, n, seed, (0.001, 0.01, 0.1, 1.0))
        base = logistic(Cw, seed).fit(Xf, yf)
        off = {k: v for k, v in zip(select + test, logits(base, np.concatenate([Xs, Xt]), n))}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xf, yf):
            m = logistic(Cw, seed).fit(Xf[tr], yf[tr])
            off.update({fit[i]: v for i, v in zip(te, logits(m, Xf[te], n))})
        # EUS design: PCA(USFM) + echo, fitted on the fit split's EUS patients
        ef, es, et = ([k for k in part if k in eus and k in echo] for part in (fit, select, test))
        pca = PCA(N_PCA, random_state=seed).fit(np.stack([eus[k] for k in ef]))
        raw = {k: np.concatenate([pca.transform(eus[k][None])[0], echo[k]]) for k in ef + es + et}
        zs = StandardScaler().fit(np.stack([raw[k] for k in ef]))
        Z = {k: zs.transform(raw[k][None])[0] for k in raw}
        Zf, Zs, Zt = (np.stack([Z[k] for k in part]) for part in (ef, es, et))
        yef, yes = np.array([y[k] for k in ef]), np.array([y[k] for k in es])
        # EUS alone
        Ce = choose_C(Zf, yef, Zs, yes, n, seed, (0.001, 0.01, 0.1, 1.0))
        eus_model = logistic(Ce, seed).fit(Zf, yef)
        # correction: lambda on select (EUS patients)
        Of, Os = np.stack([off[k] for k in ef]), np.stack([off[k] for k in es])
        best = None
        for lam in LAMBDAS:
            if np.isinf(lam):
                Wc, bc = np.zeros((Z[ef[0]].size, n)), np.zeros(n)
            else:
                Wc, bc = fit_correction(Of, Zf, yef, n, lam)
            bal = e54.bal_acc(yes, (Os + Zs @ Wc + bc).argmax(1), n)
            if best is None or bal > best[0] + 1e-12:
                best = (bal, lam, Wc, bc)
        _, lam, Wc, bc = best
        info["lambda"].append(lam)
        info["C_wle"].append(Cw)
        info["C_eus"].append(Ce)
        for k in test:
            p_w = softmax(off[k])
            if k in Z:
                p_e = np.zeros(n)
                p_e[eus_model.classes_] = eus_model.predict_proba(Z[k][None])[0]
                corr = softmax(off[k] + Z[k] @ Wc + bc)
                poe = softmax(np.log(np.maximum(p_w, 1e-12)) + np.log(np.maximum(p_e, 1e-12)))
                late = (p_w + p_e) / 2
            else:
                p_e = corr = poe = late = p_w
            for arm, p in zip(ARMS, (p_w, p_e, late, poe, corr)):
                rows[arm].append((k, fold, y[k], k in paired, p))
        # shuffle control on the test EUS patients
        Ot, yt = np.stack([off[k] for k in et]), np.array([y[k] for k in et])
        groups = defaultdict(list)
        for i, k in enumerate(et):
            groups[group[k]].append(i)
        for r in range(N_SHUFFLE):
            perm = np.arange(len(et))
            for idx in groups.values():
                perm[idx] = rng.permutation(idx)
            p = softmax(Ot + Zt[perm] @ Wc + bc, axis=1)
            info["shuffled_logloss"].append(float(-np.log(np.maximum(p[np.arange(len(yt)), yt], 1e-12)).sum()))
        p = softmax(Ot + Zt @ Wc + bc, axis=1)
        info["true_logloss"].append(float(-np.log(np.maximum(p[np.arange(len(yt)), yt], 1e-12)).sum()))
        info["n_test_eus"].append(len(et))
        print(f"{task} s{seed} fold {fold}: C_wle {Cw} C_eus {Ce} lambda {lam}", flush=True)
    for arm, data in rows.items():
        screen.save_oof(OUT, arm, task, seed, data)
    return dict(info)


def losses(task: str) -> list:
    """Held-out log loss / Brier of each arm's 3-seed ensemble on EUS patients, paired bootstrap vs WLE."""
    runs = {a: [screen.read_oof(OUT / "oof" / f"{a}__{task}__s{s}.npz") for s in e54.SEEDS] for a in ARMS}
    ref = runs["wle"][0]
    meta = e49.load_metadata()
    out = []
    for pop in ("eus", "eus_rectum"):
        m = ref["paired"] & (np.array([meta[k]["location"] == "rectum" for k in ref["patient_key"]])
                             if pop == "eus_rectum" else True)
        y = ref["y"][m]
        idx = e44.boot_indices(y, np.random.default_rng(0))
        per = {}
        for a in ARMS:
            p = np.mean([r["probs"] for r in runs[a]], axis=0)[m]
            ll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))
            br = ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)
            per[a] = (ll, br)
        panel = []
        for a in ARMS[1:]:
            for j, metric in enumerate(("logloss", "brier")):
                d = per[a][j][idx].mean(1) - per["wle"][j][idx].mean(1)
                p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                lo, hi = np.percentile(d, [2.5, 97.5])
                panel.append(dict(task=task, population=pop, metric=metric, arm=a, n=int(m.sum()),
                                  score=float(per[a][j].mean()), wle=float(per["wle"][j].mean()),
                                  delta=float(per[a][j].mean() - per["wle"][j].mean()), lo=lo, hi=hi, p=p))
        for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
            out.append(dict(r, p_holm=ph))
    return out


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def main() -> None:
    wle, eus, echo = embeddings()
    shuffle_rows, loss_rows = [], []
    for task in ("binary", "subtype"):
        for seed in e54.SEEDS:
            info = run(task, seed, wle, eus, echo)
            true, shuf = np.array(info["true_logloss"]), np.array(info["shuffled_logloss"]).reshape(-1, N_SHUFFLE)
            n = np.array(info["n_test_eus"])
            shuffle_rows.append(dict(task=task, seed=seed, n_test_eus=int(n.sum()),
                                     lambdas=" ".join(str(x) for x in info["lambda"]),
                                     mean_logloss_true=float(true.sum() / n.sum()),
                                     mean_logloss_shuffled=float(shuf.mean(1).sum() / n.sum()),
                                     shuffled_minus_true=float((shuf.mean(1).sum() - true.sum()) / n.sum()),
                                     share_shuffles_worse=float((shuf.sum(0) > true.sum()).mean())))
        recall = screen.patient_classes(task) if task == "subtype" else ()
        sources = {a: (lambda s, a=a, t=task: screen.read_oof(OUT / "oof" / f"{a}__{t}__s{s}.npz")) for a in ARMS}
        screen.compare(OUT / task, task, sources,
                       [("correction", "wle"), ("late", "wle"), ("poe", "wle"), ("correction", "late"),
                        ("poe", "late"), ("eus", "wle")], populations=("eus", "rectum"), recall_classes=recall)
        loss_rows += losses(task)
    write(OUT / "shuffle_control.csv", shuffle_rows)
    write(OUT / "losses.csv", loss_rows)
    summary()


def summary() -> None:
    for task in ("binary", "subtype"):
        with (OUT / task / "scores.csv").open() as fh:
            print(f"\n{task}: frozen GutCore WLE / USFM+echo EUS, 3-seed ensembles")
            for r in csv.DictReader(fh):
                print(f"  {r['population']:7s} {r['condition']:11s} bal {float(r['bal']):.3f} "
                      f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}] auroc {float(r['auroc']):.3f}")
        with (OUT / task / "versus.csv").open() as fh:
            for r in csv.DictReader(fh):
                if r["metric"] in ("bal", "auroc"):
                    print(f"  {r['population']:7s} {r['metric']:6s} {r['method']:11s} - {r['reference']:5s} "
                          f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] "
                          f"Holm {float(r['p_holm']):.3f}")
    with (OUT / "losses.csv").open() as fh:
        print("\nheld-out loss on EUS patients (lower is better), arm - WLE")
        for r in csv.DictReader(fh):
            print(f"  {r['task']:8s} {r['population']:11s} {r['metric']:8s} {r['arm']:11s} {float(r['score']):.4f} "
                  f"vs {float(r['wle']):.4f}  {float(r['delta']):+.4f} [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] "
                  f"Holm {float(r['p_holm']):.3f}")
    with (OUT / "shuffle_control.csv").open() as fh:
        print("\nshuffle control (permute EUS within centre x rectal x size band), mean test log loss")
        for r in csv.DictReader(fh):
            print(f"  {r['task']:8s} s{r['seed']:4s} true {float(r['mean_logloss_true']):.4f} shuffled "
                  f"{float(r['mean_logloss_shuffled']):.4f} gap {float(r['shuffled_minus_true']):+.4f} "
                  f"(shuffles worse {float(r['share_shuffles_worse']):.2f}); lambdas {r['lambdas']}")


if __name__ == "__main__":
    main()
