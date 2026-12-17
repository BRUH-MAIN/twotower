"""Experiment 105: centre-aware heads on frozen features: partial pooling for calibration, and centre x class
reweighting for rectal specificity (literature round 7, lead 5; Codex H1 + D2; Claude session executor, 2026-12-10).

Centres are very unbalanced (patients: Centre 1 537, Centre 3 68, Centre 2 25, Centres 4/5/6 4/4/3; Centre 4 has
only non-NETs and Centres 5-6 only NETs, so unshrunk centre intercepts can memorise labels). Nested folds of 63,
seeds 42/123/7, 3-seed ensembles, paired class-stratified patient bootstrap, Holm per family.

PART A, calibration (binary and subtype). Base: 101's frozen GutCore WLE head (class-balanced logistic on the
patient-mean eval-view features, C on select by prior-corrected log loss), fit scores cross-fitted (5 folds).
Second stage, fitted by likelihood on the cross-fitted fit scores of ALL fit patients:
  global     softmax(a z + b)                       temperature + class intercepts
  onehot     softmax(a z + b + U[centre])           per-centre class-intercept vectors, ridge 1e-3 (fixed effects)
  partial    the same with ridge lambda in {0.01, 0.1, 1, 10} chosen on select by log loss (partial pooling)
  featadj    per-centre shrunken mean / SD adjustment of the frozen features before the base head
             (mu_c' = (n_c mu_c + k mu) / (n_c + k), same for the variance; k in {1, 10, 100} on select;
             centre statistics from the fit patients, no labels), then the global map
  A centre without fit patients gets a zero effect (global fallback). In the Centre 1 -> Centres 2-6 transfer
  split there is only one source centre, so partial pooling reduces exactly to the global map there; it is not run.
  Populations: all, rectum, non_c1 (Centres 2-6). Metrics: logloss [PRIMARY], brier, auroc (binary), bal.
  Contrasts (Holm within task x population x metric): partial - global [PRIMARY], onehot - global,
  partial - onehot, featadj - global. Per-centre log loss and binary calibration intercept/slope (C1 vs C2-6)
  are descriptive.
  GATE A (fixed before scoring): partial (or featadj) has lower log loss than global with Holm p < 0.05 in "all"
  AND its binary rectal AUROC is not lower (delta >= 0 or Holm p >= 0.05). A lower site-probe AUROC alone would
  be weak evidence and is not measured here.

PART B, reweighting for rectal specificity (binary). Standardised logistic on the frozen features, trained on all
fit patients; every hyperparameter chosen on select by balanced accuracy (the project's head default):
  balanced      class-balanced weights (reference)
  centre_class  weights 1 / n(centre, class), capped at cap x median (cap in {3, 10}), mean 1
  jtt           JTT: balanced weights x lambda_up (2, 5 or 10) for fit patients a cross-fitted balanced head
                misclassifies (within fit only)
  dfr           DFR-style last-layer refit: mean decision function of 20 heads, each fitted on a subsample with
                equal cells of class x (Centre 1 vs Centres 2-6), cell size = the smallest fit cell
  ccpen         balanced CE + gamma * sum over classes of (mean logit Centre 1 - mean logit Centres 2-6)^2,
                gamma in {0.1, 1, 10}
  C in {0.001, 0.01, 0.1, 1} for every arm. Operating point: the threshold giving NET sensitivity 0.95 on that
  seed-fold's SELECT rectal NETs; test calls averaged over the 3 seeds.
  Population rectum (also all). Metrics: spec_at_sens95 [PRIMARY] (rectal non-NET specificity), auroc, bal;
  test NET sensitivity reported beside it. Contrasts vs balanced (Holm over the 4 per metric).
  GATE B: higher rectal specificity at the select-fixed NET sensitivity than balanced, Holm p < 0.05, with test
  NET sensitivity within 0.02 of balanced's. Fit cell counts per fold go to params_b.csv (sparse cells as counts).

CPU, ~15 min.
    python -m experiments.src.105_centre_aware_heads
Outputs: experiments/results/105_centre_aware_heads/{a_scores,a_versus,a_per_centre,b_scores,b_versus,
params_a,params_b}.csv, oof/
"""
from __future__ import annotations

import csv
import importlib
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e101 = importlib.import_module("experiments.src.101_eus_pooling_decision")
e96 = importlib.import_module("experiments.src.96_reporting")
OUT = screen.PROJECT_ROOT / "experiments/results/105_centre_aware_heads"
CENTRES = tuple(f"Center-{i}" for i in range(1, 7))
A_ARMS = ("global", "onehot", "partial", "featadj")
A_CONTRASTS = [("partial", "global"), ("onehot", "global"), ("partial", "onehot"), ("featadj", "global")]
LAM_PARTIAL = (0.01, 0.1, 1.0, 10.0)
KAPPA = (1.0, 10.0, 100.0)
B_ARMS = ("balanced", "centre_class", "jtt", "dfr", "ccpen")
B_C = (0.001, 0.01, 0.1, 1.0)
SENS = 0.95


# ------------------------------------------------------------------------------------------ part A
def fit_map(z, cidx, y, lam, centre):
    """MLE of softmax(a z + b + U[c]) with ridge lam on U (and 1e-4 on b); returns (a, b, U)."""
    n, K = z.shape
    C = len(CENTRES)
    Y = np.eye(K)[y]
    E = np.eye(C)[cidx]

    def unpack(t):
        return t[0], t[1:1 + K], (t[1 + K:].reshape(C, K) if centre else np.zeros((C, K)))

    def f(t):
        a, b, U = unpack(t)
        lp = log_softmax(a * z + b + E @ U, axis=1)
        g = (np.exp(lp) - Y) / n
        loss = -(Y * lp).sum(1).mean() + 1e-4 * (b ** 2).sum() + lam * (U ** 2).sum()
        grad = [np.array([(g * z).sum()]), g.sum(0) + 2e-4 * b]
        if centre:
            grad.append((E.T @ g + 2 * lam * U).ravel())
        return loss, np.concatenate(grad)

    t0 = np.concatenate([[1.0], np.zeros(K), np.zeros(C * K if centre else 0)])
    r = minimize(f, t0, jac=True, method="L-BFGS-B",
                 bounds=[(0.01, 20.0)] + [(None, None)] * (len(t0) - 1))
    return unpack(r.x)


def apply_map(params, z, cidx, seen):
    a, b, U = params
    U = np.where(seen[:, None], U, 0.0)                      # unseen centre: zero effect
    return softmax(a * z + b + U[cidx], axis=1)


def adjust(X, cidx, fit_n, kappa):
    """Shrunken per-centre mean/SD adjustment using the first fit_n rows' statistics."""
    mu, sd = X[:fit_n].mean(0), X[:fit_n].std(0) + 1e-6
    out = X.copy()
    for c in range(len(CENTRES)):
        m_fit = cidx[:fit_n] == c
        nc = m_fit.sum()
        mc = X[:fit_n][m_fit].mean(0) if nc else mu
        vc = X[:fit_n][m_fit].var(0) if nc else sd ** 2
        mu_c = (nc * mc + kappa * mu) / (nc + kappa)
        sd_c = np.sqrt((nc * vc + kappa * sd ** 2) / (nc + kappa)) + 1e-6
        rows = cidx == c
        out[rows] = (X[rows] - mu_c) / sd_c * sd + mu
    return out


def base_scores(X, fit_n, sel_n, yf, ys, n, seed):
    """101's base head: C on select, cross-fitted fit z; returns z for all rows (fit, select, test order)."""
    Xf, Xs, Xt = X[:fit_n], X[fit_n:fit_n + sel_n], X[fit_n + sel_n:]
    C, full, zf, _, _ = e101.choose_and_crossfit(Xf, yf, Xs, ys, n, seed, e101.log_prior(yf, n))
    return C, np.concatenate([zf, full.z(Xs), full.z(Xt)])


def run_a(task, seed, wle, centre):
    n = len(screen.patient_classes(task))
    rows = {a: [] for a in A_ARMS}
    params = []
    cmap = {c: i for i, c in enumerate(CENTRES)}
    for fold, fit, select, test, labels, paired in screen.splits(task, seed):
        keys = fit + select + test
        nf, ns = len(fit), len(select)
        y = np.array([labels[k] for k in keys])
        yf, ys = y[:nf], y[nf:nf + ns]
        cidx = np.array([cmap[centre[k]] for k in keys])
        seen = np.isin(np.arange(len(CENTRES)), cidx[:nf])
        X = np.stack([wle[k] for k in keys])
        Cw, z = base_scores(X, nf, ns, yf, ys, n, seed)
        loss_s = lambda p: e101.nll(p, ys, False).mean()
        g = fit_map(z[:nf], cidx[:nf], yf, 0.0, False)
        oh = fit_map(z[:nf], cidx[:nf], yf, 1e-3, True)
        best = None
        for lam in LAM_PARTIAL:
            pm = fit_map(z[:nf], cidx[:nf], yf, lam, True)
            ls = loss_s(apply_map(pm, z[nf:nf + ns], cidx[nf:nf + ns], seen))
            if best is None or ls < best[0] - 1e-12:
                best = (ls, lam, pm)
        _, lam, pm = best
        bestk = None
        for kappa in KAPPA:
            Ck, zk = base_scores(adjust(X, cidx, nf, kappa), nf, ns, yf, ys, n, seed)
            gk = fit_map(zk[:nf], cidx[:nf], yf, 0.0, False)
            ls = loss_s(apply_map(gk, zk[nf:nf + ns], cidx[nf:nf + ns], seen))
            if bestk is None or ls < bestk[0] - 1e-12:
                bestk = (ls, kappa, gk, zk)
        _, kappa, gk, zk = bestk
        t = slice(nf + ns, None)
        preds = {"global": apply_map(g, z[t], cidx[t], seen), "onehot": apply_map(oh, z[t], cidx[t], seen),
                 "partial": apply_map(pm, z[t], cidx[t], seen), "featadj": apply_map(gk, zk[t], cidx[t], seen)}
        for a, P in preds.items():
            rows[a] += [(k, fold, labels[k], k in paired, p) for k, p in zip(test, P)]
        params.append(dict(task=task, seed=seed, fold=fold, C_wle=Cw, lam_partial=lam, kappa=kappa,
                           a_global=g[0], a_partial=pm[0], unseen_test_centres=" ".join(
                               sorted({centre[k] for k in test} - {centre[k] for k in fit})),
                           U_partial_norm=float(np.abs(pm[2]).max()), U_onehot_norm=float(np.abs(oh[2]).max())))
        print(f"A {task} s{seed} fold {fold}: lambda {lam} kappa {kappa} a {g[0]:.2f}", flush=True)
    for a, data in rows.items():
        screen.save_oof(OUT, f"a_{a}", task, seed, data)
    return params


# ------------------------------------------------------------------------------------------ part B
def weighted_logistic(X, y, w, C, seed):
    return LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(X, y, sample_weight=w * len(y) / w.sum())


def balanced_w(y):
    cnt = np.bincount(y, minlength=2)
    return len(y) / (2 * cnt[y])


def ccpen_fit(X, y, c1, C, gamma):
    """Balanced logistic + gamma * sum_y (mean logit C1,y - mean logit non-C1,y)^2; returns (w, b)."""
    n, d = X.shape
    wt = balanced_w(y)
    wt = wt / wt.sum()
    groups = [(y == k) & c1 for k in (0, 1)], [(y == k) & ~c1 for k in (0, 1)]

    def f(t):
        w, b = t[:d], t[d]
        s = X @ w + b
        yy = (y == 1).astype(float)              # logistic for class 1 (non-NET)
        p = 1 / (1 + np.exp(-s))
        loss = (wt * (np.logaddexp(0, s) - yy * s)).sum() + (w @ w) / (2 * C * n)
        gs = wt * (p - yy)
        pen, gpen = 0.0, np.zeros(n)
        for a, bm in zip(*groups):
            if a.any() and bm.any():
                diff = s[a].mean() - s[bm].mean()
                pen += diff ** 2
                gpen[a] += 2 * diff / a.sum()
                gpen[bm] -= 2 * diff / bm.sum()
        loss += gamma * pen
        gs = gs + gamma * gpen
        return loss, np.concatenate([X.T @ gs + w / (C * n), [gs.sum()]])

    r = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return r.x[:d], r.x[d]


def arm_models(arm, Xf, yf, cf, c1f, C, hp, seed, jtt_err):
    """Return a decision function (larger = non-NET) for one arm and hyperparameter."""
    if arm == "balanced":
        m = weighted_logistic(Xf, yf, balanced_w(yf), C, seed)
        return m.decision_function
    if arm == "centre_class":
        cnt = Counter(zip(cf, yf))
        w = np.array([1.0 / cnt[(c, k)] for c, k in zip(cf, yf)])
        w = np.minimum(w, hp * np.median(w))
        m = weighted_logistic(Xf, yf, w, C, seed)
        return m.decision_function
    if arm == "jtt":
        m = weighted_logistic(Xf, yf, balanced_w(yf) * np.where(jtt_err, hp, 1.0), C, seed)
        return m.decision_function
    if arm == "dfr":
        rng = np.random.default_rng(seed)
        cells = [np.flatnonzero((yf == k) & (c1f == g)) for k in (0, 1) for g in (True, False)]
        size = min(len(c) for c in cells)
        coefs, ints = [], []
        for _ in range(20):
            idx = np.concatenate([rng.choice(c, size, replace=False) for c in cells])
            m = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(Xf[idx], yf[idx])
            coefs.append(m.coef_[0])
            ints.append(m.intercept_[0])
        w, b = np.mean(coefs, 0), np.mean(ints)
        return lambda X: X @ w + b
    if arm == "ccpen":
        w, b = ccpen_fit(Xf, yf, c1f, C, hp)
        return lambda X: X @ w + b
    raise ValueError(arm)


HP = {"balanced": (None,), "centre_class": (3.0, 10.0), "jtt": (2.0, 5.0, 10.0), "dfr": (None,), "ccpen": (0.1, 1.0, 10.0)}


def run_b(seed, wle, centre, meta):
    out = {a: [] for a in B_ARMS}
    params = []
    for fold, fit, select, test, labels, paired in screen.splits("binary", seed):
        yf, ys = (np.array([labels[k] for k in part]) for part in (fit, select))
        Xf, Xs, Xt = (np.stack([wle[k] for k in part]) for part in (fit, select, test))
        sc = StandardScaler().fit(Xf)
        Xf, Xs, Xt = sc.transform(Xf), sc.transform(Xs), sc.transform(Xt)
        cf = np.array([centre[k] for k in fit])
        c1f = cf == "Center-1"
        rect_s = np.array([meta[k]["location"] == "rectum" for k in select])
        # JTT stage 1: cross-fitted balanced head inside fit (C chosen like the balanced arm, below)
        row = dict(seed=seed, fold=fold, **{f"fit_{c}_{k}": int(((cf == c) & (yf == i)).sum())
                                            for c in CENTRES for i, k in enumerate(("NET", "non"))})
        for arm in B_ARMS:
            best = None
            for C in B_C:
                err = None
                if arm == "jtt":
                    pred = np.zeros(len(yf), int)
                    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xf, yf):
                        m = weighted_logistic(Xf[tr], yf[tr], balanced_w(yf[tr]), C, seed)
                        pred[te] = m.predict(Xf[te])
                    err = pred != yf
                for hp in HP[arm]:
                    dfun = arm_models(arm, Xf, yf, cf, c1f, C, hp, seed, err)
                    bal = e54.bal_acc(ys, (dfun(Xs) > 0).astype(int), 2)
                    if best is None or bal > best[0] + 1e-12:
                        best = (bal, C, hp, dfun, None if err is None else int(err.sum()))
            _, C, hp, dfun, n_err = best
            ds, dt = dfun(Xs), dfun(Xt)
            # P(NET) = sigmoid(-d); threshold: NET sensitivity 0.95 on select rectal NETs
            pnet_s, pnet_t = 1 / (1 + np.exp(ds)), 1 / (1 + np.exp(dt))
            thr = np.quantile(pnet_s[rect_s & (ys == 0)], 1 - SENS)
            for k, p in zip(test, pnet_t):
                out[arm].append((k, fold, labels[k], k in paired, p, float(p >= thr)))
            row.update({f"C_{arm}": C, f"hp_{arm}": hp, f"thr_{arm}": float(thr)})
            if n_err is not None:
                row["jtt_n_errors"] = n_err
        params.append(row)
        print(f"B s{seed} fold {fold}: " + " ".join(f"{a} C={row[f'C_{a}']} hp={row[f'hp_{a}']}" for a in B_ARMS), flush=True)
    for arm, data in out.items():
        keys, folds, y, pr, p, call = zip(*data)
        path = OUT / "oof" / f"b_{arm}__binary__s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        order = np.argsort(keys)
        np.savez(path, patient_key=np.array(keys)[order], fold=np.array(folds)[order], y=np.array(y)[order],
                 paired=np.array(pr)[order], p_net=np.array(p)[order], call=np.array(call)[order])
    return params


# ------------------------------------------------------------------------------------------ reports
def boot_p(d):
    return min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))


def report_a(meta, centre):
    scores, versus, per_centre = [], [], []
    for task in ("binary", "subtype"):
        runs = {a: [screen.read_oof(OUT / "oof" / f"a_{a}__{task}__s{s}.npz") for s in e54.SEEDS] for a in A_ARMS}
        ref = runs["global"][0]
        for rs in runs.values():
            for r in rs:
                assert np.array_equal(r["patient_key"], ref["patient_key"]) and np.array_equal(r["y"], ref["y"])
        ens = {a: np.mean([r["probs"] for r in rs], 0) for a, rs in runs.items()}
        keys, yall = ref["patient_key"], ref["y"]
        cen = np.array([centre[k] for k in keys])
        pops = {"all": np.ones(len(keys), bool), "rectum": np.array([meta[k]["location"] == "rectum" for k in keys]),
                "non_c1": cen != "Center-1"}
        K = ens["global"].shape[1]
        for pop, mask in pops.items():
            y = yall[mask]
            idx = e44.boot_indices(y, np.random.default_rng(0))
            P = {a: p[mask] for a, p in ens.items()}
            per = {a: {"logloss": e101.nll(p, y, False), "brier": e101.brier(p, y)} for a, p in P.items()}
            samp = defaultdict(dict)
            point = defaultdict(dict)
            for a, p in P.items():
                for m in ("logloss", "brier"):
                    samp[m][a], point[m][a] = per[a][m][idx].mean(1), per[a][m].mean()
                samp["bal"][a], point["bal"][a] = e49.boot_bal(y, p.argmax(1), idx, K), e44.bal_acc(y, p.argmax(1), K)
                if K == 2:
                    samp["auroc"][a], point["auroc"][a] = e49.boot_auroc(y, p[:, 0], idx), e44.auroc(y, p)
                row = dict(task=task, population=pop, arm=a, n=len(y), **{m: point[m][a] for m in point})
                if K == 2:
                    ia, sb = e96.calib_line((y == 0).astype(float), p[:, 0])
                    row.update(cal_intercept=float(ia), cal_slope=float(sb))
                scores.append(row)
            for m in samp:
                panel = []
                for a, b in A_CONTRASTS:
                    d = samp[m][a] - samp[m][b]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    panel.append(dict(task=task, population=pop, metric=m, arm=a, reference=b, n=len(y),
                                      score=point[m][a], ref_score=point[m][b], delta=point[m][a] - point[m][b],
                                      lo=lo, hi=hi, p=boot_p(d)))
                versus += [dict(r, p_holm=ph) for r, ph in zip(panel, e44.holm([r["p"] for r in panel]))]
        for c in CENTRES:
            m = cen == c
            if not m.any():
                continue
            per_centre.append(dict(task=task, centre=c, n=int(m.sum()),
                                   **{f"logloss_{a}": float(e101.nll(ens[a][m], yall[m], False).mean()) for a in A_ARMS},
                                   **{f"n_class{i}": int((yall[m] == i).sum()) for i in range(K)}))
    e101.write(OUT / "a_scores.csv", scores)
    e101.write(OUT / "a_versus.csv", versus)
    e101.write(OUT / "a_per_centre.csv", per_centre)


def report_b(meta):
    ens = {}
    for a in B_ARMS:
        rs = []
        for s in e54.SEEDS:
            with np.load(OUT / "oof" / f"b_{a}__binary__s{s}.npz") as d:
                rs.append({k: d[k] for k in d.files})
        for r in rs:
            assert np.array_equal(r["patient_key"], rs[0]["patient_key"]) and np.array_equal(r["y"], rs[0]["y"])
        ens[a] = (rs[0]["patient_key"], rs[0]["y"], np.mean([r["p_net"] for r in rs], 0), np.mean([r["call"] for r in rs], 0))
    keys, yall = ens["balanced"][0], ens["balanced"][1]
    pops = {"rectum": np.array([meta[k]["location"] == "rectum" for k in keys]), "all": np.ones(len(keys), bool)}
    scores, versus = [], []
    for pop, mask in pops.items():
        y = yall[mask]
        idx = e44.boot_indices(y, np.random.default_rng(0))
        samp, point = defaultdict(dict), defaultdict(dict)
        for a, (_, _, p, c) in ens.items():
            p, c = p[mask], c[mask]
            neg = (y == 1)
            spec = lambda r: (1 - c[r])[neg[r]].mean()
            samp["spec_at_sens95"][a] = np.array([spec(r) for r in idx])
            point["spec_at_sens95"][a] = float((1 - c)[neg].mean())
            P = np.stack([p, 1 - p], 1)
            samp["auroc"][a], point["auroc"][a] = e49.boot_auroc(y, p, idx), e44.auroc(y, P)
            samp["bal"][a], point["bal"][a] = e49.boot_bal(y, P.argmax(1), idx, 2), e44.bal_acc(y, P.argmax(1), 2)
            scores.append(dict(population=pop, arm=a, n=len(y), n_non_net=int(neg.sum()),
                               net_sensitivity=float(c[~neg].mean()), **{m: point[m][a] for m in point}))
        for m in samp:
            panel = []
            for a in B_ARMS[1:]:
                d = samp[m][a] - samp[m]["balanced"]
                lo, hi = np.percentile(d, [2.5, 97.5])
                panel.append(dict(population=pop, metric=m, arm=a, reference="balanced", n=len(y), score=point[m][a],
                                  ref_score=point[m]["balanced"], delta=point[m][a] - point[m]["balanced"],
                                  lo=lo, hi=hi, p=boot_p(d)))
            versus += [dict(r, p_holm=ph) for r, ph in zip(panel, e44.holm([r["p"] for r in panel]))]
    e101.write(OUT / "b_scores.csv", scores)
    e101.write(OUT / "b_versus.csv", versus)


def summary():
    for name in ("a_versus.csv", "b_versus.csv"):
        print(f"\n{name}")
        with (OUT / name).open() as fh:
            for r in csv.DictReader(fh):
                print(f"  {r.get('task', 'binary'):7s} {r['population']:7s} {r['metric']:15s} {r['arm']:13s} - "
                      f"{r['reference']:8s} {float(r['score']):.4f} vs {float(r['ref_score']):.4f} "
                      f"{float(r['delta']):+.4f} [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] Holm {float(r['p_holm']):.3f}")
    for name in ("b_scores.csv", "a_per_centre.csv"):
        print(f"\n{name}")
        with (OUT / name).open() as fh:
            for r in csv.DictReader(fh):
                print("  " + " ".join(f"{k}={v}" for k, v in r.items()))


def main():
    meta = e49.load_metadata()
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    wle, _, _, _ = e101.load()
    pa, pb = [], []
    for task in ("binary", "subtype"):
        for seed in e54.SEEDS:
            pa += run_a(task, seed, wle, centre)
    for seed in e54.SEEDS:
        pb += run_b(seed, wle, centre, meta)
    e101.write(OUT / "params_a.csv", pa)
    e101.write(OUT / "params_b.csv", pb)
    report_a(meta, centre)
    report_b(meta)
    summary()


if __name__ == "__main__":
    main()
