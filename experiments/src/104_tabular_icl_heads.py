"""Experiment 104: tabular in-context heads (TabICL, TabPFN) against ridge logistic on IDENTICAL patient tables
(literature round 7, lead 4; Codex A1; Claude session executor, 2026-12-10).

Heads (support / training set = the fit patients of each nested fold; 63's folds, seeds 42/123/7):
  tabicl    TabICL 2.2.1, checkpoint tabicl-classifier-v2-20260212.ckpt (BSD-3), defaults, random_state = seed
  tabpfn2   TabPFN 10.3.0, ModelVersion.V2, checkpoint tabpfn-v2-classifier-finetuned-zk73skhh.ckpt, defaults
  ridge     L2 logistic regression (unweighted), C in {0.001, 0.01, 0.1, 1, 10} chosen on select by log loss
  TabPFN v2.5 is NOT run: its weights need a browser login to a Prior Labs account and acceptance of a
  non-commercial licence (tabpfn.browser_auth), which is the user's decision. Add it as a head once accepted.
Tables (all preprocessing fitted on fit patients; median imputation; standardised):
  img        k fit-PCA components of the frozen GutCore patient-mean eval-view features (59's cache), k in {16, 32}
  img_proj   the same on 98's same-patient projector (retrained per fold, snapshot chosen on select by a ridge head)
  clin_surf  log recorded size, age, sex, location one-hot + 93's 26 non-geometry surface features
  img+clin_surf [PRIMARY table]; img+clin_nosize (size-free); img+clin_box (106's WLE box geometry instead of size)
  img+clin_surf+eus  EUS complete case: + 16 fit-PCA components of the USFM patient mean + 74's 11 echo features
  full_ridge baseline: ridge on all 1024 GutCore dims + clin_surf.
Per head and table: k chosen on select by log loss (raw probabilities); then ONE temperature fitted on the select
patients (calibrated probabilities, used for log loss / Brier / AUROC / G2); then a class-prior adjustment
(none vs divide by the fit class frequencies) chosen on select by balanced accuracy, used only for the argmax
(balanced accuracy). Every head gets the same three select-split choices.

PRIMARY panel (Holm within task x population x metric; populations all and rectum, EUS table on eus and
eus_rectum; 3-seed ensembles, paired class-stratified patient bootstrap):
  tabicl - ridge and tabpfn2 - ridge on img+clin_surf and on img; ridge(img+clin_surf) - full_ridge.
Secondary panel (own Holm): tabicl/tabpfn2 - ridge on clin_surf, img+clin_nosize, img+clin_box, img_proj,
img+clin_surf+eus.
Metrics: logloss [PRIMARY], brier, bal, auroc (binary); grading (subtype, NETs): G2 AP and G2 recall at the
threshold giving G1 specificity 0.90 on select NETs.
GATE (fixed before scoring): an in-context head wins if, against the temperature-calibrated ridge on the same
table, it has lower log loss with Holm p < 0.05 and balanced accuracy not lower by more than 0.01, OR higher G2 AP
or G2 recall at the select-fixed G1 specificity with Holm p < 0.05. A gain that disappears against the calibrated
ridge falsifies it. A DINOv2-L sensitivity arm follows only if a gain appears and depends on GutCore.

GPU (TabICL/TabPFN), ~1 h.
    python -m experiments.src.104_tabular_icl_heads
Outputs: experiments/results/104_tabular_icl_heads/{versus,scores,grading_versus,grading_scores,choices}.csv, oof/
"""
from __future__ import annotations

import argparse
import importlib
import warnings
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e92 = importlib.import_module("experiments.src.92_size_grading")
e93 = importlib.import_module("experiments.src.93_wle_handcrafted")
e98 = importlib.import_module("experiments.src.98_same_lesion_projector")
e101 = importlib.import_module("experiments.src.101_eus_pooling_decision")
e106 = importlib.import_module("experiments.src.106_size_surface_interaction")
OUT = screen.PROJECT_ROOT / "experiments/results/104_tabular_icl_heads"
HEADS = ("tabicl", "tabpfn2", "ridge")
TABLES = ("img", "img_proj", "clin_surf", "img_clin", "img_clin_nosize", "img_clin_box", "img_clin_eus")
KS = (16, 32)
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
SPEC = 0.90
LOCATIONS = None


def make_head(name, seed, device):
    if name == "tabicl":
        from tabicl import TabICLClassifier
        return TabICLClassifier(device=str(device), random_state=seed)
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=str(device), random_state=seed)


def proba(model, X, n):
    p = np.zeros((len(X), n))
    p[:, np.asarray(model.classes_, int)] = model.predict_proba(X)
    p = np.clip(p, 1e-6, 1)
    return p / p.sum(1, keepdims=True)


def fit_head(name, Xf, yf, Xs, ys, Xt, n, seed, device):
    """Raw (select, test) probabilities and the chosen C (ridge) or None."""
    if name == "ridge":
        best = None
        for C in C_GRID:
            m = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(Xf, yf)
            ps = proba(m, Xs, n)
            loss = e101.nll(ps, ys, False).mean()
            if best is None or loss < best[0] - 1e-12:
                best = (loss, C, ps, proba(m, Xt, n))
        return best[2], best[3], best[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = make_head(name, seed, device).fit(Xf, yf)
        return proba(m, Xs, n), proba(m, Xt, n), None


def temperature(ps, ys):
    lp = np.log(ps)
    r = minimize_scalar(lambda s: e101.nll(log_softmax(s * lp, axis=1), ys).mean(), bounds=(0.05, 20), method="bounded")
    return r.x


def g2q(p):
    return p[:, 1] / np.maximum(p[:, 0] + p[:, 1], 1e-12)


# ------------------------------------------------------------------------------------------ tables
def blocks(keys, nf, wle, meta, surf, geom, eus=None, echo=None, proj=None, k=16, seed=0):
    """Dict of fitted design blocks for the keys (first nf rows = fit)."""
    global LOCATIONS
    if LOCATIONS is None:
        LOCATIONS = sorted({v["location"] for v in meta.values()})

    def std(X):
        X = np.asarray(X, float)
        med = np.nanmedian(X[:nf], axis=0)
        X = np.where(np.isnan(X), med, X)
        return StandardScaler().fit(X[:nf]).transform(X)

    def pcs(M, kk):
        p = PCA(kk, random_state=seed).fit(M[:nf])
        return std(p.transform(M))

    out = {}
    W = np.stack([wle[k_] for k_ in keys])
    out["img"] = pcs(W, k)
    out["full"] = std(W)
    if proj is not None:
        out["img_proj"] = pcs(np.stack([proj[k_] for k_ in keys]), k)
    loc = np.array([[float(meta[k_]["location"] == l) for l in LOCATIONS] for k_ in keys])
    base = std([[meta[k_]["age"], meta[k_]["sex"]] for k_ in keys])
    size = std([[np.log(meta[k_]["size"]) if meta[k_]["size"] > 0 else np.nan] for k_ in keys])
    box = std([geom.get(k_, np.full(5, np.nan))[:4] for k_ in keys])
    sf = std([surf[k_][e106.SURF] for k_ in keys])
    out["clin_surf"] = np.concatenate([size, base, loc, sf], 1)
    out["clin_nosize"] = np.concatenate([base, loc, sf], 1)
    out["clin_box"] = np.concatenate([box, base, loc, sf], 1)
    if eus is not None:
        E = np.stack([eus[k_] for k_ in keys])
        out["eus"] = np.concatenate([pcs(E, 16), std([echo[k_] for k_ in keys])], 1)
    return out


def table(name, b):
    return {"img": b["img"], "img_proj": b.get("img_proj"), "clin_surf": b["clin_surf"],
            "img_clin": np.concatenate([b["img"], b["clin_surf"]], 1),
            "img_clin_nosize": np.concatenate([b["img"], b["clin_nosize"]], 1),
            "img_clin_box": np.concatenate([b["img"], b["clin_box"]], 1),
            "img_clin_eus": (np.concatenate([b["img"], b["clin_surf"], b["eus"]], 1) if "eus" in b else None),
            "full": np.concatenate([b["full"], b["clin_surf"]], 1)}[name]


# ------------------------------------------------------------------------------------------ run
def projector_means(feats, frames, fit, select, keys, labels_bin, seed, device):
    """98's same-patient projector for this fold; snapshot chosen on select by a ridge head on the binary task."""
    snaps, norm = e98.train(feats, frames, fit, "same_patient", seed, device)
    best = None
    for step, st in snaps.items():
        P = e98.project(feats, frames, keys, st, norm, device)
        sel, _ = e98.head(P, fit, select, select, labels_bin, 2, seed)
        if best is None or sel > best[0] + 1e-12:
            best = (sel, P)
    return best[1]


def run(seed, data, device):
    wle, frames_w, eus, echo, meta, surf, geom, feats, frames = data
    rows = defaultdict(list)          # (cond, task) -> oof rows
    g2 = defaultdict(list)
    choices = []
    splits = {t: list(screen.splits(t, seed)) for t in ("binary", "subtype")}
    for fold in range(len(splits["binary"])):
        _, fit, select, test, lab_bin, paired = splits["binary"][fold]
        keys = fit + select + test
        nf, ns = len(fit), len(select)
        proj = projector_means(feats, frames, fit, select, keys, lab_bin, seed * 100 + fold, device)
        ekeys = [k for k in keys if k in eus and k in echo]
        enf, ens = sum(k in eus for k in fit), sum(k in eus for k in select)
        assert ekeys[:enf] == [k for k in fit if k in eus] and len(ekeys[enf:enf + ens]) == ens
        bk = {k: blocks(keys, nf, wle, meta, surf, geom, proj=proj, k=k, seed=seed) for k in KS}
        bk_e = {k: blocks(ekeys, enf, wle, meta, surf, geom, eus, echo, k=k, seed=seed) for k in KS}
        for task in ("binary", "subtype"):
            labels = splits[task][fold][4]
            n = len(screen.patient_classes(task))
            for tname in TABLES + ("full",):
                eus_t = tname == "img_clin_eus"
                kk = ekeys if eus_t else keys
                f_n, s_n = (enf, ens) if eus_t else (nf, ns)
                y = np.array([labels[k] for k in kk])
                yf, ys = y[:f_n], y[f_n:f_n + s_n]
                prior = np.bincount(yf, minlength=n) / f_n
                for head in (("ridge",) if tname == "full" else HEADS):
                    best = None
                    for k in ((None,) if tname in ("clin_surf", "full") else KS):
                        X = table(tname, (bk_e if eus_t else bk)[k or 16])
                        ps, pt, C = fit_head(head, X[:f_n], yf, X[f_n:f_n + s_n], ys, X[f_n + s_n:], n, seed, device)
                        loss = e101.nll(ps, ys, False).mean()
                        if best is None or loss < best[0] - 1e-12:
                            best = (loss, k, C, ps, pt)
                    _, k, C, ps, pt = best
                    s = temperature(ps, ys)
                    cs, ct = softmax(s * np.log(ps), axis=1), softmax(s * np.log(pt), axis=1)
                    adj_s = cs / prior
                    use_adj = e54.bal_acc(ys, adj_s.argmax(1), n) > e54.bal_acc(ys, cs.argmax(1), n) + 1e-12
                    at = ct / prior if use_adj else ct
                    at = at / at.sum(1, keepdims=True)
                    cond = f"{head}__{tname}"
                    test_keys = kk[f_n + s_n:]
                    rows[(cond, task)] += [(key, fold, labels[key], key in paired, p) for key, p in zip(test_keys, ct)]
                    rows[(cond + "__adj", task)] += [(key, fold, labels[key], key in paired, p) for key, p in zip(test_keys, at)]
                    if task == "subtype":
                        qs = g2q(cs)
                        thr = np.quantile(qs[ys == 0], SPEC)
                        g2[cond] += [(key, labels[key], float(q > thr)) for key, q in zip(test_keys, g2q(ct)) if labels[key] <= 1]
                    choices.append(dict(seed=seed, fold=fold, task=task, table=tname, head=head, k=k, C=C,
                                        temperature=float(s), prior_adjust=bool(use_adj)))
                print(f"s{seed} fold {fold} {task} {tname} done", flush=True)
    return rows, g2, choices


def save(rows, g2, seed):
    for (cond, task), data in rows.items():
        screen.save_oof(OUT, cond, task, seed, data)
    for cond, data in g2.items():
        k, y, c = zip(*sorted(data))
        np.savez(OUT / "oof" / f"{cond}__g2calls__s{seed}.npz", patient_key=np.array(k), y=np.array(y), call=np.array(c))


# ------------------------------------------------------------------------------------------ report
PRIMARY = [("tabicl__img_clin", "ridge__img_clin"), ("tabpfn2__img_clin", "ridge__img_clin"),
           ("tabicl__img", "ridge__img"), ("tabpfn2__img", "ridge__img"), ("ridge__img_clin", "ridge__full")]
SECONDARY = [(f"{h}__{t}", f"ridge__{t}") for t in ("clin_surf", "img_clin_nosize", "img_clin_box", "img_proj")
             for h in ("tabicl", "tabpfn2")]
EUS_PANEL = [(f"{h}__img_clin_eus", "ridge__img_clin_eus") for h in ("tabicl", "tabpfn2")]


def load_ens(cond, task):
    runs = [screen.read_oof(OUT / "oof" / f"{cond}__{task}__s{s}.npz") for s in e54.SEEDS]
    for r in runs:
        assert np.array_equal(r["patient_key"], runs[0]["patient_key"]) and np.array_equal(r["y"], runs[0]["y"])
    return runs[0]["patient_key"], runs[0]["y"], runs[0]["paired"], np.mean([r["probs"] for r in runs], 0)


def panel(task, contrasts, family, pops, meta):
    out, scores = [], []
    conds = sorted({c for ab in contrasts for c in ab})
    E = {c: load_ens(c, task) for c in conds}
    A = {c: load_ens(c + "__adj", task) for c in conds}
    keys, y0, paired = E[conds[0]][0], E[conds[0]][1], E[conds[0]][2]
    for c in conds:
        assert np.array_equal(E[c][0], keys) and np.array_equal(A[c][0], keys)
    rect = np.array([meta[k]["location"] == "rectum" for k in keys])
    masks = {"all": np.ones(len(keys), bool), "rectum": rect, "eus": paired, "eus_rectum": paired & rect}
    n = E[conds[0]][3].shape[1]
    for pop in pops:
        m = masks[pop]
        y = y0[m]
        idx = e44.boot_indices(y, np.random.default_rng(0))
        samp, point = defaultdict(dict), defaultdict(dict)
        for c in conds:
            p, pa = E[c][3][m], A[c][3][m]
            ll, br = e101.nll(p, y, False), e101.brier(p, y)
            samp["logloss"][c], point["logloss"][c] = ll[idx].mean(1), ll.mean()
            samp["brier"][c], point["brier"][c] = br[idx].mean(1), br.mean()
            samp["bal"][c], point["bal"][c] = e49.boot_bal(y, pa.argmax(1), idx, n), e44.bal_acc(y, pa.argmax(1), n)
            if n == 2:
                samp["auroc"][c], point["auroc"][c] = e49.boot_auroc(y, p[:, 0], idx), e44.auroc(y, p)
            scores.append(dict(family=family, task=task, population=pop, condition=c, n=len(y),
                               **{mm: point[mm][c] for mm in point}))
        for metric in samp:
            rows = []
            for a, b in contrasts:
                d = samp[metric][a] - samp[metric][b]
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append(dict(family=family, task=task, population=pop, metric=metric, arm=a, reference=b, n=len(y),
                                 score=point[metric][a], ref_score=point[metric][b], delta=point[metric][a] - point[metric][b],
                                 lo=lo, hi=hi, p=e101.boot_p(d)))
            out += [dict(r, p_holm=ph) for r, ph in zip(rows, e44.holm([r["p"] for r in rows]))]
    return out, scores


def grading(contrasts, family, meta):
    out, scores = [], []
    conds = sorted({c for ab in contrasts for c in ab})
    q, calls = {}, {}
    for c in conds:
        keys, y, _, p = load_ens(c, "subtype")
        net = y <= 1
        q[c] = (keys[net], y[net], g2q(p)[net])
        cs = []
        for s in e54.SEEDS:
            with np.load(OUT / "oof" / f"{c}__g2calls__s{s}.npz") as d:
                assert np.array_equal(d["patient_key"], keys[net])
                cs.append(d["call"])
        calls[c] = np.mean(cs, 0)
    keys, y = q[conds[0]][0], q[conds[0]][1]
    pos = y == 1
    idx = e44.boot_indices(y, np.random.default_rng(0))
    samp, point = defaultdict(dict), defaultdict(dict)
    for c in conds:
        samp["g2_ap"][c], point["g2_ap"][c] = e92.boot_ap(pos, q[c][2], idx), e92.ap(pos, q[c][2])
        samp["g2_recall_at_spec90"][c] = np.array([calls[c][r][pos[r]].mean() for r in idx])
        point["g2_recall_at_spec90"][c] = float(calls[c][pos].mean())
        scores.append(dict(family=family, condition=c, n=len(y), n_g2=int(pos.sum()), g2_ap=point["g2_ap"][c],
                           g2_recall_at_spec90=point["g2_recall_at_spec90"][c], g1_specificity=float(1 - calls[c][~pos].mean())))
    for metric in samp:
        rows = []
        for a, b in contrasts:
            d = samp[metric][a] - samp[metric][b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(family=family, metric=metric, arm=a, reference=b, n=len(y), score=point[metric][a],
                             ref_score=point[metric][b], delta=point[metric][a] - point[metric][b], lo=lo, hi=hi,
                             p=e101.boot_p(d)))
        out += [dict(r, p_holm=ph) for r, ph in zip(rows, e44.holm([r["p"] for r in rows]))]
    return out, scores


def report():
    meta = e49.load_metadata()
    versus, scores, gv, gs = [], [], [], []
    for task in ("binary", "subtype"):
        for contrasts, family, pops in ((PRIMARY, "primary", ("all", "rectum")), (SECONDARY, "secondary", ("all", "rectum")),
                                        (EUS_PANEL, "eus", ("eus", "eus_rectum"))):
            v, s = panel(task, contrasts, family, pops, meta)
            versus += v
            scores += s
    for contrasts, family in ((PRIMARY, "primary"), (SECONDARY, "secondary")):
        v, s = grading(contrasts, family, meta)
        gv += v
        gs += s
    for name, rows in (("versus", versus), ("scores", scores), ("grading_versus", gv), ("grading_scores", gs)):
        e92.write(OUT / f"{name}.csv", rows)
    for r in versus:
        if r["metric"] in ("logloss", "bal") and r["family"] in ("primary", "eus"):
            print(f"{r['task']:7s} {r['population']:10s} {r['metric']:7s} {r['arm']:22s} - {r['reference']:20s} "
                  f"{r['score']:.4f} vs {r['ref_score']:.4f} {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] Holm {r['p_holm']:.3f}")
    for r in gv:
        if r["family"] == "primary":
            print(f"G2 {r['metric']:20s} {r['arm']:22s} - {r['reference']:20s} {r['score']:.3f} vs {r['ref_score']:.3f} "
                  f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] Holm {r['p_holm']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not args.report:
        wle, frames_w, eus, echo = e101.load()
        meta = e49.load_metadata()
        feats, frames = e98.load()
        data = (wle, frames_w, eus, echo, meta, e93.patient_features(), e106.wle_geometry(), feats, frames)
        choices = []
        for seed in e54.SEEDS:
            if (OUT / "oof" / f"ridge__full__subtype__s{seed}.npz").exists():
                continue
            rows, g2, ch = run(seed, data, torch.device(args.device))
            save(rows, g2, seed)
            choices += ch
            e92.write(OUT / f"choices_s{seed}.csv", ch)
    report()


if __name__ == "__main__":
    main()
