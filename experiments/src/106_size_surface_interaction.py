"""Experiment 106: does lesion size modify what the WLE surface says about NET grade? (size x surface)
(literature round 7, lead 6; Codex C2; Claude session executor, 2026-12-10).

G2 vs G1 among the 455 NETs, on 63's nested subtype folds restricted to NETs (seeds 42/123/7). Every head is a
plain L2 logistic regression fitted on the fit NETs, C in {0.001, 0.01, 0.1, 1, 10} chosen on the select NETs by
log loss. Blocks (all standardised on fit, missing values imputed with the fit median):
  size   log recorded size (cm)
  geom   WLE box geometry as a size proxy: median sqrt(box area / image area) over frames, log image width and
         height in pixels (original dims), SD of the per-frame box fraction across frames, one-frame flag
  surf   93's 28 hand-crafted WLE features MINUS the two geometry ones (aspect, sqrt_area): 26 colour, vessel
         and surface features (patient means)
  wle    frozen GutCore WLE grade logit: logistic G2-vs-G1 on the standardised patient-mean eval-view features
         (59's cache), C in 1e-4..1e-1 on select by log loss; cross-fitted (5 folds) for fit patients
  ONE prespecified interaction: size proxy x centre_rim_L (93's centre-minus-rim lightness inside the box,
         the central-depression cue), product of the fit-standardised terms, re-standardised.
Arms: size_only (size); size_free (surf + wle); size_add (size + surf + wle); size_int (size_add + log size x
centre_rim_L); geom_add (geom + surf + wle); geom_int (geom_add + box fraction x centre_rim_L).

Scored on the outer-test NETs (3-seed mean P(G2)); populations net (455), net_rectal (454), and descriptive
net_centre1 (Centre 1 NETs; 41 of 44 G2 are Centre 1). Paired, G1/G2-stratified patient bootstrap (2000).
Metric families (Holm within each family x population):
  within_band_auroc [PRIMARY]  G2-vs-G1 concordance over pairs in the same recorded size band (< 1 cm, >= 1 cm;
                               the one NET without size is left out of the bands)
  recall_lt1cm_at_spec90 [PRIMARY] G2 recall among < 1 cm NETs at the threshold that keeps G1 specificity 0.90
                               on that seed-fold's SELECT NETs (all sizes); calls averaged over the 3 seeds
  auroc, ap                    secondary
Contrasts: size_int - size_add [PRIMARY], geom_int - geom_add, size_add - size_free, geom_add - size_free,
size_add - size_only.
GATE (fixed before scoring): the interaction is supported if size_int - size_add > 0 with Holm p < 0.05 in
within_band_auroc or in recall_lt1cm_at_spec90 on all NETs; geom_int - geom_add is the geometry replicate. More
G2 calls with lower G1 specificity are not a win (test G1 specificity is reported beside the recall). Recorded size
is undefined in the CAD-SEL paper, so any size effect is an association, not a measurement claim.

CPU, a few minutes (the first run reads 2817 WLE image headers for the geometry block).
    python -m experiments.src.106_size_surface_interaction
Outputs: experiments/results/106_size_surface_interaction/{scores,versus,params}.csv, wle_geometry.npz, oof/
"""
from __future__ import annotations

import csv
import importlib
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e91 = importlib.import_module("experiments.src.91_cross_modal_alignment")
e92 = importlib.import_module("experiments.src.92_size_grading")
e93 = importlib.import_module("experiments.src.93_wle_handcrafted")
from cadsel.joint_fusion_data import _boxes_for  # noqa: E402

OUT = screen.PROJECT_ROOT / "experiments/results/106_size_surface_interaction"
ARMS = ("size_only", "size_free", "size_add", "size_int", "geom_add", "geom_int")
CONTRASTS = [("size_int", "size_add"), ("geom_int", "geom_add"), ("size_add", "size_free"),
             ("geom_add", "size_free"), ("size_add", "size_only")]
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
C_WLE = (1e-4, 1e-3, 1e-2, 1e-1)
SPEC = 0.90
SURF = [i for i, n in enumerate(e93.NAMES) if n not in ("aspect", "sqrt_area")]
CRL = e93.NAMES.index("centre_rim_L")


def wle_geometry() -> dict:
    """patient -> (median box fraction, log width, log height, SD of box fraction, one-frame flag)."""
    path = OUT / "wle_geometry.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return {str(k): v for k, v in zip(d["patient_key"], d["features"])}
    per = defaultdict(list)
    for s in screen.get_spec("cadsel").manifest():
        if s.modality != "WLE":
            continue
        with Image.open(s.image) as im:
            W, H = im.size
        boxes = _boxes_for(s, W, H)
        if not boxes:
            continue
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        per[s.patient_key].append((np.sqrt((x2 - x1) * (y2 - y1) / (W * H)), np.log(W), np.log(H)))
    out = {}
    for k, v in per.items():
        v = np.array(v)
        out[k] = np.array([np.median(v[:, 0]), np.median(v[:, 1]), np.median(v[:, 2]),
                           v[:, 0].std() if len(v) > 1 else 0.0, float(len(v) == 1)])
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted(out)
    np.savez(path, patient_key=np.array(keys), features=np.stack([out[k] for k in keys]),
             names=np.array(["box_frac", "log_width", "log_height", "box_frac_sd", "one_frame"]))
    return out


def logistic(C, seed):
    return LogisticRegression(C=C, max_iter=5000, random_state=seed)


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_select(Xf, yf, Xs, ys, grid, seed):
    best = None
    for C in grid:
        m = logistic(C, seed).fit(Xf, yf)
        loss = logloss(ys, m.predict_proba(Xs)[:, 1])
        if best is None or loss < best[0] - 1e-12:
            best = (loss, C, m)
    return best[1], best[2]


def wle_logit(wle, fit, select, test, yf, ys, seed):
    """Frozen GutCore G2-vs-G1 logit: select/test from the fit model, fit patients cross-fitted."""
    Xf, Xs, Xt = (np.stack([wle[k] for k in part]) for part in (fit, select, test))
    sc = StandardScaler().fit(Xf)
    C, m = fit_select(sc.transform(Xf), yf, sc.transform(Xs), ys, C_WLE, seed)
    out = dict(zip(select + test, m.decision_function(sc.transform(np.concatenate([Xs, Xt])))))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xf, yf):
        s2 = StandardScaler().fit(Xf[tr])
        m2 = logistic(C, seed).fit(s2.transform(Xf[tr]), yf[tr])
        out.update(zip([fit[i] for i in te], m2.decision_function(s2.transform(Xf[te]))))
    return C, out


def design(arm, keys, size, geom, surf, wle_s, fit_n):
    """Raw design for the keys (fit rows first, fit_n of them); imputation and scaling fitted on fit rows."""
    blocks = []
    if arm in ("size_only", "size_add", "size_int"):
        blocks.append(np.array([[np.log(size[k]) if size[k] > 0 else np.nan] for k in keys]))
    if arm in ("geom_add", "geom_int"):
        blocks.append(np.stack([geom.get(k, np.full(5, np.nan)) for k in keys]))
    if arm != "size_only":
        blocks.append(np.stack([surf[k][SURF] for k in keys]))
        blocks.append(np.array([[wle_s[k]] for k in keys]))
    X = np.concatenate(blocks, 1)
    med = np.nanmedian(X[:fit_n], axis=0)
    X = np.where(np.isnan(X), med, X)
    sc = StandardScaler().fit(X[:fit_n])
    X = sc.transform(X)
    if arm in ("size_int", "geom_int"):
        crl = np.array([surf[k][CRL] for k in keys])
        crl = (crl - crl[:fit_n].mean()) / crl[:fit_n].std()
        inter = X[:, 0] * crl                      # column 0 = log size or box fraction (standardised)
        inter = (inter - inter[:fit_n].mean()) / inter[:fit_n].std()
        X = np.concatenate([X, inter[:, None]], 1)
    return X


def run(seed, wle, size, geom, surf):
    preds = {a: {} for a in ARMS}
    calls = {a: {} for a in ARMS}
    params = []
    for fold, fit, select, test, labels, paired in screen.splits("subtype", seed):
        fit, select, test = ([k for k in part if labels[k] in (0, 1)] for part in (fit, select, test))
        yf, ys = (np.array([labels[k] for k in part]) for part in (fit, select))
        Cw, wle_s = wle_logit(wle, fit, select, test, yf, ys, seed)
        keys = fit + select + test
        nf, ns = len(fit), len(select)
        row = dict(seed=seed, fold=fold, n_fit=nf, n_fit_g2=int(yf.sum()), n_select_g2=int(ys.sum()),
                   n_test=len(test), C_wle=Cw)
        for arm in ARMS:
            X = design(arm, keys, size, geom, surf, wle_s, nf)
            C, m = fit_select(X[:nf], yf, X[nf:nf + ns], ys, C_GRID, seed)
            ps, pt = m.predict_proba(X[nf:nf + ns])[:, 1], m.predict_proba(X[nf + ns:])[:, 1]
            thr = np.quantile(ps[ys == 0], SPEC)
            for k, p in zip(test, pt):
                preds[arm][k] = (fold, labels[k], p)
                calls[arm][k] = float(p > thr)
            row[f"C_{arm}"] = C
        params.append(row)
        print(f"s{seed} fold {fold}: " + " ".join(f"{a} C={row[f'C_{a}']}" for a in ARMS), flush=True)
    for arm in ARMS:
        keys = sorted(preds[arm])
        path = OUT / "oof" / f"{arm}__g2__s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, patient_key=np.array(keys), fold=np.array([preds[arm][k][0] for k in keys]),
                 y=np.array([preds[arm][k][1] for k in keys]), p_g2=np.array([preds[arm][k][2] for k in keys]),
                 call=np.array([calls[arm][k] for k in keys]))
    return params


# ------------------------------------------------------------------------------------------ metrics
def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, 0
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), len(pos) * len(neg)


def within_band(y, s, band, rows):
    num = den = 0.0
    for b in (0, 1):
        m = band[rows] == b
        a, w = auc(s[rows][m & (y[rows] == 1)], s[rows][m & (y[rows] == 0)])
        if w:
            num, den = num + a * w, den + w
    return num / den


def ap(y, s):
    order = np.argsort(-s, kind="stable")
    hits = y[order] == 1
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec[hits].mean()) if hits.any() else np.nan


def metric(name, y, s, c, band, small, rows):
    if name == "within_band_auroc":
        return within_band(y, s, band, rows)
    if name == "recall_lt1cm_at_spec90":
        m = small[rows] & (y[rows] == 1)
        return float(c[rows][m].mean())
    if name == "auroc":
        return auc(s[rows][y[rows] == 1], s[rows][y[rows] == 0])[0]
    return ap(y[rows], s[rows])


METRICS = ("within_band_auroc", "recall_lt1cm_at_spec90", "auroc", "ap")


def report():
    meta = e49.load_metadata()
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    ens = {}
    for arm in ARMS:
        runs = []
        for s in e54.SEEDS:
            with np.load(OUT / "oof" / f"{arm}__g2__s{s}.npz") as d:
                runs.append({k: d[k] for k in d.files})
        for r in runs:
            assert np.array_equal(r["patient_key"], runs[0]["patient_key"]) and np.array_equal(r["y"], runs[0]["y"])
        ens[arm] = (runs[0]["patient_key"], runs[0]["y"], np.mean([r["p_g2"] for r in runs], 0),
                    np.mean([r["call"] for r in runs], 0))
    keys, y = ens[ARMS[0]][0], ens[ARMS[0]][1]
    for arm in ARMS:
        assert np.array_equal(ens[arm][0], keys)
    size = np.array([meta[k]["size"] for k in keys])
    band = np.where(np.isnan(size), -1, (size >= 1).astype(int))
    small = size < 1
    pops = {"net": np.ones(len(keys), bool),
            "net_rectal": np.array([meta[k]["location"] == "rectum" for k in keys]),
            "net_centre1": np.array([centre[k] == "Center-1" for k in keys])}
    scores, versus = [], []
    for pop, mask in pops.items():
        base = np.flatnonzero(mask)
        yp = y[base]
        rel = e44.boot_indices(yp, np.random.default_rng(0))
        idx = base[rel]                              # (B, n) indices into the full arrays
        samples = {m: {} for m in METRICS}
        for arm in ARMS:
            _, _, s, c = ens[arm]
            row = dict(population=pop, arm=arm, n=int(mask.sum()), n_g2=int(yp.sum()),
                       n_g2_lt1cm=int((small[base] & (yp == 1)).sum()),
                       g1_spec_lt1cm=float(1 - c[base][small[base] & (yp == 0)].mean()),
                       g1_spec_all=float(1 - c[base][yp == 0].mean()))
            for m in METRICS:
                row[m] = metric(m, y, s, c, band, small, base)
                samples[m][arm] = np.array([metric(m, y, s, c, band, small, r) for r in idx])
                row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(samples[m][arm], [2.5, 97.5])
            scores.append(row)
        for m in METRICS:
            panel = []
            for a, b in CONTRASTS:
                d = samples[m][a] - samples[m][b]
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                sa = next(r[m] for r in scores if r["population"] == pop and r["arm"] == a)
                sb = next(r[m] for r in scores if r["population"] == pop and r["arm"] == b)
                panel.append(dict(population=pop, metric=m, arm=a, reference=b, n=int(mask.sum()), score=sa,
                                  ref_score=sb, delta=sa - sb, lo=lo, hi=hi, p=p))
            for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
                versus.append(dict(r, p_holm=ph))
    e92.write(OUT / "scores.csv", scores)
    e92.write(OUT / "versus.csv", versus)
    print("\nscores (3-seed ensembles)")
    for r in scores:
        print(f"  {r['population']:11s} {r['arm']:9s} wbAUROC {r['within_band_auroc']:.3f} "
              f"[{r['within_band_auroc_lo']:.3f}, {r['within_band_auroc_hi']:.3f}] AUROC {r['auroc']:.3f} AP {r['ap']:.3f} "
              f"G2rec<1cm {r['recall_lt1cm_at_spec90']:.3f} (n {r['n_g2_lt1cm']}) G1spec<1cm {r['g1_spec_lt1cm']:.3f} "
              f"G1spec {r['g1_spec_all']:.3f}")
    print("\nversus (Holm per population x metric)")
    for r in versus:
        print(f"  {r['population']:11s} {r['metric']:22s} {r['arm']:9s} - {r['reference']:9s} {r['score']:.3f} vs "
              f"{r['ref_score']:.3f} {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] Holm {r['p_holm']:.3f}")


def main():
    meta = e49.load_metadata()
    size = {k: v["size"] for k, v in meta.items()}
    geom = wle_geometry()
    surf = e93.patient_features()
    with np.load(e91.cache_file("gutcore_vitl14")) as d:
        wle = e91.patient_means(d["WLE_feats"][:, 0].astype(np.float64), d["WLE_patient"], d["WLE_image"])
    params = []
    for seed in e54.SEEDS:
        params += run(seed, wle, size, geom, surf)
    e92.write(OUT / "params.csv", params)
    report()


if __name__ == "__main__":
    main()
