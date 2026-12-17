"""Experiment 101: what EUS adds on the probability and decision scales, against a CALIBRATED WLE model
(literature round 7, lead 1; Codex G1 + G2 + J1; Claude session executor, 2026-12-10).

Frozen-feature heads, so every second-stage map is fitted on scores that are cross-fitted inside the fit
split (the OOF files of the fine-tuned models hold outer-test predictions only, so they get a fixed-weight,
descriptive panel instead).

Base models (per task, seed, outer fold; nested folds of 63/94):
  * WLE: standardised logistic regression (class-balanced) on the patient mean of frozen GutCore eval-view
    frame features (59's cache), C in 0.001..1 chosen on the select patients by log loss after the prior
    correction below. Select/test scores from the model fitted on all fit patients; fit scores cross-fitted
    (5 stratified folds inside fit, scaler refitted per fold).
  * EUS: the same on Z = 32 fit-PCA components of the frozen USFM patient mean + 74's 11 echo features
    (94's design), EUS patients only; fit scores cross-fitted with PCA and scaler refitted per inner fold.
  * z_W, z_E = log-softmax of the class-balanced logits. Prior correction lpi = log class frequencies of the
    fit EUS patients (+0.5 pseudocount): a balanced model's implied prior is uniform, so lpi is added once.

Arms on EUS patients (all maps fitted by mean log loss on the cross-fitted fit EUS patients; probabilities
clipped at 1e-6 in every loss):
  wle_cal      softmax(a z_W + lpi)                                     1 parameter (temperature)
  eus_cal      softmax(a z_E + lpi)                                     1 parameter
  late_eq_cal  equal linear pool p = (pW + pE)/2, then softmax(s (log p - lpi) + lpi)    1 parameter
  linear_w     the same with a fitted weight w                          2 parameters (w, s)
  log_w        logarithmic pool softmax(a z_W + b z_E + lpi)            2 parameters (weight and temperature)
  pool_sel     linear_w or log_w, whichever has the lower select log loss (form chosen on select)
  correction   94's correction fitted by likelihood: softmax(log wle_cal + Z W + b), unweighted CE + lambda
               ||W||^2, lambda in 94's grid (inf = no correction) chosen on select by log loss
  descriptive, uncalibrated (as in 94): wle_raw softmax(z_W); late94 (softmax(z_W)+softmax(z_E))/2;
               poe94 softmax(log softmax(z_W) + log softmax(z_E))
Patients without EUS get wle_cal (wle_raw for the raw arms); no panel scores them.
Subtype has exactly one temperature-like parameter per arm except the 2-parameter pools.

Shuffle control (94's): on each test fold, permute the EUS scores (z_E) among test EUS patients within
centre x rectal x size band (< 1 cm / >= 1 cm) groups, 20 permutations, and recompute pool_sel with its fitted
parameters. pool_sel_shuffled = per-patient loss averaged over permutations (3-seed ensemble per permutation).

PANEL 1, prespecified (frozen arms, 3-seed ensembles; populations "eus" (421) and "eus_rectum" (361); paired
class-stratified patient bootstrap, 2000 resamples; Holm within each task x population x metric family):
  contrasts: pool_sel - wle_cal [PRIMARY], linear_w - wle_cal, log_w - wle_cal, late_eq_cal - wle_cal,
             correction - wle_cal, log_w - linear_w, pool_sel - pool_sel_shuffled [shuffle control]
  metric families: logloss [PRIMARY], brier; bal and auroc (binary) as secondary families (no shuffle row).
  Descriptive family (own Holm): wle_raw, late94, poe94, eus_cal vs wle_cal.
  Also per arm: calibration intercept/slope (binary, 96's line), multiclass slope b of softmax(b log p),
  top-label ECE; how often pool_sel / correction change the argmax vs wle_cal (fixed, broken, both wrong)
  and the log-loss change among patients whose argmax is unchanged.
GATE 1 (fixed before scoring): EUS adds probability information if pool_sel - wle_cal log loss < 0 with
  Holm p < 0.05 in the "eus" population of a task AND pool_sel - pool_sel_shuffled < 0 with Holm p < 0.05
  (patient-specific, not centre/rectal/size-group information). If the gain vanishes against the calibrated
  WLE, that is the reportable answer. The rectal EUS population is always reported.

PANEL 2, decision (binary task, EUS patients = the historically referred, paired population; the estimand):
  Research action: NET-directed management iff P(NET) >= p_t. Utility per patient: +1 for a NET managed as
  NET, -p_t/(1-p_t) for a non-NET managed as NET, 0 otherwise (net benefit units). EUS burden c per EUS
  ordered (same units). Grids p_t in {0.1, 0.2, 0.3, 0.4}, c in {0, 0.01, 0.02, 0.05}; these are ASSUMPTIONS
  (agy section 5 gives summary-level ranges: p_t 0.01-0.10 to rule out high-risk lesions, 0.20-0.40 for EUS
  triage). PRIMARY point: p_t = 0.2, c = 0.02.
  Before EUS the action uses wle_cal; after EUS it uses pool_sel. Per fit EUS patient (cross-fitted scores),
  dU = U(action from pool_sel) - U(action from wle_cal). Pre-EUS features: d = logit P_cal(NET) - logit p_t,
  |d|, leave-one-frame-out WLE logit SD and max change (J1; 0 for one-frame patients, plus a one-frame flag),
  log frame count, rectal, 92's WLE box geometry (sqrt area fraction, long side; fit-median imputed).
  Recorded size is NOT used: its provenance is unknown and it may be an EUS measurement.
  Policy forms: none; all; F1 order iff |d| < delta (delta maximises fit net benefit - c * rate);
  F2 ridge regression of dU on the pre-EUS features (alpha by RidgeCV inside fit), order iff predicted dU > c.
  The form is chosen on the select EUS patients by realised net benefit - c * rate (ties: earlier in that list).
  Outer test comparators at the policy's own ordering volume k per fold: cascade69 (k most uncertain by
  1 - max P_cal, 69's rule), cascade_pt (k smallest |d|), random (mean of 50 random sets of k); plus order none
  and order all. Per-patient utility = mean over the 3 seeds' nested pipelines.
  Contrasts at the primary point, Holm over 5: policy - cascade69 [PRIMARY], policy - cascade_pt,
  policy - random, policy - none, policy - all. Populations eus, eus_rectum. Curves over the grids are
  descriptive (bootstrap CIs, no Holm).
GATE 2 (fixed before scoring): decision win iff policy - cascade69 net benefit > 0 with Holm p < 0.05 at the
  primary point (comparable ordering rate by construction).

PANEL 3, fine-tuned models, descriptive only (fixed weights, nothing fitted): 3-seed ensembles of the
fine-tuned GutCore WLE and USFM EUS models (96's loaders) on EUS patients: wle_ft, eus_ft, late_ft (equal
linear pool), logpool_ft (softmax(0.5 log pW + 0.5 log pE)), poe_ft (softmax(log pW + log pE)) and the
GutCore+USFM two-tower two_tower_ft. Contrasts vs wle_ft (logloss, brier) and logpool_ft - late_ft; Holm per
task x population x metric. Calibration intercept/slope and argmax changes as above.

POST-HOC (added after Panels 1-3 were scored, 2026-12-10, outside every Holm family above): the same
within-group shuffle for the correction arm (its EUS design Z permuted with the same permutations), reported
as correction - correction_shuffled in its own 'posthoc' family, because correction was the only arm with a
Holm-significant log-loss gain and Panel 1 had no shuffle row for it.

CPU only, ~2 min.
    python -m experiments.src.101_eus_pooling_decision            # fit + report
    python -m experiments.src.101_eus_pooling_decision --report   # report from saved OOFs
Outputs: experiments/results/101_eus_pooling_decision/{losses,descriptive,calibration,argmax,params,
posthoc_correction_shuffle,decision_curve,decision_versus,finetuned_losses,finetuned_calibration,finetuned_argmax}.csv, oof/, shuffle/,
decision/.
"""
from __future__ import annotations

import argparse
import csv
import importlib
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e91 = importlib.import_module("experiments.src.91_cross_modal_alignment")
e92 = importlib.import_module("experiments.src.92_size_grading")
e94 = importlib.import_module("experiments.src.94_eus_correction")
OUT = screen.PROJECT_ROOT / "experiments/results/101_eus_pooling_decision"

EPS = 1e-6
C_GRID = (0.001, 0.01, 0.1, 1.0)
LAMBDAS = e94.LAMBDAS
N_PCA, N_SHUFFLE, N_RANDOM = 32, 20, 50
CAL_ARMS = ("wle_cal", "eus_cal", "late_eq_cal", "linear_w", "log_w", "pool_sel", "correction")
RAW_ARMS = ("wle_raw", "late94", "poe94")
ARMS = CAL_ARMS + RAW_ARMS
P_T = (0.1, 0.2, 0.3, 0.4)
BURDEN = (0.0, 0.01, 0.02, 0.05)
PRIMARY = (0.2, 0.02)
FORMS = ("none", "all", "F1", "F2")
POLICY_ARMS = ("policy", "cascade69", "cascade_pt", "random", "none", "all")
PANEL1 = [("pool_sel", "wle_cal"), ("linear_w", "wle_cal"), ("log_w", "wle_cal"), ("late_eq_cal", "wle_cal"),
          ("correction", "wle_cal"), ("log_w", "linear_w"), ("pool_sel", "pool_sel_shuffled")]
DESCRIPTIVE = [("wle_raw", "wle_cal"), ("late94", "wle_cal"), ("poe94", "wle_cal"), ("eus_cal", "wle_cal")]
PANEL2 = [("policy", "cascade69"), ("policy", "cascade_pt"), ("policy", "random"), ("policy", "none"),
          ("policy", "all")]


# ----------------------------------------------------------------------------------------------- data
def load():
    """Patient-mean frozen GutCore WLE / USFM EUS features, WLE frames per patient, 74's echo features."""
    with np.load(e91.cache_file("gutcore_vitl14")) as d:
        wf, wp, wi = d["WLE_feats"][:, 0].astype(np.float64), d["WLE_patient"], d["WLE_image"]
        ef, ep, ei = d["EUS_feats"][:, 0].astype(np.float64), d["EUS_patient"], d["EUS_image"]
    wle, eus = e91.patient_means(wf, wp, wi), e91.patient_means(ef, ep, ei)
    by = defaultdict(list)
    for i, p in enumerate(wp):
        by[str(p)].append(i)
    frames = {p: wf[sorted(idx, key=lambda i: str(wi[i]))] for p, idx in by.items()}
    echo = importlib.import_module("experiments.src.74_eus_echo_features").patient_features()
    return wle, frames, eus, echo


def logistic(C, seed):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)


def log_prior(y, n):
    c = np.bincount(y, minlength=n) + 0.5
    return np.log(c / c.sum())


def nll(lp_or_p, y, is_log=True):
    """Per-patient log loss with probabilities clipped at EPS."""
    p = np.exp(lp_or_p) if is_log else lp_or_p
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))


def brier(p, y):
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)


# ------------------------------------------------------------------------------------------ base models
class Base:
    """Standardise (+ optional PCA) then class-balanced logistic; z = log-softmax of its logits."""

    def __init__(self, C, seed, n, pca=0):
        self.C, self.seed, self.n, self.pca = C, seed, n, pca

    def fit(self, X, y, extra=None):
        self.p = PCA(self.pca, random_state=self.seed).fit(X) if self.pca else None
        D = self._design(X, extra, fit=True)
        self.m = logistic(self.C, self.seed).fit(D, y)
        return self

    def _design(self, X, extra, fit=False):
        D = self.p.transform(X) if self.p is not None else X
        if extra is not None:
            D = np.concatenate([D, extra], 1)
        if fit:
            self.sc = StandardScaler().fit(D)
        return self.sc.transform(D)

    def z(self, X, extra=None):
        return log_softmax(e94.logits(self.m, self._design(X, extra), self.n), axis=1)

    def decision(self, X):
        """Binary logit (class 1 minus class 0) for rows of raw (non-PCA) features."""
        return self.m.decision_function(self._design(X, None))


def choose_and_crossfit(Xf, yf, Xs, ys, n, seed, lpi_sel, pca=0, extra_f=None, extra_s=None):
    """C on select by prior-corrected log loss; returns (C, full-fit model, cross-fitted fit z, per-fit-row
    inner model index, inner models)."""
    best = None
    for C in C_GRID:
        m = Base(C, seed, n, pca).fit(Xf, yf, extra_f)
        loss = nll(log_softmax(m.z(Xs, extra_s) + lpi_sel, axis=1), ys).mean()
        if best is None or loss < best[0] - 1e-12:
            best = (loss, C, m)
    _, C, full = best
    zf = np.zeros((len(yf), n))
    owner = np.zeros(len(yf), int)
    inner = []
    for j, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xf, yf)):
        m = Base(C, seed, n, pca).fit(Xf[tr], yf[tr], None if extra_f is None else extra_f[tr])
        zf[te] = m.z(Xf[te], None if extra_f is None else extra_f[te])
        owner[te] = j
        inner.append(m)
    return C, full, zf, owner, inner


# ------------------------------------------------------------------------------------------ pooling maps
def arm_logp(form, t, zW, zE, lpi):
    if form == "wle_cal":
        return log_softmax(t[0] * zW + lpi, axis=1)
    if form == "eus_cal":
        return log_softmax(t[0] * zE + lpi, axis=1)
    if form in ("late_eq_cal", "linear_w"):
        w, s = (0.5, t[0]) if form == "late_eq_cal" else (t[0], t[1])
        p = w * softmax(zW + lpi, axis=1) + (1 - w) * softmax(zE + lpi, axis=1)
        return log_softmax(s * (np.log(np.clip(p, EPS, 1.0)) - lpi) + lpi, axis=1)
    if form == "log_w":
        return log_softmax(t[0] * zW + t[1] * zE + lpi, axis=1)
    raise ValueError(form)


SPEC = {"wle_cal": ([(0.01, 10.0)], [[1.0], [0.3], [3.0]]),
        "eus_cal": ([(0.01, 10.0)], [[1.0], [0.3], [3.0]]),
        "late_eq_cal": ([(0.05, 20.0)], [[1.0], [0.5], [2.0]]),
        "linear_w": ([(0.0, 1.0), (0.05, 20.0)], [[0.5, 1.0], [0.8, 1.0], [0.2, 1.0], [0.5, 2.0]]),
        "log_w": ([(0.0, 10.0), (0.0, 10.0)], [[1.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.3, 0.3], [1.0, 0.5]])}


def fit_map(form, zW, zE, lpi, y):
    bounds, starts = SPEC[form]
    best = None
    for x0 in starts:
        r = minimize(lambda t: nll(arm_logp(form, t, zW, zE, lpi), y).mean(), np.array(x0, float),
                     method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def fit_correction_ll(offset, Z, y, n, lam):
    """argmin of mean CE(softmax(offset + Z W + b)) + lam ||W||^2 (unweighted: a probability model)."""
    Y = np.eye(n)[y]
    d = Z.shape[1]

    def f(theta):
        W, b = theta[:d * n].reshape(d, n), theta[d * n:]
        lp = log_softmax(offset + Z @ W + b, axis=1)
        loss = -(Y * lp).sum(1).mean() + lam * (W ** 2).sum()
        g = (np.exp(lp) - Y) / len(y)
        return loss, np.concatenate([(Z.T @ g + 2 * lam * W).ravel(), g.sum(0)])

    res = minimize(f, np.zeros(d * n + n), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return res.x[:d * n].reshape(d, n), res.x[d * n:]


# ------------------------------------------------------------------------------------------ decision part
def utility(p_net, y, pt):
    treat = p_net >= pt
    return np.where(treat, np.where(y == 0, 1.0, -pt / (1 - pt)), 0.0)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def lofo(model, frames):
    """Leave-one-frame-out binary logit SD and max change for one patient's WLE frames (0 if one frame)."""
    n = len(frames)
    full = model.decision(frames.mean(0, keepdims=True))[0]
    if n < 2:
        return 0.0, 0.0
    loo = (frames.sum(0, keepdims=True) - frames) / (n - 1)
    d = model.decision(loo)
    return float(d.std()), float(np.abs(d - full).max())


def pre_eus(keys, pW_net, pt, a, disp, table, meta, nframes):
    """Pre-EUS policy features (raw); dispersion is on the calibrated logit scale (times a)."""
    d = logit(pW_net) - logit(pt)
    rows = []
    for i, k in enumerate(keys):
        sd, mx = disp[k]
        rows.append([d[i], abs(d[i]), a * sd, a * mx, float(nframes[k] == 1), np.log(nframes[k]),
                     float(meta[k]["location"] == "rectum"), table[k]["wle_box_sqrt_area"], table[k]["wle_box_long"]])
    return np.array(rows, float)


def impute(Xf, *others):
    med = np.nanmedian(Xf, axis=0)
    fix = lambda X: np.where(np.isnan(X), med, X)
    return (fix(Xf), *(fix(X) for X in others))


def realised(order, dU, c):
    return float((dU * order).mean() - c * order.mean())


def choose_delta(absd, dU, c):
    cands = np.concatenate([[-np.inf], np.sort(absd), [np.inf]])
    vals = [realised(absd <= t if np.isfinite(t) else np.full(len(absd), t > 0), dU, c) for t in cands]
    return cands[int(np.argmax(vals))]


# ------------------------------------------------------------------------------------------ one seed
def run(task, seed, wle, frames, eus, echo, table, meta):
    n = len(screen.patient_classes(task))
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    group = {k: (centre[k], meta[k]["location"] == "rectum", meta[k]["size"] >= 1) for k in meta}
    nframes = {k: len(v) for k, v in frames.items()}
    rng = np.random.default_rng(seed)
    rows = {a: [] for a in ARMS}
    shuffled, shuffled_c, params = {}, {}, []
    dec = defaultdict(list)
    for fold, fit, select, test, labels, paired in screen.splits(task, seed):
        y = labels
        yf, ys = np.array([y[k] for k in fit]), np.array([y[k] for k in select])
        ef, es, et = ([k for k in part if k in eus and k in echo] for part in (fit, select, test))
        yef, yes, yet = (np.array([y[k] for k in part]) for part in (ef, es, et))
        lpi = log_prior(yef, n)
        lpi_all = log_prior(yf, n)
        # WLE base: C on all select patients, prior of all fit patients
        Xf, Xs, Xt = (np.stack([wle[k] for k in part]) for part in (fit, select, test))
        Cw, wfull, zf, owner, winner = choose_and_crossfit(Xf, yf, Xs, ys, n, seed, lpi_all)
        zW = {k: v for k, v in zip(select + test, np.concatenate([wfull.z(Xs), wfull.z(Xt)]))}
        zW.update(zip(fit, zf))
        wmodel = {k: wfull for k in select + test}
        wmodel.update({k: winner[owner[i]] for i, k in enumerate(fit)})
        # EUS base on the EUS patients: PCA(USFM) + echo
        Ef, Es, Et = (np.stack([eus[k] for k in part]) for part in (ef, es, et))
        Hf, Hs, Ht = (np.stack([echo[k] for k in part]) for part in (ef, es, et))
        Ce, efull, zef, _, _ = choose_and_crossfit(Ef, yef, Es, yes, n, seed, lpi, pca=N_PCA, extra_f=Hf, extra_s=Hs)
        zE = {k: v for k, v in zip(es + et, np.concatenate([efull.z(Es, Hs), efull.z(Et, Ht)]))}
        zE.update(zip(ef, zef))
        # maps on the cross-fitted fit EUS patients
        ZWf, ZEf = np.stack([zW[k] for k in ef]), np.stack([zE[k] for k in ef])
        ZWs, ZEs = np.stack([zW[k] for k in es]), np.stack([zE[k] for k in es])
        ZWt, ZEt = np.stack([zW[k] for k in et]), np.stack([zE[k] for k in et])
        theta = {f: fit_map(f, ZWf, ZEf, lpi, yef) for f in SPEC}
        sel_loss = {f: nll(arm_logp(f, theta[f], ZWs, ZEs, lpi), yes).mean() for f in ("linear_w", "log_w")}
        form = min(sel_loss, key=sel_loss.get)
        # correction (94's design on the full-fit PCA/scaler), lambda on select by log loss
        Zf, Zs, Zt = (efull._design(E, H) for E, H in ((Ef, Hf), (Es, Hs), (Et, Ht)))
        Of, Os, Ot = (arm_logp("wle_cal", theta["wle_cal"], Z, None, lpi) for Z in (ZWf, ZWs, ZWt))
        best = None
        for lam in LAMBDAS:
            Wc, bc = (np.zeros((Zf.shape[1], n)), np.zeros(n)) if np.isinf(lam) else fit_correction_ll(Of, Zf, yef, n, lam)
            loss = nll(log_softmax(Os + Zs @ Wc + bc, axis=1), yes).mean()
            if best is None or loss < best[0] - 1e-12:
                best = (loss, lam, Wc, bc)
        _, lam, Wc, bc = best
        params.append(dict(task=task, seed=seed, fold=fold, n_fit_eus=len(ef), n_select_eus=len(es),
                           n_test_eus=len(et), C_wle=Cw, C_eus=Ce, a_wle=theta["wle_cal"][0],
                           a_eus=theta["eus_cal"][0], s_late=theta["late_eq_cal"][0],
                           w_linear=theta["linear_w"][0], s_linear=theta["linear_w"][1],
                           a_log=theta["log_w"][0], b_log=theta["log_w"][1], form=form,
                           select_loss_linear=sel_loss["linear_w"], select_loss_log=sel_loss["log_w"], lam=lam))
        # test predictions
        tpos = {k: i for i, k in enumerate(et)}
        lp_t = {f: arm_logp(f, theta[f], ZWt, ZEt, lpi) for f in SPEC}
        lp_t["pool_sel"] = lp_t[form]
        lp_t["correction"] = log_softmax(Ot + Zt @ Wc + bc, axis=1)
        for k in test:
            zw = zW[k][None]
            wcal = np.exp(arm_logp("wle_cal", theta["wle_cal"], zw, None, lpi))[0]
            wraw = softmax(zw, axis=1)[0]
            out = {}
            if k in tpos:
                i = tpos[k]
                out = {a: np.exp(lp_t[a][i]) for a in CAL_ARMS}
                pe = softmax(ZEt[i][None], axis=1)[0]
                out["wle_raw"], out["late94"] = wraw, (wraw + pe) / 2
                out["poe94"] = softmax(np.log(np.maximum(wraw, 1e-12)) + np.log(np.maximum(pe, 1e-12)))
            else:
                out = {a: wcal for a in CAL_ARMS}
                out.update({a: wraw for a in RAW_ARMS})
            for a in ARMS:
                rows[a].append((k, fold, y[k], k in paired, out[a] / out[a].sum()))
        # shuffle control for pool_sel
        perms = np.zeros((N_SHUFFLE, len(et), n))
        perms_c = np.zeros((N_SHUFFLE, len(et), n))
        groups = defaultdict(list)
        for i, k in enumerate(et):
            groups[group[k]].append(i)
        for r in range(N_SHUFFLE):
            perm = np.arange(len(et))
            for idx in groups.values():
                perm[idx] = rng.permutation(idx)
            perms[r] = np.exp(arm_logp(form, theta[form], ZWt, ZEt[perm], lpi))
            perms_c[r] = softmax(Ot + Zt[perm] @ Wc + bc, axis=1)
        for i, k in enumerate(et):
            shuffled[k] = perms[:, i]
            shuffled_c[k] = perms_c[:, i]
        if task == "binary":
            decision_fold(dec, fold, ef, es, et, yef, yes, yet, ZWf, ZEf, ZWs, ZEs, ZWt, ZEt, theta, form, lpi,
                          wmodel, frames, table, meta, nframes, rng)
        print(f"{task} s{seed} fold {fold}: C_wle {Cw} C_eus {Ce} a_wle {theta['wle_cal'][0]:.3f} "
              f"linear (w {theta['linear_w'][0]:.2f}, s {theta['linear_w'][1]:.2f}) log (a {theta['log_w'][0]:.2f}, "
              f"b {theta['log_w'][1]:.2f}) form {form} lambda {lam}", flush=True)
    for a, data in rows.items():
        screen.save_oof(OUT, a, task, seed, data)
    keys = sorted(shuffled)
    path = OUT / "shuffle" / f"{task}__s{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, patient_key=np.array(keys), probs=np.stack([shuffled[k] for k in keys], axis=1),
             probs_correction=np.stack([shuffled_c[k] for k in keys], axis=1))
    if dec:
        path = OUT / "decision" / f"s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **stack_decision(dec))
    return params


def decision_fold(dec, fold, ef, es, et, yef, yes, yet, ZWf, ZEf, ZWs, ZEs, ZWt, ZEt, theta, form, lpi,
                  wmodel, frames, table, meta, nframes, rng):
    a = theta["wle_cal"][0]
    disp = {k: lofo(wmodel[k], frames[k]) for k in ef + es + et}
    pW = {s: np.exp(arm_logp("wle_cal", theta["wle_cal"], Z, None, lpi))[:, 0] for s, Z in
          (("f", ZWf), ("s", ZWs), ("t", ZWt))}
    pP = {s: np.exp(arm_logp(form, theta[form], ZW, ZE, lpi))[:, 0] for s, ZW, ZE in
          (("f", ZWf, ZEf), ("s", ZWs, ZEs), ("t", ZWt, ZEt))}
    U = np.zeros((len(POLICY_ARMS), len(P_T), len(BURDEN), len(et)))
    rate = np.zeros((len(P_T), len(BURDEN)))
    chosen = np.empty((len(P_T), len(BURDEN)), dtype="U4")
    uncertainty = 1 - np.maximum(pW["t"], 1 - pW["t"])
    for i, pt in enumerate(P_T):
        dU = {s: utility(pP[s], yy, pt) - utility(pW[s], yy, pt) for s, yy in (("f", yef), ("s", yes), ("t", yet))}
        Xf, Xs, Xt = impute(*(pre_eus(keys, pW[s], pt, a, disp, table, meta, nframes)
                              for s, keys in (("f", ef), ("s", es), ("t", et))))
        sc = StandardScaler().fit(Xf)
        ridge = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)).fit(sc.transform(Xf), dU["f"])
        pred = {s: ridge.predict(sc.transform(X)) for s, X in (("s", Xs), ("t", Xt))}
        absd = {s: np.abs(X[:, 0]) for s, X in (("f", Xf), ("s", Xs), ("t", Xt))}
        for j, c in enumerate(BURDEN):
            delta = choose_delta(absd["f"], dU["f"], c)

            def order(f, s):
                m = len(absd[s])
                if f == "none":
                    return np.zeros(m, bool)
                if f == "all":
                    return np.ones(m, bool)
                if f == "F1":
                    return absd[s] <= delta if np.isfinite(delta) else np.full(m, delta > 0)
                return pred[s] > c

            vals = [realised(order(f, "s"), dU["s"], c) for f in FORMS]
            f = FORMS[int(np.argmax(vals))]
            o = order(f, "t")
            k = int(o.sum())
            u_w, u_p = utility(pW["t"], yet, pt), utility(pP["t"], yet, pt)

            def util(ordered):
                return np.where(ordered, u_p, u_w) - c * ordered

            top = lambda score: np.isin(np.arange(len(et)), np.argsort(score, kind="stable")[:k])
            rand = np.mean([util(np.isin(np.arange(len(et)), rng.permutation(len(et))[:k]))
                            for _ in range(N_RANDOM)], axis=0)
            for r, u in enumerate((util(o), util(top(-uncertainty)), util(top(absd["t"])), rand,
                                   util(np.zeros(len(et), bool)), util(np.ones(len(et), bool)))):
                U[r, i, j] = u
            rate[i, j] = o.mean()
            chosen[i, j] = f
    dec["patient_key"].extend(et)
    dec["y"].extend(yet.tolist())
    dec["utility"].append(U)
    dec["fold"].extend([fold] * len(et))
    dec["order_rate"].append(rate)
    dec["form"].append(chosen)


def stack_decision(dec):
    return dict(patient_key=np.array(dec["patient_key"]), y=np.array(dec["y"]), fold=np.array(dec["fold"]),
                utility=np.concatenate(dec["utility"], axis=-1), order_rate=np.stack(dec["order_rate"]),
                form=np.stack(dec["form"]))


# ------------------------------------------------------------------------------------------ report
def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def boot_p(d):
    return min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))


def populations(keys, paired, meta):
    rect = np.array([meta[k]["location"] == "rectum" for k in keys])
    return {"eus": paired, "eus_rectum": paired & rect}


def multiclass_slope(p, y):
    lp = np.log(np.clip(p, EPS, 1.0))
    r = minimize(lambda b: nll(log_softmax(b[0] * lp, axis=1), y).mean(), np.array([1.0]), method="L-BFGS-B",
                 bounds=[(0.01, 20.0)])
    return float(r.x[0])


def calibration_rows(task, pop, y, probs, source):
    e96 = importlib.import_module("experiments.src.96_reporting")
    out = []
    for a, p in probs.items():
        row = dict(source=source, task=task, population=pop, arm=a, n=len(y), logloss=float(nll(p, y, False).mean()),
                   brier=float(brier(p, y).mean()), ece_top=e96.ece(p.max(1), (p.argmax(1) == y).astype(float)),
                   multiclass_slope=multiclass_slope(p, y))
        if p.shape[1] == 2:
            ia, sb = e96.calib_line((y == 0).astype(float), p[:, 0])
            row.update(cal_intercept=float(ia), cal_slope=float(sb), mean_p_net=float(p[:, 0].mean()),
                       net_rate=float((y == 0).mean()))
        out.append(row)
    return out


def argmax_rows(task, pop, y, ref_name, ref, others, source, idx):
    out = []
    for a, p in others.items():
        same = p.argmax(1) == ref.argmax(1)
        ra, rr = p.argmax(1) == y, ref.argmax(1) == y
        dl = nll(p, y, False) - nll(ref, y, False)
        boot = np.array([dl[i][same[i]].mean() if same[i].any() else np.nan for i in idx])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        out.append(dict(source=source, task=task, population=pop, arm=a, reference=ref_name, n=len(y),
                        changed=int((~same).sum()), changed_rate=float((~same).mean()),
                        fixed=int((~same & ra & ~rr).sum()), broken=int((~same & ~ra & rr).sum()),
                        both_wrong=int((~same & ~ra & ~rr).sum()),
                        logloss_delta_unchanged=float(dl[same].mean()), lo=float(lo), hi=float(hi),
                        logloss_delta_changed=float(dl[~same].mean()) if (~same).any() else None))
    return out


def loss_panel(task, pop, y, probs, per_patient_extra, contrasts, family, idx):
    """Paired bootstrap of logloss / brier (and bal / auroc) deltas; Holm within each metric family."""
    n = probs[next(iter(probs))].shape[1]
    per = {a: {"logloss": nll(p, y, False), "brier": brier(p, y)} for a, p in probs.items()}
    per.update(per_patient_extra)
    out = []
    metrics = ("logloss", "brier", "bal") + (("auroc",) if n == 2 else ())
    for metric in metrics:
        panel = []
        for a, b in contrasts:
            if metric in ("bal", "auroc") and (a not in probs or b not in probs):
                continue
            if metric in ("logloss", "brier"):
                sa, sb = per[a][metric][idx].mean(1), per[b][metric][idx].mean(1)
                pa, pb = per[a][metric].mean(), per[b][metric].mean()
            elif metric == "bal":
                sa, sb = (e49.boot_bal(y, probs[x].argmax(1), idx, n) for x in (a, b))
                pa, pb = (e44.bal_acc(y, probs[x].argmax(1), n) for x in (a, b))
            else:
                sa, sb = (e49.boot_auroc(y, probs[x][:, 0], idx) for x in (a, b))
                pa, pb = (e44.auroc(y, probs[x]) for x in (a, b))
            d = sa - sb
            lo, hi = np.percentile(d, [2.5, 97.5])
            panel.append(dict(family=family, task=task, population=pop, metric=metric, arm=a, reference=b,
                              n=len(y), score=float(pa), ref_score=float(pb), delta=float(pa - pb),
                              lo=float(lo), hi=float(hi), p=boot_p(d)))
        for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
            out.append(dict(r, p_holm=ph))
    return out


def frozen_report(meta):
    losses, desc, cal, am, posthoc = [], [], [], [], []
    for task in ("binary", "subtype"):
        runs = {a: [screen.read_oof(OUT / "oof" / f"{a}__{task}__s{s}.npz") for s in e54.SEEDS] for a in ARMS}
        ref = runs["wle_cal"][0]
        for a in ARMS:
            for r in runs[a]:
                assert np.array_equal(r["patient_key"], ref["patient_key"]) and np.array_equal(r["y"], ref["y"])
        ens = {a: np.mean([r["probs"] for r in rs], axis=0) for a, rs in runs.items()}
        # shuffled pool_sel: per permutation, 3-seed ensemble; per-patient loss averaged over permutations
        sh = []
        for s in e54.SEEDS:
            with np.load(OUT / "shuffle" / f"{task}__s{s}.npz") as d:
                assert np.array_equal(d["patient_key"], np.sort(d["patient_key"]))
                sh.append((d["patient_key"], d["probs"], d["probs_correction"]))
        assert all(np.array_equal(k, sh[0][0]) for k, _, _ in sh)
        shuf_keys, shuf = sh[0][0], np.mean([p for _, p, _ in sh], axis=0)       # (perm, n_eus, K)
        shuf_c = np.mean([p for _, _, p in sh], axis=0)
        pos = {k: i for i, k in enumerate(ref["patient_key"].tolist())}
        for pop, mask in populations(ref["patient_key"], ref["paired"], meta).items():
            y = ref["y"][mask]
            keys = ref["patient_key"][mask]
            rows_sh = np.array([np.searchsorted(shuf_keys, k) for k in keys])
            assert np.array_equal(shuf_keys[rows_sh], keys)
            P = shuf[:, rows_sh]
            extra = {"pool_sel_shuffled": {
                "logloss": np.mean([nll(P[r], y, False) for r in range(len(P))], axis=0),
                "brier": np.mean([brier(P[r], y) for r in range(len(P))], axis=0)}}
            probs = {a: p[mask] for a, p in ens.items()}
            idx = e44.boot_indices(y, np.random.default_rng(0))
            losses += loss_panel(task, pop, y, probs, extra, PANEL1, "panel1", idx)
            Pc = shuf_c[:, rows_sh]
            extra_c = {"correction_shuffled": {
                "logloss": np.mean([nll(Pc[r], y, False) for r in range(len(Pc))], axis=0),
                "brier": np.mean([brier(Pc[r], y) for r in range(len(Pc))], axis=0)}}
            posthoc += [r for r in loss_panel(task, pop, y, {"correction": probs["correction"]}, extra_c,
                                              [("correction", "correction_shuffled")], "posthoc", idx)
                        if r["metric"] in ("logloss", "brier")]
            desc += loss_panel(task, pop, y, probs, {}, DESCRIPTIVE, "descriptive", idx)
            cal += calibration_rows(task, pop, y, probs, "frozen")
            am += argmax_rows(task, pop, y, "wle_cal", probs["wle_cal"],
                              {a: probs[a] for a in ("pool_sel", "correction", "linear_w", "log_w")}, "frozen", idx)
    write(OUT / "losses.csv", losses)
    write(OUT / "posthoc_correction_shuffle.csv", posthoc)
    write(OUT / "descriptive.csv", desc)
    write(OUT / "calibration.csv", cal)
    write(OUT / "argmax.csv", am)


def decision_report(meta):
    runs = []
    for s in e54.SEEDS:
        with np.load(OUT / "decision" / f"s{s}.npz") as d:
            order = np.argsort(d["patient_key"])
            runs.append(dict(keys=d["patient_key"][order], y=d["y"][order], U=d["utility"][..., order],
                             rate=d["order_rate"], form=d["form"]))
    for r in runs:
        assert np.array_equal(r["keys"], runs[0]["keys"]) and np.array_equal(r["y"], runs[0]["y"])
    keys, y = runs[0]["keys"], runs[0]["y"]
    U = np.mean([r["U"] for r in runs], axis=0)               # (arm, pt, c, patient), mean over seeds
    rect = np.array([meta[k]["location"] == "rectum" for k in keys])
    curve, versus = [], []
    for pop, mask in (("eus", np.ones(len(keys), bool)), ("eus_rectum", rect)):
        yy = y[mask]
        idx = e44.boot_indices(yy, np.random.default_rng(0))
        for i, pt in enumerate(P_T):
            for j, c in enumerate(BURDEN):
                samples = {}
                for r, arm in enumerate(POLICY_ARMS):
                    u = U[r, i, j][mask]
                    samples[arm] = u[idx].mean(1)
                    lo, hi = np.percentile(samples[arm], [2.5, 97.5])
                    row = dict(population=pop, p_t=pt, burden=c, arm=arm, n=int(mask.sum()),
                               net_benefit=float(u.mean()), lo=float(lo), hi=float(hi))
                    if arm == "policy":
                        row["order_rate_mean_over_folds"] = float(np.mean([rr["rate"][:, i, j].mean() for rr in runs]))
                        forms = np.concatenate([rr["form"][:, i, j] for rr in runs])
                        row.update({f"form_{f}": int((forms == f).sum()) for f in FORMS})
                    curve.append(row)
                if (pt, c) == PRIMARY:
                    panel = []
                    for a, b in PANEL2:
                        d = samples[a] - samples[b]
                        lo, hi = np.percentile(d, [2.5, 97.5])
                        ua, ub = U[POLICY_ARMS.index(a), i, j][mask].mean(), U[POLICY_ARMS.index(b), i, j][mask].mean()
                        panel.append(dict(population=pop, p_t=pt, burden=c, arm=a, reference=b, n=int(mask.sum()),
                                          score=float(ua), ref_score=float(ub), delta=float(ua - ub),
                                          lo=float(lo), hi=float(hi), p=boot_p(d)))
                    for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
                        versus.append(dict(r, p_holm=ph))
    write(OUT / "decision_curve.csv", curve)
    write(OUT / "decision_versus.csv", versus)


def finetuned_report(meta):
    e96 = importlib.import_module("experiments.src.96_reporting")
    losses, cal, am = [], [], []
    for task in ("binary", "subtype"):
        src = e96.models(task)["eus"]
        per_seed = defaultdict(list)
        for s in e54.SEEDS:
            w, e, t = src["wle"](s), src["eus"](s), src["two_tower"](s)
            assert np.array_equal(w["patient_key"], e["patient_key"]) and np.array_equal(w["patient_key"], t["patient_key"])
            pw, pe = w["probs"], e["probs"]
            lw, le = np.log(np.clip(pw, 1e-12, 1)), np.log(np.clip(pe, 1e-12, 1))
            for a, p in (("wle_ft", pw), ("eus_ft", pe), ("late_ft", (pw + pe) / 2),
                         ("logpool_ft", softmax(0.5 * lw + 0.5 * le, axis=1)), ("poe_ft", softmax(lw + le, axis=1)),
                         ("two_tower_ft", t["probs"])):
                per_seed[a].append((w["patient_key"], w["y"], p))
        keys, y0 = per_seed["wle_ft"][0][0], per_seed["wle_ft"][0][1]
        for a, rs in per_seed.items():
            for k, yy, _ in rs:
                assert np.array_equal(k, keys) and np.array_equal(yy, y0)
        ens = {a: np.mean([p for _, _, p in rs], axis=0) for a, rs in per_seed.items()}
        rect = np.array([meta[k]["location"] == "rectum" for k in keys])
        contrasts = [(a, "wle_ft") for a in ("eus_ft", "late_ft", "logpool_ft", "poe_ft", "two_tower_ft")]
        contrasts.append(("logpool_ft", "late_ft"))
        for pop, mask in (("eus", np.ones(len(keys), bool)), ("eus_rectum", rect)):
            y = y0[mask]
            probs = {a: p[mask] for a, p in ens.items()}
            idx = e44.boot_indices(y, np.random.default_rng(0))
            losses += loss_panel(task, pop, y, probs, {}, contrasts, "finetuned_descriptive", idx)
            cal += calibration_rows(task, pop, y, probs, "finetuned")
            am += argmax_rows(task, pop, y, "wle_ft", probs["wle_ft"],
                              {a: probs[a] for a in ("late_ft", "logpool_ft", "poe_ft", "two_tower_ft")}, "finetuned", idx)
    write(OUT / "finetuned_losses.csv", losses)
    write(OUT / "finetuned_calibration.csv", cal)
    write(OUT / "finetuned_argmax.csv", am)


def summary():
    def show(name, keep):
        with (OUT / name).open() as fh:
            for r in csv.DictReader(fh):
                if keep(r):
                    print(f"  {r.get('task', ''):7s} {r['population']:10s} {r['metric']:7s} {r['arm']:17s} - "
                          f"{r['reference']:17s} {float(r['score']):.4f} vs {float(r['ref_score']):.4f} "
                          f"{float(r['delta']):+.4f} [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] Holm {float(r['p_holm']):.3f}")
    print("\nPANEL 1 (frozen, EUS patients, 3-seed ensembles; lower loss is better)")
    show("losses.csv", lambda r: r["metric"] in ("logloss", "brier"))
    print("\nPANEL 1 secondary (bal, auroc)")
    show("losses.csv", lambda r: r["metric"] in ("bal", "auroc"))
    print("\nPOST-HOC shuffle control for the correction arm (own family)")
    show("posthoc_correction_shuffle.csv", lambda r: True)
    print("\ndescriptive (frozen raw arms vs wle_cal)")
    show("descriptive.csv", lambda r: r["metric"] == "logloss")
    print("\nPANEL 3 (fine-tuned, fixed weights, descriptive)")
    show("finetuned_losses.csv", lambda r: r["metric"] in ("logloss", "brier"))
    with (OUT / "decision_versus.csv").open() as fh:
        print(f"\nPANEL 2 (decision, binary, p_t {PRIMARY[0]}, burden {PRIMARY[1]}; net benefit, higher is better)")
        for r in csv.DictReader(fh):
            print(f"  {r['population']:10s} {r['arm']} - {r['reference']:10s} {float(r['score']):.4f} vs "
                  f"{float(r['ref_score']):.4f} {float(r['delta']):+.4f} [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] "
                  f"Holm {float(r['p_holm']):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    meta = e49.load_metadata()
    if not args.report:
        wle, frames, eus, echo = load()
        table = e92.patient_table()
        params = []
        for task in ("binary", "subtype"):
            for seed in e54.SEEDS:
                params += run(task, seed, wle, frames, eus, echo, table, meta)
        write(OUT / "params.csv", params)
    frozen_report(meta)
    decision_report(meta)
    finetuned_report(meta)
    summary()


if __name__ == "__main__":
    main()
