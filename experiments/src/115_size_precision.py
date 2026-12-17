"""Experiment 115: does the recorded lesion size leak the binary label into 104 through how it was written?
(Claude, 2026-12-17; the user's brief, job A of "size-tusa".)

Why: 104's TabICL on GutCore image + clinical features scores binary AUROC 0.959 (rectal 0.891) with the recorded
size and 0.923 (0.790) without it, level with ridge (104_tabular_icl_heads/scores.csv). In 102's flagged cases 11 of
21 rectal non-NETs have sizes finer than 0.1 cm, against 1 of 25 NETs. TabICL may be reading how the size was
written, not how big the lesion is.

A1 describe, every patient with a recorded size (49's load_metadata): "fine" = a size that is not a whole multiple
   of 0.1 cm (92's rule). Counts and shares of fine sizes by NET / non-NET and by subtype, for all patients, rectal
   patients and rectal patients of Center-1; Fisher exact NET vs non-NET in each; the fine flag alone on rectal
   patients, direction fixed beforehand (not fine -> NET; for a 0/1 score AUROC equals balanced accuracy).
A2 104's binary task with its own helpers (blocks, table, fit_head, temperature), 63's folds and seeds 42/123/7,
   heads tabicl and ridge, table img_clin; only the size column changes:
     raw      log recorded size: 104's img_clin, its matrix asserted equal to 104's before fitting
     round01  log of the size rounded half-up to 0.1 cm (minimum 0.1; the smallest recorded size is 0.13 cm)
     round05  log of the size rounded half-up to 0.5 cm, minimum 0.5
     flag     the fine flag (0/1) in place of the size value
     nosize   104's img_clin_nosize
   Each column goes through 104's own transform (median of the fit patients imputed, standardised on them). The
   select-split choices are 104's: k in {16, 32} by select log loss, one temperature, the class-prior adjustment by
   select balanced accuracy. raw must reproduce 104: 3-seed ensemble AUROC within 0.005, all and rectal patients.
A3 104's panel (3-seed ensembles, paired class-stratified patient bootstrap) for AUROC, log loss and balanced
   accuracy, all and rectal patients. TabICL contrasts raw - round01, round01 - nosize, flag - nosize; Holm within
   each population x metric. Ridge and round05 are scored only.
   Reading, fixed before scoring (on rectal AUROC):
     raw beats round01 (Holm p < 0.05): the gain comes from recording precision; 104's with-size results must not be
       reported as a gain.
     round01 beats nosize: there is real size information, but how size was measured is unknown: a secondary result.
     neither: inconclusive.
A4 49's clinical baseline (logistic regression and gradient boosting) rerun with round01 sizes, into
   clinical_49_round01/ (49's own code; only the size values differ).

    python -m experiments.src.115_size_precision --step fit         # GPU (TabICL), ~30 min
    python -m experiments.src.115_size_precision --step report      # A1 + A3, CPU
    python -m experiments.src.115_size_precision --step clinical49  # A4, CPU
Outputs: experiments/results/115_size_precision/{describe_binary,describe_subtype,flag_alone,reproduce_104,scores,
versus,choices}.csv, oof/, clinical_49_round01/
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
from collections import defaultdict

import numpy as np
import openpyxl
import torch
from scipy.special import softmax
from scipy.stats import fisher_exact
from sklearn.preprocessing import StandardScaler

e104 = importlib.import_module("experiments.src.104_tabular_icl_heads")
screen, e54, e49, e44 = e104.screen, e104.e54, e104.e49, e104.e44
e92, e93, e101, e106 = e104.e92, e104.e93, e104.e101, e104.e106
OUT = screen.PROJECT_ROOT / "experiments/results/115_size_precision"
HEADS = ("tabicl", "ridge")
VARIANTS = ("raw", "round01", "round05", "flag", "nosize")
CONDITIONS = tuple(f"{h}__{v}" for h in HEADS for v in VARIANTS)
CONTRASTS = [("tabicl__raw", "tabicl__round01"), ("tabicl__round01", "tabicl__nosize"),
             ("tabicl__flag", "tabicl__nosize")]
POPS = ("all", "rectum")
REPRO = {"raw": ("primary", "img_clin"), "nosize": ("secondary", "img_clin_nosize")}   # 104 family, table
REPRO_TOL = 0.005
CENTRE = "Center-1"


# ------------------------------------------------------------------------------------------ size columns
def is_fine(x):
    """92's rule: the size is not a whole multiple of 0.1 cm."""
    x = np.asarray(x, float)
    return np.isfinite(x) & ~np.isclose(np.round(x * 10), x * 10, atol=1e-6)


def round_half_up(x, per_cm):
    return np.floor(np.asarray(x, float) * per_cm + 0.5 + 1e-9) / per_cm


def size_value(x, variant):
    """The size cell of one patient before 104's transform; NaN (later imputed) where no size was recorded."""
    if not x > 0:                       # 104: np.log(size) if size > 0 else NaN
        return np.nan
    if variant == "raw":
        return np.log(x)
    if variant == "round01":
        return np.log(max(float(round_half_up(x, 10)), 0.1))
    if variant == "round05":
        return np.log(max(float(round_half_up(x, 2)), 0.5))
    if variant == "flag":
        return float(is_fine(x))
    raise ValueError(variant)


def size_column(keys, nf, meta, variant):
    """104's std() on one column: median of the fit rows imputed, standardised on the fit rows."""
    X = np.asarray([[size_value(meta[k]["size"], variant)] for k in keys], float)
    med = np.nanmedian(X[:nf], axis=0)
    X = np.where(np.isnan(X), med, X)
    return StandardScaler().fit(X[:nf]).transform(X)


def design(variant, b, col):
    """img_clin = [img PCs, size, age/sex, location, surface] (104's column order) with the size column swapped."""
    if variant == "nosize":
        return e104.table("img_clin_nosize", b)
    return np.concatenate([b["img"], col, b["clin_nosize"]], 1)


# ------------------------------------------------------------------------------------------ A2 fit
def fit_seed(seed, data, device):
    wle, meta, surf, geom = data
    n = len(screen.patient_classes("binary"))
    rows, choices = defaultdict(list), []
    for fold, (_, fit, select, test, labels, paired) in enumerate(screen.splits("binary", seed)):
        keys = fit + select + test
        nf, ns = len(fit), len(select)
        bk = {k: e104.blocks(keys, nf, wle, meta, surf, geom, k=k, seed=seed) for k in e104.KS}
        cols = {v: size_column(keys, nf, meta, v) for v in VARIANTS if v != "nosize"}
        for k in e104.KS:
            if not np.array_equal(design("raw", bk[k], cols["raw"]), e104.table("img_clin", bk[k])):
                raise SystemExit(f"s{seed} fold {fold} k={k}: the raw table is not 104's img_clin")
        y = np.array([labels[k_] for k_ in keys])
        yf, ys = y[:nf], y[nf:nf + ns]
        prior = np.bincount(yf, minlength=n) / nf
        for variant in VARIANTS:
            for head in HEADS:
                best = None
                for k in e104.KS:
                    X = design(variant, bk[k], cols.get(variant))
                    ps, pt, C = e104.fit_head(head, X[:nf], yf, X[nf:nf + ns], ys, X[nf + ns:], n, seed, device)
                    loss = e101.nll(ps, ys, False).mean()
                    if best is None or loss < best[0] - 1e-12:
                        best = (loss, k, C, ps, pt)
                _, k, C, ps, pt = best
                s = e104.temperature(ps, ys)
                cs, ct = softmax(s * np.log(ps), axis=1), softmax(s * np.log(pt), axis=1)
                use_adj = e54.bal_acc(ys, (cs / prior).argmax(1), n) > e54.bal_acc(ys, cs.argmax(1), n) + 1e-12
                at = ct / prior if use_adj else ct
                at = at / at.sum(1, keepdims=True)
                cond = f"{head}__{variant}"
                test_keys = keys[nf + ns:]
                rows[cond] += [(key, fold, labels[key], key in paired, p) for key, p in zip(test_keys, ct)]
                rows[cond + "__adj"] += [(key, fold, labels[key], key in paired, p) for key, p in zip(test_keys, at)]
                choices.append(dict(seed=seed, fold=fold, variant=variant, head=head, k=k, C=C,
                                    temperature=float(s), prior_adjust=bool(use_adj)))
        print(f"s{seed} fold {fold} done", flush=True)
    return rows, choices


def fit(device):
    wle, _, _, _ = e101.load()
    data = (wle, e49.load_metadata(), e93.patient_features(), e106.wle_geometry())
    for seed in e54.SEEDS:
        if (OUT / "oof" / f"ridge__nosize__adj__binary__s{seed}.npz").exists():
            print(f"s{seed}: already fitted, skipped", flush=True)
            continue
        rows, choices = fit_seed(seed, data, device)
        for cond, r in rows.items():
            screen.save_oof(OUT, cond, "binary", seed, r)
        e92.write(OUT / f"choices_s{seed}.csv", choices)


# ------------------------------------------------------------------------------------------ A1 describe
def metadata_centres():
    """patient_key -> centre from metadata.xlsx's "center" column. The manifest's Sample.center comes from the image
    path, which is "Full" for every patient on a copy whose images sit in Images/Full (the cluster's); on the
    laptop's Images/Center-k copy the two agree for all 641 patients (checked 2026-12-17)."""
    rows = list(openpyxl.load_workbook(e49.METADATA_XLSX, read_only=True).active.iter_rows(values_only=True))
    header = [str(h).strip().lower() for h in rows[0]]
    col = {k: next(i for i, h in enumerate(header) if h.startswith(k)) for k in ("center", "category", "name")}
    return {f"{r[col['category']]}/{r[col['name']]}": str(r[col["center"]]).strip() for r in rows[1:]
            if r[0] is not None}


def describe(meta):
    spec = screen.get_spec("cadsel")
    samples = spec.manifest()
    centre = metadata_centres()
    assert all(s.patient_key in centre for s in samples), "a patient is missing from metadata.xlsx"
    assert sum(c == CENTRE for c in centre.values()) == 537, "Center-1 should have 537 patients"
    binary = {s.patient_key: spec.label_of(s.subtype, "binary") for s in samples}
    subtype = {s.patient_key: spec.label_of(s.subtype, "subtype") for s in samples}
    keys = sorted(k for k in meta if np.isfinite(meta[k]["size"]))
    groups = {"all": keys, "rectum": [k for k in keys if meta[k]["location"] == "rectum"],
              f"rectum_{CENTRE}": [k for k in keys if meta[k]["location"] == "rectum" and centre[k] == CENTRE]}
    rows_b, rows_s, rows_f = [], [], []
    for g, ks in groups.items():
        fine = {k: bool(is_fine(meta[k]["size"])) for k in ks}
        cells = {}
        for cls in ("NET", "non-NET"):
            m = [k for k in ks if binary[k] == cls]
            cells[cls] = (sum(fine[k] for k in m), len(m))
            rows_b.append(dict(group=g, cls=cls, n=len(m), n_fine=cells[cls][0],
                               share_fine=cells[cls][0] / max(len(m), 1)))
        (a, na), (b, nb) = cells["NET"], cells["non-NET"]
        odds, p = fisher_exact([[a, na - a], [b, nb - b]])
        rows_b.append(dict(group=g, cls="fisher_NET_vs_nonNET", n=na + nb, n_fine=a + b,
                           share_fine=(a + b) / max(na + nb, 1), odds_ratio=odds, p=p))
        for sub in spec.classes("subtype"):
            m = [k for k in ks if subtype[k] == sub]
            rows_s.append(dict(group=g, subtype=sub, n=len(m), n_fine=sum(fine[k] for k in m),
                               share_fine=sum(fine[k] for k in m) / max(len(m), 1)))
    ks = groups["rectum"]
    y = np.array([0 if binary[k] == "NET" else 1 for k in ks])      # NET is class 0, as everywhere
    p_net = np.array([0.0 if is_fine(meta[k]["size"]) else 1.0 for k in ks])
    idx = e44.boot_indices(y, np.random.default_rng(0))
    auc = e49.boot_auroc(y, p_net, idx)
    pred = (1 - p_net).astype(int)                                   # not fine -> NET (0)
    bal = e49.boot_bal(y, pred, idx, 2)
    rows_f.append(dict(population="rectum", n=len(ks), n_net=int((y == 0).sum()), score="not fine -> NET",
                       auroc=e44.auroc(y, np.stack([p_net, 1 - p_net], 1)),
                       auroc_lo=np.percentile(auc, 2.5), auroc_hi=np.percentile(auc, 97.5),
                       bal=e44.bal_acc(y, pred, 2), bal_lo=np.percentile(bal, 2.5), bal_hi=np.percentile(bal, 97.5),
                       sens_net=float((pred[y == 0] == 0).mean()), spec_net=float((pred[y == 1] == 1).mean())))
    return rows_b, rows_s, rows_f


# ------------------------------------------------------------------------------------------ A3 report
def panel(contrasts, family, meta):
    saved, e104.OUT = e104.OUT, OUT            # 104's panel reads its OOF from e104.OUT
    try:
        return e104.panel("binary", contrasts, family, POPS, meta)
    finally:
        e104.OUT = saved


def reproduce(scores):
    ref = {(r["condition"], r["population"]): r for r in csv.DictReader(open(e104.OUT / "scores.csv"))
           if r["task"] == "binary"}
    rows = []
    for variant, (family, table) in REPRO.items():
        for head in HEADS:
            for pop in POPS:
                mine = next(s for s in scores if s["condition"] == f"{head}__{variant}" and s["population"] == pop)
                theirs = ref[(f"{head}__{table}", pop)]
                assert theirs["family"] == family
                row = dict(condition=f"{head}__{variant}", reference=f"104 {head}__{table}", population=pop)
                for m in ("auroc", "logloss", "bal"):
                    row.update({f"{m}_115": mine[m], f"{m}_104": float(theirs[m]),
                                f"{m}_diff": mine[m] - float(theirs[m])})
                row["auroc_within_tol"] = abs(row["auroc_diff"]) <= REPRO_TOL
                rows.append(row)
    return rows


def reading(versus):
    def get(a, b):
        return next(r for r in versus if r["population"] == "rectum" and r["metric"] == "auroc"
                    and r["arm"] == a and r["reference"] == b)
    raw, size = get("tabicl__raw", "tabicl__round01"), get("tabicl__round01", "tabicl__nosize")
    out = []
    if raw["delta"] > 0 and raw["p_holm"] < 0.05:
        out.append("raw beats round01 on rectal AUROC: the gain comes from recording precision; "
                   "104's with-size results must not be reported as a gain.")
    if size["delta"] > 0 and size["p_holm"] < 0.05:
        out.append("round01 beats nosize on rectal AUROC: there is real size information, but how size was "
                   "measured is unknown: keep it as a secondary result.")
    return out or ["neither rule fires on rectal AUROC: inconclusive."]


def report():
    meta = e49.load_metadata()
    rows_b, rows_s, rows_f = describe(meta)
    e92.write(OUT / "describe_binary.csv", rows_b)
    e92.write(OUT / "describe_subtype.csv", rows_s)
    e92.write(OUT / "flag_alone.csv", rows_f)
    _, scores = panel([(c, c) for c in CONDITIONS], "scores", meta)        # point scores of every condition
    versus, _ = panel(CONTRASTS, "tabicl_size", meta)
    repro = reproduce(scores)
    e92.write(OUT / "scores.csv", scores)
    e92.write(OUT / "versus.csv", versus)
    e92.write(OUT / "reproduce_104.csv", repro)
    for r in rows_b:
        print(f"A1 {r['group']:16s} {r['cls']:22s} n={r['n']:4d} fine={r['n_fine']:3d} ({r['share_fine']:.3f})"
              + (f" OR {r['odds_ratio']:.2f} p {r['p']:.2g}" if "p" in r else ""))
    for r in rows_f:
        print(f"A1 fine flag alone, rectal: AUROC {r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}], "
              f"bal {r['bal']:.3f}")
    ok = all(r["auroc_within_tol"] for r in repro if r["condition"].endswith("__raw"))
    for r in repro:
        print(f"reproduce {r['condition']:16s} {r['population']:7s} AUROC {r['auroc_115']:.4f} vs 104 "
              f"{r['auroc_104']:.4f} ({r['auroc_diff']:+.4f}) {'ok' if r['auroc_within_tol'] else 'OUTSIDE 0.005'}")
    for r in versus:
        print(f"{r['population']:7s} {r['metric']:7s} {r['arm']:16s} - {r['reference']:16s} {r['score']:.4f} vs "
              f"{r['ref_score']:.4f} {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] Holm {r['p_holm']:.3f}")
    if not ok:
        print("REPRODUCTION OF 104 FAILED (raw AUROC outside 0.005): do not read the contrasts")
        return
    for line in reading(versus):
        print("READING:", line)


# ------------------------------------------------------------------------------------------ A4 rerun of 49
def clinical49():
    out = OUT / "clinical_49_round01"
    if out.exists():
        raise SystemExit(f"{out} exists: not overwritten")
    meta = e49.load_metadata()
    rounded = copy.deepcopy(meta)
    for v in rounded.values():
        if np.isfinite(v["size"]):
            v["size"] = max(float(round_half_up(v["size"], 10)), 0.1)
    changed = sum(meta[k]["size"] != rounded[k]["size"] for k in meta if np.isfinite(meta[k]["size"]))
    print(f"49 with round01 sizes: {changed} of {sum(np.isfinite(v['size']) for v in meta.values())} sizes change")
    e49.OUT_DIR = out
    e49.load_metadata = lambda: copy.deepcopy(rounded)
    e49.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=("fit", "report", "clinical49", "all"), default="all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.step in ("fit", "all"):
        fit(torch.device(a.device))
    if a.step in ("report", "all"):
        report()
    if a.step in ("clinical49", "all"):
        clinical49()


if __name__ == "__main__":
    main()
