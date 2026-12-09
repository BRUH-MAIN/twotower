"""Experiment 96: discrimination, prevalence and calibration together for the main models
(literature round 6, lead 7; Codex H; Claude, 2026-12-09).

For the fine-tuned GutCore WLE model, the USFM EUS model, their late average and
the GutCore+USFM two-tower model (34 runs, 51 conditions; 3-seed ensembles):

  * binary: Brier score, log loss, calibration intercept and slope (logistic
    recalibration of the NET probability), 10-bin expected calibration error,
    with patient-bootstrap 95% intervals, and a reliability table;
  * subtype: multiclass Brier, log loss, top-label ECE;
  * NET grading among true NETs: G2 AUROC, average precision against the G2
    prevalence, and G2 recall at the threshold that keeps G1 specificity at
    0.90 (descriptive: chosen on the evaluated predictions, since the OOF files
    hold no select-split predictions);
  * cohort counts by centre, EUS availability and subtype (TRIPOD+AI items on
    participants and missing data).

No fitting on outer predictions except the recalibration line used to report the
slope. CPU, seconds.

    python -m experiments.src.96_reporting
"""
from __future__ import annotations

import importlib
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e92 = importlib.import_module("experiments.src.92_size_grading")
OUT = screen.PROJECT_ROOT / "experiments/results/96_reporting"


def models(task):
    wle = e92.finetuned("wle_model", "gutcore_vitl14", task)
    two = e92.finetuned("mixed_usfm_vitb16", "gutcore_vitl14", task)
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    eus_runs = e51.load_conditions(("usfm_vitb16",), ("eus_model",))[("eus_model", "usfm_vitb16", task)]

    def eus(seed):
        ref, run = wle(seed), eus_runs[seed]
        pos = {k: i for i, k in enumerate(run["patient_key"].tolist())}
        keep = np.array([k in pos for k in ref["patient_key"]])
        idx = np.array([pos[k] for k in ref["patient_key"][keep]])
        if not np.array_equal(run["y"][idx], ref["y"][keep]) or not np.array_equal(run["fold"][idx], ref["fold"][keep]):
            raise ValueError("EUS model disagrees with the WLE model's folds or labels")
        return {**{k: v[keep] for k, v in ref.items()}, "probs": run["probs_fused"][idx].astype(np.float64)}

    def late(seed):
        e, w = eus(seed), wle(seed)
        pos = {k: i for i, k in enumerate(w["patient_key"].tolist())}
        idx = np.array([pos[k] for k in e["patient_key"]])
        return dict(e, probs=(e["probs"] + w["probs"][idx]) / 2)

    def restrict(src):
        def f(seed):
            e, r = eus(seed), src(seed)
            pos = {k: i for i, k in enumerate(r["patient_key"].tolist())}
            idx = np.array([pos[k] for k in e["patient_key"]])
            return {k: v[idx] for k, v in r.items()}
        return f
    return {"all": {"wle": wle, "two_tower": two},
            "eus": {"wle": restrict(wle), "eus": eus, "late_wle_eus": late, "two_tower": restrict(two)}}


def ensemble(src):
    runs = [src(s) for s in e54.SEEDS]
    return dict(runs[0], probs=np.mean([r["probs"] for r in runs], axis=0))


def calib_line(y_net, p_net):
    """Intercept and slope of logit P(NET) = a + b logit(p)."""
    x = logit(np.clip(p_net, 1e-6, 1 - 1e-6))

    def f(t):
        z = t[0] + t[1] * x
        return -(y_net * z - np.logaddexp(0, z)).sum()
    return minimize(f, np.array([0.0, 1.0]), method="BFGS").x


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(out)


def metrics(y, p):
    n = p.shape[1]
    ll = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())
    brier = float(((p - np.eye(n)[y]) ** 2).sum(1).mean())
    out = {"logloss": ll, "brier": brier,
           "ece_top": ece(p.max(1), (p.argmax(1) == y).astype(float))}
    if n == 2:
        y_net = (y == 0).astype(float)
        a, b = calib_line(y_net, p[:, 0])
        out.update(cal_intercept=float(a), cal_slope=float(b), ece_net=ece(p[:, 0], y_net),
                   mean_p_net=float(p[:, 0].mean()), net_rate=float(y_net.mean()))
    return out


def g2_metrics(y, p):
    net = y <= 1
    q = p[net, 1] / np.maximum(p[net, 0] + p[net, 1], 1e-12)
    pos = y[net] == 1
    thr = np.quantile(q[~pos], 0.90)
    rec = float((q[pos] > thr).mean())
    return {"n_net": int(net.sum()), "n_g2": int(pos.sum()), "g2_prevalence": float(pos.mean()),
            "g2_auroc": float(e49.boot_auroc(np.where(pos, 0, 1), q, np.arange(len(q))[None])[0]),
            "g2_ap": e92.ap(pos, q), "g2_recall_at_g1_spec90": rec}


def main():
    meta = e49.load_metadata()
    rows, rel, g2rows = [], [], []
    for task in ("binary", "subtype"):
        for scope, srcs in models(task).items():
            for name, src in srcs.items():
                ens = ensemble(src)
                for pop in ("all", "rectum"):
                    m = np.ones(len(ens["y"]), bool) if pop == "all" else np.array(
                        [meta[k]["location"] == "rectum" for k in ens["patient_key"]])
                    y, p = ens["y"][m], ens["probs"][m]
                    point = metrics(y, p)
                    idx = e44.boot_indices(y, np.random.default_rng(0))[:500]
                    boots = [metrics(y[i], p[i]) for i in idx]
                    row = dict(task=task, patients=scope, population=pop, model=name, n=int(m.sum()))
                    for k, v in point.items():
                        lo, hi = np.percentile([b[k] for b in boots], [2.5, 97.5])
                        row.update({k: v, f"{k}_lo": float(lo), f"{k}_hi": float(hi)})
                    rows.append(row)
                    if task == "binary" and pop == "all":
                        conf = p[:, 0]
                        for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
                            b = (conf >= lo) & ((conf < hi) | (hi == 1))
                            if b.any():
                                rel.append(dict(patients=scope, model=name, bin=f"{lo:.1f}-{hi:.1f}", n=int(b.sum()),
                                                mean_p_net=float(conf[b].mean()), observed_net=float((y[b] == 0).mean())))
                    if task == "subtype":
                        g2rows.append(dict(patients=scope, population=pop, model=name, **g2_metrics(y, p)))
    e92.write(OUT / "calibration.csv", rows)
    e92.write(OUT / "reliability_binary.csv", rel)
    e92.write(OUT / "g2_reporting.csv", g2rows)
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    subtype = {s.patient_key: s.subtype for s in samples}
    has_eus = {s.patient_key for s in samples if s.modality == "EUS"}
    n_frames = Counter((s.patient_key, s.modality) for s in samples)
    cohort = []
    for c in sorted(set(centre.values())):
        for st in ("NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm"):
            ks = [k for k in centre if centre[k] == c and subtype[k] == st]
            if ks:
                cohort.append(dict(centre=c, subtype=st, patients=len(ks), with_eus=sum(k in has_eus for k in ks),
                                   rectal=sum(meta[k]["location"] == "rectum" for k in ks),
                                   wle_frames=sum(n_frames[(k, "WLE")] for k in ks),
                                   eus_frames=sum(n_frames[(k, "EUS")] for k in ks)))
    e92.write(OUT / "cohort_counts.csv", cohort)
    for r in rows:
        if r["population"] == "all":
            extra = (f" intercept {r['cal_intercept']:+.2f} [{r['cal_intercept_lo']:+.2f}, {r['cal_intercept_hi']:+.2f}]"
                     f" slope {r['cal_slope']:.2f} [{r['cal_slope_lo']:.2f}, {r['cal_slope_hi']:.2f}]"
                     f" ECE(NET) {r['ece_net']:.3f}" if r["task"] == "binary" else "")
            print(f"{r['task']:8s} {r['patients']:4s} {r['model']:13s} n={r['n']:3d} logloss {r['logloss']:.3f} "
                  f"brier {r['brier']:.3f} ECE(top) {r['ece_top']:.3f}{extra}")
    for r in g2rows:
        print(f"G2 {r['patients']:4s} {r['population']:7s} {r['model']:13s} NETs {r['n_net']} G2 {r['n_g2']} "
              f"prev {r['g2_prevalence']:.3f} AUROC {r['g2_auroc']:.3f} AP {r['g2_ap']:.3f} "
              f"recall@G1spec0.9 {r['g2_recall_at_g1_spec90']:.3f}")


if __name__ == "__main__":
    main()
