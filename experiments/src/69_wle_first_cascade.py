"""WLE-first cascade: request EUS only when the WLE model is unsure (round-3 lead G1, 2026-11-29).

Among the 421 patients with EUS, a fraction f with the least confident WLE
prediction (1 - max probability of the fine-tuned GutCore WLE model, 3-seed
ensemble) is "sent to EUS" and gets the WLE + EUS late fusion (the mean of the
two models' probabilities, as in 62); everyone else keeps the WLE answer.
f = 0 is the WLE model alone and f = 1 is late fusion for everyone. The
referral uses no label. Rectal patients with EUS are scored under the same
policy, so their referred share is reported separately.

Contrasts (paired, class-stratified patient bootstrap, Holm per population
and metric panel), at f = 0.2, 0.3 and 0.5:
  * cascade(f) vs WLE alone, cascade(f) vs late fusion for everyone, and
  * cascade(f) vs random referral of the same number of patients (the mean
    over 50 fixed random referral sets).

    python -m experiments.src.69_wle_first_cascade
Outputs: experiments/results/69_wle_first_cascade/{curve,versus}.csv and curve.png.
"""
from __future__ import annotations

import csv
import importlib
import math

import numpy as np

e44 = importlib.import_module("experiments.src.44_two_tower_stats")
e49 = importlib.import_module("experiments.src.49_clinical_baseline")
e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
from cadsel.config import PROJECT_ROOT  # noqa: E402

OUT = PROJECT_ROOT / "experiments/results/69_wle_first_cascade"
FRACTIONS = tuple(round(0.1 * i, 1) for i in range(11))
TESTED = (0.2, 0.3, 0.5)
EUS_TOWERS = ("usfm_vitb16", "usfmae_vitb16")
N_RANDOM = 50


def ensemble(runs: dict) -> dict:
    seeds = sorted(runs)
    if seeds != sorted((42, 123, 7)):
        raise ValueError(f"expected seeds 42/123/7, found {seeds}")
    ref = runs[42]
    for s in seeds:
        for col in ("patient_key", "y"):        # folds differ by seed by design
            if not np.array_equal(runs[s][col], ref[col]):
                raise ValueError(f"seed {s} disagrees on {col}")
    return {"patient_key": ref["patient_key"], "y": ref["y"],
            "probs": np.mean([runs[s]["probs_fused"] for s in seeds], axis=0)}


def cascade(wle: np.ndarray, late: np.ndarray, referred: np.ndarray) -> np.ndarray:
    out = wle.copy()
    out[referred] = late[referred]
    return out


def metric_samples(y, probs, idx, task, n_classes):
    """Bootstrap samples per metric for one probability matrix."""
    pred = probs.argmax(1)
    out = {"bal": e49.boot_bal(y, pred, idx, n_classes)}
    if task == "binary":
        out["auroc"] = e49.boot_auroc(y, probs[:, 0], idx)
    return out


def point(y, probs, task, n_classes):
    pred = probs.argmax(1)
    out = {"bal": e44.bal_acc(y, pred, n_classes)}
    if task == "binary":
        out["auroc"] = e44.auroc(y, probs)
    return out


def main():
    meta = e49.load_metadata()
    groups = e51.load_conditions(("gutcore_vitl14", *EUS_TOWERS))
    curve_rows, versus_rows = [], []
    curves = {}
    for task in e49.TASKS:
        wle = ensemble(groups["wle_model", "gutcore_vitl14", task])
        n_classes = wle["probs"].shape[1]
        for tower in EUS_TOWERS:
            eus = ensemble(groups["eus_model", tower, task])
            pos = {k: i for i, k in enumerate(wle["patient_key"].tolist())}
            rows = np.array([pos[k] for k in eus["patient_key"].tolist()])
            if not np.array_equal(wle["y"][rows], eus["y"]):
                raise ValueError(f"labels differ between the WLE and {tower} EUS models")
            y, p_wle, p_eus = eus["y"], wle["probs"][rows], eus["probs"]
            p_late = (p_wle + p_eus) / 2
            keys = eus["patient_key"]
            uncertainty = 1 - p_wle.max(1)
            order = np.argsort(-uncertainty, kind="stable")       # most uncertain first
            rng = np.random.default_rng(0)
            random_orders = [rng.permutation(len(y)) for _ in range(N_RANDOM)]
            rectal = np.array([meta[k]["location"] == "rectum" for k in keys])
            for pop, mask in (("eus", np.ones(len(y), bool)), ("eus_rectum", rectal)):
                yp = y[mask]
                idx = e44.boot_indices(yp, np.random.default_rng(0))
                samples, points = {}, {}
                for f in FRACTIONS:
                    n_ref = math.ceil(f * len(y))
                    referred = np.zeros(len(y), bool)
                    referred[order[:n_ref]] = True
                    probs = cascade(p_wle, p_late, referred)[mask]
                    samples["cascade", f] = metric_samples(yp, probs, idx, task, n_classes)
                    points["cascade", f] = point(yp, probs, task, n_classes)
                    rand_s, rand_p = [], []
                    for perm in random_orders:
                        r = np.zeros(len(y), bool)
                        r[perm[:n_ref]] = True
                        probs_r = cascade(p_wle, p_late, r)[mask]
                        rand_s.append(metric_samples(yp, probs_r, idx, task, n_classes))
                        rand_p.append(point(yp, probs_r, task, n_classes))
                    samples["random", f] = {m: np.mean([s[m] for s in rand_s], axis=0) for m in rand_s[0]}
                    points["random", f] = {m: float(np.mean([p[m] for p in rand_p])) for m in rand_p[0]}
                    for arm in ("cascade", "random"):
                        row = dict(task=task, eus_tower=tower, population=pop, n=int(mask.sum()), arm=arm,
                                   fraction=f, referred_overall=n_ref,
                                   referred_in_population=int(referred[mask].sum()) if arm == "cascade" else None)
                        for m, v in points[arm, f].items():
                            row[m] = v
                            row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(samples[arm, f][m], [2.5, 97.5])
                        curve_rows.append(row)
                curves[task, tower, pop] = points
                for m in samples["cascade", 0.0]:
                    panel = []
                    for f in TESTED:
                        for ref_name, ref_key in (("wle_alone", ("cascade", 0.0)), ("eus_for_all", ("cascade", 1.0)),
                                                  ("random_referral", ("random", f))):
                            d = samples["cascade", f][m] - samples[ref_key][m]
                            lo, hi = np.percentile(d, [2.5, 97.5])
                            p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                            panel.append(dict(task=task, eus_tower=tower, population=pop, metric=m, fraction=f,
                                              reference=ref_name, n=int(mask.sum()),
                                              score=points["cascade", f][m], ref_score=points[ref_key][m],
                                              delta=points["cascade", f][m] - points[ref_key][m], lo=lo, hi=hi, p=p))
                    for row, ph in zip(panel, e44.holm([r["p"] for r in panel])):
                        versus_rows.append(dict(row, p_holm=ph))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("curve", curve_rows), ("versus", versus_rows)):
        with (OUT / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    plot(curves)
    print(f"wrote {OUT}/curve.csv ({len(curve_rows)} rows), versus.csv ({len(versus_rows)} rows), curve.png")


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("binary", "auroc"), ("binary", "bal"), ("subtype", "bal")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for col, (task, metric) in enumerate(panels):
        for row, pop in enumerate(("eus", "eus_rectum")):
            ax = axes[row, col]
            for tower, colour in zip(EUS_TOWERS, ("#2a6fdb", "#d9822b")):
                pts = curves[task, tower, pop]
                ax.plot(FRACTIONS, [pts["cascade", f][metric] for f in FRACTIONS], "-o", ms=3, color=colour,
                        label=f"uncertainty referral ({tower.split('_')[0].upper()})")
                ax.plot(FRACTIONS, [pts["random", f][metric] for f in FRACTIONS], "--", color=colour, alpha=.6,
                        label=f"random referral ({tower.split('_')[0].upper()})")
            ax.set_title(f"{task} {metric}, {'EUS patients' if pop == 'eus' else 'rectal EUS patients'}", fontsize=9)
            ax.grid(alpha=.3)
            if row == 1:
                ax.set_xlabel("fraction of EUS patients sent to EUS")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "curve.png", dpi=150)


if __name__ == "__main__":
    main()
