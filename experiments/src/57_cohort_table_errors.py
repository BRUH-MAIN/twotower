"""Experiment 57 -- Table 1 and error analysis (PAPER_PACK §12 items 6-7; 2026-11-28).

Table 1: cohort characteristics by subtype (age, sex, size, location, centre,
EUS availability, frames per patient), with Kruskal-Wallis / chi-square tests
across the five classes. Sex is reported as the metadata's 0/1 code; the
dataset paper's coding of it has not been checked.

Error analysis on the 3-seed ensembles of five models: the DINOv3 WLE model,
mixed two-towers (USFM, USF-MAE, USFM + FiLM) and late fusion of the WLE
model with the USFM EUS model (as in 56):

* binary: patients every model gets wrong versus the rest, by class,
  location, size, centre and EUS availability;
* subtype: confusion matrices, where NET G2 goes;
* grade-merged task: NET G1 + G2 merged (4 classes), from the subtype
  probabilities, no retraining.

Outputs in ``experiments/results/57_cohort_errors/``. The per-patient list of
consistently misclassified patients goes to ``logs/57-cohort-errors/`` (private).

    python -m experiments.src.57_cohort_table_errors
"""
from __future__ import annotations

import csv
import importlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.external_datasets import get_spec
from cadsel.fusion import patient_classes

e56 = importlib.import_module("experiments.src.56_posthoc_logit_adjustment")
e51, exp49, exp44 = e56.e51, e56.exp49, e56.exp44

OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "57_cohort_errors"
PRIVATE = PROJECT_ROOT / "logs" / "57-cohort-errors"
CENTRES = PROJECT_ROOT / "experiments" / "data" / "patient_centre.csv"


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def fmt_med(x: np.ndarray) -> str:
    x = x[~np.isnan(x)]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return f"{med:.1f} [{q1:.1f}, {q3:.1f}]"


def table1(meta: dict, centres: dict, frames: dict) -> list[dict]:
    classes = patient_classes("subtype")
    spec = get_spec("cadsel")
    by = {c: sorted(k for k in meta if spec.label_of(k.split("/")[0], "subtype") == c) for c in classes}
    groups = {**by, "All": sorted(meta)}
    assert sum(len(by[c]) for c in classes) == len(meta)
    rows = []

    def add(name, fn, test=None):
        row = {"characteristic": name}
        for g, keys in groups.items():
            row[g] = fn(keys)
        if test is not None:
            row["p"] = test()
        rows.append(row)

    arr = lambda keys, f: np.array([meta[k][f] for k in keys], dtype=float)   # noqa: E731
    add("Patients, n", lambda ks: str(len(ks)))
    add("Age, years, mean (SD)", lambda ks: f"{arr(ks, 'age').mean():.1f} ({arr(ks, 'age').std(ddof=1):.1f})",
        lambda: stats.kruskal(*[arr(by[c], "age") for c in classes]).pvalue)
    def count_row(name, pred):
        table = np.array([[sum(pred(k) for k in by[c]), sum(not pred(k) for k in by[c])] for c in classes])
        add(name, lambda ks: f"{sum(pred(k) for k in ks)} ({100 * np.mean([pred(k) for k in ks]):.0f}%)",
            lambda: stats.chi2_contingency(table).pvalue)

    count_row("Sex code 1, n (%)", lambda k: meta[k]["sex"] == 1.0)
    add("Size, cm, median [IQR]", lambda ks: fmt_med(arr(ks, "size")),
        lambda: stats.kruskal(*[arr(by[c], "size")[~np.isnan(arr(by[c], "size"))] for c in classes]).pvalue)
    add("Size missing, n", lambda ks: str(int(np.isnan(arr(ks, "size")).sum())))
    count_row("Rectal, n (%)", lambda k: meta[k]["location"] == "rectum")
    count_row("Center-1, n (%)", lambda k: centres[k] == "Center-1")
    count_row("EUS available, n (%)", lambda k: frames["EUS"].get(k, 0) > 0)
    add("WLE frames per patient, median [IQR]",
        lambda ks: fmt_med(np.array([frames["WLE"].get(k, 0) for k in ks], dtype=float)))
    add("EUS frames per patient with EUS, median [IQR]",
        lambda ks: fmt_med(np.array([frames["EUS"][k] for k in ks if frames["EUS"].get(k, 0)], dtype=float)))
    return rows


def main() -> None:
    meta = exp49.load_metadata()
    centres = dict(np.loadtxt(CENTRES, delimiter=",", skiprows=1, dtype=str))
    samples = get_spec("cadsel").manifest()
    frames = {m: Counter(s.patient_key for s in samples if s.modality == m) for m in ("WLE", "EUS")}
    write(OUT_DIR / "table1.csv", table1(meta, centres, frames))

    groups = e51.load_conditions(e51.BACKBONES + e51.US_BACKBONES)
    ens = {}
    for task in ("binary", "subtype"):
        models = e56.per_seed_models(groups, task)
        keys = models["wle_model"][42][0]["patient_key"]
        y = models["wle_model"][42][0]["y"]
        ens[task] = (keys, y, {name: np.mean([p for _, p in s.values()], axis=0) for name, s in models.items()})

    # binary: patients every model gets wrong
    keys, y, probs = ens["binary"]
    wrong = np.stack([p.argmax(1) != y for p in probs.values()])      # (models, patients)
    n_wrong = wrong.sum(0)
    hard = n_wrong == len(probs)
    feat = {
        "NET": y == 0,
        "rectal": np.array([meta[k]["location"] == "rectum" for k in keys]),
        "Center-1": np.array([centres[k] == "Center-1" for k in keys]),
        "EUS available": np.array([frames["EUS"].get(k, 0) > 0 for k in keys]),
    }
    rows = []
    for name, f in feat.items():
        t = np.array([[np.sum(f & hard), np.sum(~f & hard)], [np.sum(f & ~hard), np.sum(~f & ~hard)]])
        rows.append({"feature": name, "hard_n": int(hard.sum()), "hard_with": int(t[0, 0]),
                     "hard_pct": 100 * t[0, 0] / max(1, hard.sum()), "rest_with": int(t[1, 0]),
                     "rest_pct": 100 * t[1, 0] / max(1, (~hard).sum()), "fisher_p": stats.fisher_exact(t)[1]})
    size = np.array([meta[k]["size"] for k in keys])
    ok = ~np.isnan(size)
    rows.append({"feature": "size cm (median)", "hard_n": int(hard.sum()),
                 "hard_with": float(np.median(size[hard & ok])), "rest_with": float(np.median(size[~hard & ok])),
                 "fisher_p": stats.mannwhitneyu(size[hard & ok], size[~hard & ok]).pvalue})
    classes = patient_classes("binary")
    for c, name in enumerate(classes):
        for loc in (True, False):
            m = (y == c) & (feat["rectal"] == loc)
            if m.any():
                rows.append({"feature": f"{name} {'rectal' if loc else 'non-rectal'}: wrong by all models",
                             "hard_n": int(m.sum()), "hard_with": int((hard & m).sum()),
                             "hard_pct": 100 * (hard & m).mean() / m.mean()})
    write(OUT_DIR / "binary_hard_cases.csv", rows)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    sub_keys, sub_y, sub_probs = ens["subtype"]
    pos = {k: i for i, k in enumerate(sub_keys.tolist())}
    write(PRIVATE / "binary_wrong_by_all.csv",
          [{"patient_key": k, "label": classes[y[i]], "subtype": patient_classes("subtype")[sub_y[pos[k]]],
            "location": meta[k]["location"], "size": meta[k]["size"], "centre": centres[k],
            "eus": bool(frames["EUS"].get(k, 0)), **{f"p_net_{n}": float(p[i, 0]) for n, p in probs.items()}}
           for i, k in enumerate(keys) if hard[i]])

    # subtype: confusion matrices and grade-merged task
    sclasses = patient_classes("subtype")
    rows, merged = [], []
    rectal = np.array([meta[k]["location"] == "rectum" for k in sub_keys])
    for name, p in sub_probs.items():
        pred = p.argmax(1)
        for pop, m in (("all", np.ones(len(sub_y), bool)), ("rectum", rectal)):
            for t, tn in enumerate(sclasses):
                row = {"model": name, "population": pop, "true": tn, "n": int(((sub_y == t) & m).sum())}
                for q, qn in enumerate(sclasses):
                    row[f"pred_{qn}"] = int(((sub_y == t) & (pred == q) & m).sum())
                rows.append(row)
            # grade-merged: classes 0+1 (NET G1, G2) -> one
            pm = np.concatenate([p[:, :2].sum(1, keepdims=True), p[:, 2:]], axis=1)
            ym = np.where(sub_y <= 1, 0, sub_y - 1)
            idx = exp44.boot_indices(ym[m], np.random.default_rng(0))
            sc = exp49.score_row(ym[m], pm[m], idx, 4)
            merged.append({"model": name, "population": pop, "n": int(m.sum()), "classes": 4,
                           "bal": sc["bal"], "bal_lo": sc["bal_lo"], "bal_hi": sc["bal_hi"],
                           "macro_f1": sc.get("macro_f1")})
    write(OUT_DIR / "subtype_confusion.csv", rows)
    write(OUT_DIR / "grade_merged.csv", merged)
    for r in merged:
        print(f"grade-merged {r['population']:7s} {r['model']:16s} bal={r['bal']:.3f} [{r['bal_lo']:.3f},{r['bal_hi']:.3f}]")


if __name__ == "__main__":
    main()
