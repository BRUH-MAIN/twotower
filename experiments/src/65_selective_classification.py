"""Selective classification at fixed coverage from stored three-seed OOF predictions.

Risk is the fraction of errors among retained patients. AURC averages that risk
over all attainable, nonzero coverages. Confidence is maximum ensemble
probability. Ties use stable patient order without looking at labels.
"""
from __future__ import annotations

import importlib
import math

import numpy as np

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e62 = importlib.import_module("experiments.src.62_gutcore_finetuned_compare")
e51 = e62.e51
OUT = screen.PROJECT_ROOT / "experiments/results/65_selective_classification"
MODELS = {name: e62.RUNS[name] for name in ("gutcore_wle", "gutcore_mixed", "dinov3_wle", "dinov3_mixed")}
MODELS.update(dinov3_wle_bsm=("wle_model_bsm", "dinov3_vits16"),
              dinov3_mixed_bsm=("mixed_usfm_vitb16_bsm", "dinov3_vits16"))
COVERAGES = (1., .9, .8, .7)


def evaluate(y, probs, draws):
    order = np.argsort(-probs.max(axis=1), kind="stable")
    rank = np.argsort(order)
    # Re-rank the drawn patients for each method and resample. Repeated patients
    # count with their multiplicity, and the same draws are used for each model.
    rows = order[np.sort(rank[draws], axis=1)]
    labels = y[rows]
    pred = probs.argmax(axis=1)[rows]
    correct = pred == labels
    risk = np.cumsum(~correct, axis=1) / np.arange(1, len(y) + 1)
    metrics = {("aurc", None): risk.mean(axis=1)}
    for coverage in COVERAGES:
        retained = math.ceil(coverage * len(y))
        targets, hits = labels[:, :retained], correct[:, :retained]
        class_sizes = np.stack([(targets == c).sum(1) for c in range(probs.shape[1])])
        class_hits = np.stack([((targets == c) & hits).sum(1) for c in range(probs.shape[1])])
        recall = np.divide(class_hits, class_sizes, where=class_sizes > 0,
                           out=np.full(class_hits.shape, np.nan))
        # A balanced accuracy with its original class definition is undefined
        # if the accepted subset has no examples of one class.
        metrics["bal", coverage] = recall.mean(axis=0)
        metrics["risk", coverage] = risk[:, retained - 1]
        if probs.shape[1] == 2:
            metrics["sens_net", coverage] = recall[0]
    return risk, metrics


def plot_curves(rows):
    from matplotlib import pyplot as plt

    labels = {"gutcore_wle": "GutCore WLE", "gutcore_mixed": "GutCore + USFM",
              "dinov3_wle": "DINOv3 WLE", "dinov3_mixed": "DINOv3 + USFM",
              "dinov3_wle_bsm": "DINOv3 WLE (balanced softmax)",
              "dinov3_mixed_bsm": "DINOv3 + USFM (balanced softmax)"}
    populations = {"all": "All patients", "eus": "Patients with EUS", "rectum": "Rectal patients"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True, sharey="row", layout="constrained")
    for row, task in enumerate(("binary", "subtype")):
        for col, (pop, title) in enumerate(populations.items()):
            ax = axes[row, col]
            for name, label in labels.items():
                curve = [r for r in rows if (r["task"], r["population"], r["model"]) == (task, pop, name)]
                ax.plot([r["coverage"] for r in curve], [r["risk"] for r in curve], label=label,
                        lw=1.6, ls="--" if name.endswith("_bsm") else "-")
            ax.set_title(title if row == 0 else "")
            ax.set_xlim(0., 1.)
            ax.set_ylim(bottom=0.)
            ax.grid(alpha=.25)
            if col == 0:
                ax.set_ylabel(f"{task.title()} error rate")
            if row == 1:
                ax.set_xlabel("Coverage")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(OUT / "risk_coverage.png", dpi=180)
    plt.close(fig)


def main():
    e44, e49, e54 = screen.e44, screen.e49, screen.e54
    groups = e51.load_conditions(("dinov3_vits16", "gutcore_vitl14"))
    meta = e49.load_metadata()
    points, contrasts, curves = [], [], []
    for task in e49.TASKS:
        runs = {name: groups[(*key, task)] for name, key in MODELS.items()}
        refs = runs["gutcore_mixed"]
        ref = refs[42]
        for name, model in runs.items():
            if set(model) != set(e54.SEEDS):
                raise ValueError(f"Missing seeds for {name}, {task}")
            for seed, r in model.items():
                # A single modality's paired flag refers only to its own stream.
                for key in ("patient_key", "y", "fold"):
                    if not np.array_equal(r[key], refs[seed][key]):
                        raise ValueError(f"{name} differs on {key} for {task}, {seed}")
                for key in ("patient_key", "y"):
                    if not np.array_equal(r[key], ref[key]):
                        raise ValueError(f"{name} differs on {key} across seeds")
        probs = {name: np.mean([m[s]["probs_fused"] for s in e54.SEEDS], axis=0)
                 for name, m in runs.items()}
        for pop in e49.POPULATIONS:
            mask = e49.population_mask(pop, ref["patient_key"], ref["paired"], meta)
            y = ref["y"][mask]
            n = len(y)
            draws = np.concatenate((np.arange(n)[None], e44.boot_indices(y, np.random.default_rng(0))))
            results = {}
            for name, p in probs.items():
                risk, values = evaluate(y, p[mask], draws)
                results[name] = values
                limits = np.percentile(risk[1:], [2.5, 97.5], axis=0)
                curves.extend(dict(task=task, population=pop, model=name, retained=k, coverage=k / n,
                                   risk=r, lo=lo, hi=hi)
                              for k, (r, lo, hi) in enumerate(zip(risk[0], *limits), start=1))
                for (metric, coverage), values_for_metric in values.items():
                    bs = values_for_metric[1:]
                    valid = np.isfinite(bs)
                    lo, hi = np.percentile(bs[valid], [2.5, 97.5]) if valid.any() else (np.nan, np.nan)
                    k = math.ceil(coverage * n) if coverage is not None else None
                    points.append(dict(task=task, population=pop, model=name, n=n, metric=metric,
                                       target_coverage=coverage, retained=k, coverage=k / n if k else None,
                                       score=values_for_metric[0], lo=lo, hi=hi, valid_boot=int(valid.sum())))
            reference = results["gutcore_wle"]
            for metric, coverage in reference:
                panel = []
                for name in MODELS:
                    if name == "gutcore_wle":
                        continue
                    delta = results[name][metric, coverage] - reference[metric, coverage]
                    valid = delta[1:][np.isfinite(delta[1:])]
                    if len(valid) and np.isfinite(delta[0]):
                        lo, hi = np.percentile(valid, [2.5, 97.5])
                        p = min(1., 2 * (1 + min((valid <= 0).sum(), (valid >= 0).sum())) / (len(valid) + 1))
                    else:
                        lo, hi, p = np.nan, np.nan, 1.
                    panel.append(dict(task=task, population=pop, method=name, reference="gutcore_wle",
                                      metric=metric, target_coverage=coverage, delta=delta[0],
                                      lo=lo, hi=hi, p=p, valid_boot=len(valid)))
                contrasts.extend(dict(row, p_holm=p) for row, p in zip(panel, e44.holm([r["p"] for r in panel])))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("scores", points), ("versus", contrasts), ("curves", curves)):
        screen.write_csv(OUT / f"{name}.csv", rows)
    plot_curves(curves)


if __name__ == "__main__":
    main()
