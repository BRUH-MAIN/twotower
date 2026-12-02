"""Exploratory class-conditional coverage and set size on fixed three-seed OOFs.

The 200 stratified half-splits reuse predictions from overlapping training
folds, so empirical coverage here does not imply a prospective guarantee.
"""
from __future__ import annotations

import importlib
import math

import numpy as np

e75 = importlib.import_module("experiments.src.75_four_class_comparison")
screen = e75.screen
OUT = screen.PROJECT_ROOT / "experiments/results/80_subtype_conformal"
REPEATS = 200
CLASSES = screen.patient_classes("subtype")


def evaluate(y, models, rng):
    members = [np.flatnonzero(y == c) for c in range(len(CLASSES))]
    size = np.zeros((len(models), len(y)))
    covered = np.zeros_like(size)
    count = np.zeros(len(y))
    for _ in range(REPEATS):
        shuffled = [rng.permutation(group) for group in members]
        cal = [g[:len(g) // 2] for g in shuffled]
        test = np.concatenate([g[len(g) // 2:] for g in shuffled])
        count[test] += 1
        for i, p in enumerate(models.values()):
            thresholds = []
            for c, group in enumerate(cal):
                rank = math.ceil(0.9 * (len(group) + 1))
                thresholds.append(np.partition(1 - p[group, c], rank - 1)[rank - 1]
                                  if rank <= len(group) else np.inf)
            sets = 1 - p[test] <= np.asarray(thresholds)
            size[i, test] += sets.sum(1)
            covered[i, test] += sets[np.arange(len(test)), y[test]]
    if np.any(count == 0):
        raise RuntimeError("At least one patient was never assigned to evaluation")
    return size / count, covered / count


def main():
    _, wle, eus, pos, echo = e75.fine_tuned_sources()
    meta = screen.e49.load_metadata()
    p_wle, p_eus = wle["probs"][pos], eus["probs"]
    models = {"gutcore_wle": p_wle, "gutcore_usfm_late": (p_wle + p_eus) / 2,
              "gutcore_usfm_echo_late": (p_wle + p_eus + echo) / 3}
    rectal = np.array([meta[k]["location"] == "rectum" for k in eus["patient_key"]])
    scores, contrasts = [], []
    for population, mask in (("eus", np.ones(len(rectal), bool)), ("rectum_eus", rectal)):
        y = eus["y"][mask]
        size, coverage = evaluate(y, {k: p[mask] for k, p in models.items()}, np.random.default_rng(0))
        idx = screen.e44.boot_indices(y, np.random.default_rng(1))
        for i, name in enumerate(models):
            for label, keep in (("all", np.ones(len(y), bool)), *[(c, y == j) for j, c in enumerate(CLASSES)]):
                if keep.any():
                    scores.append(dict(population=population, model=name, true_class=label, n=int(keep.sum()),
                                       repeats=REPEATS, coverage=coverage[i, keep].mean(),
                                       mean_size=size[i, keep].mean()))
        panel = []
        for i, name in enumerate(models):
            if i == 0:
                continue
            diff = size[i] - size[0]
            boot = diff[idx].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p = min(1., 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (len(boot) + 1))
            panel.append(dict(population=population, model=name, reference="gutcore_wle", n=len(y),
                              delta=diff.mean(), lo=lo, hi=hi, p=p))
        contrasts.extend(dict(r, p_holm=p) for r, p in zip(panel, screen.e44.holm([r["p"] for r in panel])))
    OUT.mkdir(parents=True, exist_ok=True)
    screen.write_csv(OUT / "coverage.csv", scores)
    screen.write_csv(OUT / "versus.csv", contrasts)


if __name__ == "__main__":
    main()
