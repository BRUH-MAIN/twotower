"""Fit-only LEACE in CV and unlabeled target-batch CORAL on Centres 2–6."""
from __future__ import annotations

import argparse
import copy
import importlib

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cadsel.offline_augmentation import fit_select_split

e70 = importlib.import_module("experiments.src.70_centre_transfer")
screen, e54, e60 = e70.screen, e70.e54, e70.e60
OUT = screen.PROJECT_ROOT / "experiments/results/79_site_erasure"


def with_features(raw, transform):
    view = copy.copy(raw)
    view.feats = {"WLE": torch.from_numpy(transform(raw.feats["WLE"].numpy()).astype(np.float32))}
    return view


def fit_leace(x, sites):
    mean = x.mean(0)
    u, s, v = np.linalg.svd(x - mean, full_matrices=False)
    keep = s > s[0] * 1e-7
    u, s, v = u[:, keep], s[keep], v[keep]
    labels = sites[:, None] == np.unique(sites)
    cross = u.T @ (labels - labels.mean(0))
    q, sigma, _ = np.linalg.svd(cross, full_matrices=False)
    q = q[:, sigma > sigma[0] * 1e-7]
    left = (v.T / s) @ q
    right = q.T @ (s[:, None] * v)
    def project(a):
        return a - ((a - mean) @ left) @ right
    residual = (project(x) - project(x).mean(0)).T @ (labels - labels.mean(0))
    initial = (x - mean).T @ (labels - labels.mean(0))
    if np.linalg.norm(residual) > 1e-5 * np.linalg.norm(initial):
        raise ValueError("Fit-set site cross-covariance was not erased")
    return project


def coral(source, target):
    pca = PCA(n_components=64, svd_solver="randomized", random_state=0).fit(source)
    s, t = pca.transform(source), pca.transform(target)

    def root(z, power):
        cov = np.cov(z.T)
        shrink = .1 * np.trace(cov) / len(cov)
        eig, vec = np.linalg.eigh(.9 * cov + shrink * np.eye(len(cov)))
        return (vec * np.maximum(eig, 1e-8)**power) @ vec.T

    map_ = root(t, -.5) @ root(s, .5)
    def project(a):
        z = (a - pca.mean_) @ pca.components_.T
        aligned = (z - t.mean(0)) @ map_ + s.mean(0)
        return a + (aligned - z) @ pca.components_
    return project


def parts(spec, seed, design):
    if design == "cv":
        yield from screen.splits("subtype", seed)
        return
    _, train, target, labels, paired = e70.external_split("subtype")
    fit, sel = fit_select_split(train, target, seed=seed, fold=0, fraction=.2, strata_key=spec.strata_key)
    keys = [sorted({s.patient_key for s in part}) for part in (fit, sel, target)]
    yield 0, *keys, labels, paired


def run(seed, design):
    spec = screen.get_spec("cadsel")
    centres = {s.patient_key: s.center for s in spec.manifest()}
    if set(centres.values()) != {"Center-1", *e70.HELD_OUT}:
        raise ValueError("Missing CAD-SEL centres")
    raw = e54.Features(e60.FEATURES["gutcore"](), torch.device("cpu"), modalities=("WLE",))
    means = {k: raw.feats["WLE"][idx, 0].numpy().mean(0).astype(np.float64)
             for k, idx in raw.frames["WLE"].items()}
    def x(keys):
        return np.stack([means[k] for k in keys])

    variant = "leace" if design == "cv" else "coral"
    rows = {(task, arm): [] for task in screen.e49.TASKS for arm in ("raw", variant)}
    probe = {"raw": [], "leace": []}
    for fold, fit, sel, test, subtype, paired in parts(spec, seed, design):
        if set(fit) & set(test) or set(fit) & set(sel):
            raise ValueError("Overlapping patient partitions")
        if design == "cv":
            transform = fit_leace(x(fit), np.array([centres[k] for k in fit]))
            ps_fit, ps_test = [[k for k in a if subtype[k] == 0] for a in (fit, test)]
            y_fit = np.array([int(centres[k] != "Center-1") for k in ps_fit])
            if len(np.unique(y_fit)) != 2:
                raise ValueError("Site probe fit split has one class")
            for name, z in (("raw", lambda a: a), ("leace", transform)):
                lr = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=5000))
                p = lr.fit(z(x(ps_fit)), y_fit).predict_proba(z(x(ps_test)))
                probe[name].extend((k, fold, int(centres[k] != "Center-1"), k in paired, pr)
                                   for k, pr in zip(ps_test, p))
        else:
            transform = coral(x(fit), x(test))
        altered = with_features(raw, transform)
        for task in screen.e49.TASKS:
            y = subtype if task == "subtype" else {k: int(v >= 2) for k, v in subtype.items()}
            n = len(screen.patient_classes(task))
            args = ("wle_only", fit, sel, test, y, n, seed, fold)
            if design == "external":
                base, _, info = e60.train(raw, *args, test_variants={variant: altered})
                new = info["test_variants"][variant]
            else:
                base, _, _ = e60.train(raw, *args)
                new, _, _ = e60.train(altered, *args)
            for name, p in (("raw", base), (variant, new)):
                rows[task, name].extend((k, fold, y[k], k in paired, pr) for k, pr in zip(test, p))
        print(design, seed, fold, "complete", flush=True)
    for (task, name), data in rows.items():
        screen.save_oof(OUT / design, name, task, seed, data)
    if design == "cv":
        for name, data in probe.items():
            screen.save_oof(OUT / "site_probe", name, "binary", seed, data)


def report():
    for design, variant, tasks in (("cv", "leace", screen.e49.TASKS),
                                   ("external", "coral", screen.e49.TASKS),
                                   ("site_probe", "leace", ("binary",))):
        for task in tasks:
            sources = {name: (lambda s, n=name: screen.read_oof(
                OUT / design / "oof" / f"{n}__{task}__s{s}.npz")) for name in ("raw", variant)}
            screen.compare(OUT / design / task, task, sources, [(variant, "raw")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=e54.SEEDS)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.report:
        report()
    else:
        for seed in (args.seed,) if args.seed is not None else e54.SEEDS:
            for design in ("cv", "external"):
                run(seed, design)
