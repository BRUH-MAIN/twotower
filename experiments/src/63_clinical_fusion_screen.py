"""Clinical fusion of frozen GutCore WLE and USFM EUS, with and without location.

Run with --seed to distribute training, then --report to score the three-seed
ensemble. All preprocessing and clinical fitting use only the inner fit set.
"""
from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from cadsel.config import PROJECT_ROOT
from cadsel.data import patient_level_folds, patient_level_split
from cadsel.external_datasets import get_spec
from cadsel.fusion import FusionHead, GatedFusion, patient_classes

e60 = importlib.import_module("experiments.src.60_fusion_methods_screen")
e54, e49, e44 = e60.e54, e60.exp49, e60.exp44
OUT = PROJECT_ROOT / "experiments/results/63_clinical_fusion"
CONDITIONS = tuple(f"{method}_{loc}" for loc in ("location", "no_location")
                   for method in ("gated_tab", "film", "late"))


class ClinicalFeatures:
    def __init__(self, images, keys, values):
        self.images = images
        self.device = images.device
        self.dims = images.dims
        self.values = dict(zip(keys, values))

    def batch(self, keys, mods, train, rng):
        batch = self.images.batch(keys, mods, train, rng)
        batch["clinical"] = torch.as_tensor(np.stack([self.values[k] for k in keys]),
                                             dtype=torch.float32, device=self.device)
        return batch


class ClinicalHead(FusionHead):
    def __init__(self, dims, tab_dim, method):
        super().__init__(dims, 2, modalities=e60.BOTH)
        self.method = method
        if method == "gated_tab":
            self.tab = nn.Sequential(nn.Linear(tab_dim, 64), nn.ReLU(), nn.Linear(64, e60.HIDDEN))
            self.tab_gate = GatedFusion(e60.HIDDEN)
        else:
            self.tab = nn.Sequential(nn.Linear(tab_dim, 64), nn.ReLU())
            self.affine = nn.ModuleDict({m: nn.Linear(64, 2 * dims[m]) for m in e60.BOTH})
            for layer in self.affine.values():
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, batch):
        tab = self.tab(batch["clinical"])
        if self.method == "film":
            modulated = dict(batch)
            for m, layer in self.affine.items():
                scale, shift = layer(tab).chunk(2, dim=1)
                modulated[m] = batch[m] * (1 + scale[:, None]) + shift[:, None]
            return super().forward(modulated)
        masks = {m: batch[f"{m}_mask"] for m in self.modalities}
        avail = {m: masks[m].any(dim=1).float() for m in self.modalities}
        if self.training:
            avail = self._drop_streams(avail)
        wle, eus = (self.encoders[m](self.pools[m](batch[m], masks[m])) * avail[m][:, None]
                    for m in self.modalities)
        image = self.fuse(wle, eus, torch.stack(list(avail.values()), dim=1))
        flags = torch.ones_like(image[:, :2])
        return self.classifier(self.tab_gate(image, tab, flags))


def splits(task, seed):
    spec = get_spec("cadsel")
    samples = spec.manifest()
    classes = spec.classes(task)
    labels = {s.patient_key: classes.index(spec.label_of(s.subtype, task)) for s in samples}
    paired = {s.patient_key for s in samples if s.modality == "EUS"}
    folds = patient_level_folds(samples, n_folds=e54.N_FOLDS, seed=seed, strata_key=spec.strata_key)
    for fold, (outer, test) in enumerate(folds):
        fit, select = patient_level_split(outer, val_fraction=e54.INNER, seed=seed + 1000 + fold,
                                          strata_key=spec.strata_key)
        keys = tuple(sorted({s.patient_key for s in subset}) for subset in (fit, select, test))
        yield fold, *keys, labels, paired


def read_oof(path):
    with np.load(path, allow_pickle=False) as data:
        order = np.argsort(data["patient_key"])
        return {name: data[name][order] for name in ("patient_key", "fold", "y", "paired", "probs")}


def frozen_oof(condition, task, seed):
    return read_oof(e60.RESULTS / "gutcore/oof" / f"{condition}__{task}__s{seed}.npz")


def verify_reference(ref, keys, y, fold, paired):
    for name, expected in (("patient_key", keys), ("y", y), ("fold", fold), ("paired", paired)):
        if not np.array_equal(ref[name], expected):
            raise ValueError(f"Frozen reference disagrees with the experiment's {name}")


def save_oof(out, condition, task, seed, rows):
    keys, folds, y, paired, probs = zip(*rows)
    path = out / "oof" / f"{condition}__{task}__s{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, patient_key=keys, fold=folds, y=y, paired=paired, probs=np.stack(probs))
    tmp.replace(path)


def design(meta, parts, location):
    keys = sum(parts, [])
    numeric = ("age", "sex", "size")
    if location:
        raw = np.array([[meta[k][f] for f in (*numeric, "location")] for k in keys], dtype=object)
    else:
        raw = np.array([[meta[k][f] for f in numeric] for k in keys], dtype=float)
    transformers = [("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [0, 1, 2])]
    if location:
        transformers.append(("location", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [3]))
    return keys, ColumnTransformer(transformers).fit(raw[:len(parts[0])]).transform(raw)


def run(seed, device):
    meta = e49.load_metadata()
    images = e54.Features(e60.FEATURES["gutcore"](), device)
    ref = frozen_oof("wle_only", "binary", seed)
    rows = {c: [] for c in CONDITIONS}
    for fold, fit, select, test, labels, paired in splits("binary", seed):
        test_idx = ref["fold"] == fold
        ytest = [labels[k] for k in test]
        paired_test = [k in paired for k in test]
        verify_reference({k: v[test_idx] for k, v in ref.items()}, test, ytest, [fold] * len(test), paired_test)
        for loc, use_location in (("location", True), ("no_location", False)):
            keys, X = design(meta, (fit, select, test), use_location)
            features = ClinicalFeatures(images, keys, X)
            Xfit, Xselect, Xtest = np.split(X, [len(fit), len(fit) + len(select)])
            yfit, yselect = ([labels[k] for k in part] for part in (fit, select))
            models = [LogisticRegression(C=c, class_weight="balanced", max_iter=2000).fit(Xfit, yfit)
                      for c in sorted(np.logspace(-2, 2, 9), key=lambda c: abs(np.log(c)))]
            logreg = max(models, key=lambda m: e54.bal_acc(np.asarray(yselect), m.predict(Xselect), 2))
            probs = {"late": (ref["probs"][test_idx] + logreg.predict_proba(Xtest)) / 2}
            for method in ("gated_tab", "film"):
                probs[method], _, info = e60.train(
                    features, "gated", fit, select, test, labels, 2, seed, fold,
                    head_factory=lambda dims, n, dev: ClinicalHead(dims, X.shape[1], method).to(dev),
                )
                print(f"seed={seed} fold={fold} {method}_{loc} select={info['bal']:.4f}", flush=True)
            for method, pred in probs.items():
                rows[f"{method}_{loc}"].extend(zip(test, [fold] * len(test), ytest, paired_test, pred))
    for condition, data in rows.items():
        save_oof(OUT, condition, "binary", seed, data)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def compare(out, task, sources, contrasts, *, populations=e49.POPULATIONS, recall_classes=()):
    """Score fold-verified OOF predictions with a paired, stratified patient bootstrap."""
    scores, versus = [], []
    meta = e49.load_metadata()
    classes = patient_classes(task)
    models = {name: {s: source(s) for s in e54.SEEDS} for name, source in sources.items()}
    reference = next(iter(models.values()))
    for name, runs in models.items():
        for seed, run in runs.items():
            ref = reference[seed]
            verify_reference(run, *(ref[k] for k in ("patient_key", "y", "fold", "paired")))
            if not np.array_equal(run["patient_key"], reference[42]["patient_key"]) or not np.array_equal(
                    run["y"], reference[42]["y"]):
                raise ValueError(f"Patients or labels changed between seeds for {name}")
            p = run["probs"]
            if p.shape != (len(run["y"]), len(classes)) or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
                raise ValueError(f"Invalid probabilities for {name}, seed {seed}")
    ref = reference[42]
    ensemble = {name: np.mean([r["probs"] for r in runs.values()], axis=0) for name, runs in models.items()}
    for pop in populations:
        mask = e49.population_mask(pop, ref["patient_key"], ref["paired"], meta)
        y = ref["y"][mask]
        idx = e44.boot_indices(y, np.random.default_rng(0))
        metrics = {"bal": {}, "auroc": {}} if task == "binary" else {"bal": {}}
        metrics.update({f"recall_{c}": {} for c in recall_classes if (y == classes.index(c)).any()})
        points = {}
        for name, probs in ensemble.items():
            p = probs[mask]
            pred = p.argmax(1)
            row = e49.score_row(y, p, idx, len(classes))
            points[name] = row
            metrics["bal"][name] = e49.boot_bal(y, pred, idx, len(classes))
            if task == "binary":
                metrics["auroc"][name] = e49.boot_auroc(y, p[:, 0], idx)
                row["auroc_lo"], row["auroc_hi"] = np.percentile(metrics["auroc"][name], [2.5, 97.5])
            recall = {f"recall_{c}": float((pred[y == i] == i).mean())
                      for i, c in enumerate(classes) if (y == i).any()}
            for c in recall_classes:
                metric = f"recall_{c}"
                if metric not in metrics:
                    continue
                members = y[idx] == classes.index(c)
                rates = ((pred[idx] == y[idx]) & members).sum(1) / members.sum(1)
                metrics[metric][name] = rates
                row[f"{metric}_lo"], row[f"{metric}_hi"] = np.percentile(rates, [2.5, 97.5])
            row.update(recall)
            scores.append(dict(task=task, population=pop, condition=name, n=len(y), **row))
        for metric, samples in metrics.items():
            panel = []
            for a, b in contrasts:
                delta = samples[a] - samples[b]
                lo, hi = np.percentile(delta, [2.5, 97.5])
                p = min(1., 2 * (1 + min((delta <= 0).sum(), (delta >= 0).sum())) / (len(delta) + 1))
                a_score, b_score = points[a][metric], points[b][metric]
                panel.append(dict(task=task, population=pop, metric=metric, method=a, reference=b, n=len(y),
                                  score=a_score, ref_score=b_score, delta=a_score - b_score, lo=lo, hi=hi, p=p))
            for row, p_holm in zip(panel, e44.holm([row["p"] for row in panel])):
                versus.append(dict(row, p_holm=p_holm))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "scores.csv", scores)
    write_csv(out / "versus.csv", versus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=e54.SEEDS)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.report:
        for seed in (e54.SEEDS if args.seed is None else (args.seed,)):
            run(seed, torch.device(args.device))
    if args.report or args.seed is None:
        sources = {c: (lambda s, c=c: frozen_oof(c, "binary", s)) for c in ("wle_only", "gated")}
        sources.update({c: (lambda s, c=c: read_oof(OUT / "oof" / f"{c}__binary__s{s}.npz")) for c in CONDITIONS})
        contrasts = [(c, ref) for c in CONDITIONS for ref in ("wle_only", "gated")]
        contrasts += [(f"{m}_location", f"{m}_no_location") for m in ("gated_tab", "film", "late")]
        contrasts += [(f"{m}_{loc}", f"late_{loc}") for m in ("gated_tab", "film")
                      for loc in ("location", "no_location")]
        compare(OUT, "binary", sources, contrasts)


if __name__ == "__main__":
    main()
