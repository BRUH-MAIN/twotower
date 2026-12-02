"""Center-1 -> Centres 2-6: an external-style test of the WLE towers (round-3 lead G2, 2026-11-29).

CAD-SEL is 537 Center-1 patients and 104 from Centres 2-6, so leaving one
centre out is not feasible; training on Center-1 and testing on the other 104
is. Three parts:

  * fine-tuned (34 ``--external-test-centres`` runs, 3 seeds): GutCore vs
    DINOv3 WLE models vs the clinical logistic model fitted on Center-1, and each
    tower's external score vs its own 5-fold CV predictions for the same 104
    patients (trained with other-centre patients in the training folds);
  * frozen: 60's WLE head on frozen GutCore / DINOv3 features, fit and select
    on Center-1 (34's own external split), tested on Centres 2-6;
  * site probe: can patient-mean frozen features tell Center-1 from the rest
    among NET G1 patients only (so the label cannot carry it)? 5-fold CV
    logistic AUROC per encoder, with a paired bootstrap of the difference.
Subtype is reported, but Centres 2-6 hold only 3 NET G2, 6 leiomyoma and 5
non-neoplastic patients, so it is descriptive.

    python -m experiments.src.70_centre_transfer frozen [--device cuda]
    python -m experiments.src.70_centre_transfer report
"""
from __future__ import annotations

import argparse
import csv
import importlib

import numpy as np
import torch

from cadsel.offline_augmentation import fit_select_split

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60, e49 = screen.e54, screen.e60, screen.e49
OUT = screen.PROJECT_ROOT / "experiments/results/70_centre_transfer"
HELD_OUT = {f"Center-{c}" for c in range(2, 7)}


def external_split(task):
    spec = screen.get_spec("cadsel")
    samples = spec.manifest()
    classes = spec.classes(task)
    labels = {s.patient_key: classes.index(spec.label_of(s.subtype, task)) for s in samples}
    paired = {s.patient_key for s in samples if s.modality == "EUS"}
    train = [s for s in samples if s.center not in HELD_OUT]
    test = [s for s in samples if s.center in HELD_OUT]
    return spec, train, test, labels, paired


def frozen(device):
    for features in ("gutcore", "dinov3"):
        feats = e54.Features(e60.FEATURES[features](), device, modalities=("WLE",))
        for task in e49.TASKS:
            spec, train, test, labels, paired = external_split(task)
            n_classes = len(spec.classes(task))
            for seed in e54.SEEDS:
                path = OUT / "frozen" / features / "oof" / f"wle_only__{task}__s{seed}.npz"
                if path.exists():
                    continue
                # 34's external mode: fold 0 of the nested split inside the training centres
                fit, select = fit_select_split(train, test, seed=seed, fold=0, fraction=0.2,
                                               strata_key=spec.strata_key)
                fit_k, sel_k = sorted({s.patient_key for s in fit}), sorted({s.patient_key for s in select})
                test_k = sorted({s.patient_key for s in test})
                probs, _, info = e60.train(feats, "wle_only", fit_k, sel_k, test_k, labels, n_classes, seed, 0)
                screen.save_oof(OUT / "frozen" / features, "wle_only", task, seed,
                                list(zip(test_k, [0] * len(test_k), [labels[k] for k in test_k],
                                         [k in paired for k in test_k], probs)))
                print(f"{features} {task} seed={seed}: select bal {info['bal']:.4f}", flush=True)


def site_probe():
    from scipy.stats import rankdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    subtype = {s.patient_key: s.subtype for s in samples}
    keys = sorted(k for k in centre if subtype[k] == "NET_G1")
    y = np.array([centre[k] not in HELD_OUT for k in keys], dtype=int)     # 1 = Center-1
    scores = {}
    for features in ("gutcore", "dinov3"):
        with np.load(e60.FEATURES[features](), allow_pickle=False) as d:
            pats, x = d["WLE_patient"].astype(str), d["WLE_feats"][:, 0].astype(np.float32)   # eval view
        X = np.stack([x[pats == k].mean(0) for k in keys])
        p = np.zeros(len(keys))
        for s in e54.SEEDS:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
                p[te] += model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / len(e54.SEEDS)
        scores[features] = p
    idx = screen.e44.boot_indices(y, np.random.default_rng(0))

    def auroc(p, rows):
        pos = y[rows] == 1
        n_pos, n_neg = pos.sum(1), (~pos).sum(1)
        return ((rankdata(p[rows], axis=1) * pos).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    rows = []
    boot = {f: auroc(p, idx) for f, p in scores.items()}
    full = {f: float(auroc(p, np.arange(len(y))[None])[0]) for f, p in scores.items()}
    for f in scores:
        lo, hi = np.percentile(boot[f], [2.5, 97.5])
        rows.append(dict(encoder=f, n_center1=int(y.sum()), n_other=int((1 - y).sum()), auroc=full[f], lo=lo, hi=hi))
    d = boot["gutcore"] - boot["dinov3"]
    p_val = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
    rows.append(dict(encoder="gutcore - dinov3", n_center1=int(y.sum()), n_other=int((1 - y).sum()),
                     auroc=full["gutcore"] - full["dinov3"], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                     p=p_val))
    (OUT / "site_probe").mkdir(parents=True, exist_ok=True)
    with (OUT / "site_probe" / "site_probe.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["encoder", "n_center1", "n_other", "auroc", "lo", "hi", "p"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("site probe", r, flush=True)


def report():
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("dinov3_vits16", "gutcore_vitl14"))
    meta = e49.load_metadata()
    centres = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    for task in e49.TASKS:
        _, _, test, labels, paired = external_split(task)
        keys = np.array(sorted({s.patient_key for s in test}))

        def source(probs, run_keys=keys):
            if not np.array_equal(run_keys, keys):
                raise ValueError("A source covers different external patients")
            return {"patient_key": keys, "fold": np.zeros(len(keys), int), "y": np.array([labels[k] for k in keys]),
                    "paired": np.array([k in paired for k in keys]), "probs": probs}

        def ext_run(backbone, seed):
            run = groups["ext_C2-6_wle_model", backbone, task][seed]
            if not np.array_equal(run["y"], np.array([labels[k] for k in run["patient_key"]])):
                raise ValueError("External run labels disagree with the manifest")
            return source(run["probs_fused"], run["patient_key"])

        def cv_run(backbone, seed):
            run = groups["wle_model", backbone, task][seed]
            rows = np.isin(run["patient_key"], keys)
            return source(run["probs_fused"][rows], run["patient_key"][rows])

        clinical = e51.clinical_external(meta, task, HELD_OUT, centres, keys)
        sources = {
            "gutcore_ext": lambda s: ext_run("gutcore_vitl14", s),
            "dinov3_ext": lambda s: ext_run("dinov3_vits16", s),
            "clinical_ext": lambda s: source(clinical),
            "gutcore_cv": lambda s: cv_run("gutcore_vitl14", s),
            "dinov3_cv": lambda s: cv_run("dinov3_vits16", s),
            "gutcore_frozen_ext": lambda s: screen.read_oof(OUT / "frozen/gutcore/oof" / f"wle_only__{task}__s{s}.npz"),
            "dinov3_frozen_ext": lambda s: screen.read_oof(OUT / "frozen/dinov3/oof" / f"wle_only__{task}__s{s}.npz"),
        }
        screen.compare(OUT / task, task, sources,
                       [("gutcore_ext", "dinov3_ext"), ("gutcore_ext", "clinical_ext"), ("gutcore_ext", "gutcore_cv"),
                        ("dinov3_ext", "dinov3_cv"), ("gutcore_frozen_ext", "dinov3_frozen_ext")])
    site_probe()


def report_eus():
    """Centre 1 -> Centres 2-6 with EUS (Claude, 2026-11-29). The fine-tuned USFM EUS-only
    model, its late average with the fine-tuned GutCore WLE model, and the GutCore + USFM
    two-tower warm-started from those two external runs, each against GutCore WLE alone and
    against its own 5-fold CV predictions for the same patients. All 104 held-out patients
    have EUS, so "all" is also the EUS population."""
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("gutcore_vitl14", "usfm_vitb16"))
    for task in e49.TASKS:
        _, _, test, labels, paired = external_split(task)
        keys = np.array(sorted({s.patient_key for s in test}))
        if not all(k in paired for k in keys):
            raise ValueError("A held-out patient has no EUS")
        y = np.array([labels[k] for k in keys])

        def probs(condition, backbone, seed):
            run = groups[condition, backbone, task][seed]
            rows = np.isin(run["patient_key"], keys)
            if not np.array_equal(run["patient_key"][rows], keys) or not np.array_equal(run["y"][rows], y):
                raise ValueError(f"{condition} {backbone} s{seed} does not cover the held-out patients")
            return run["probs_fused"][rows]

        def source(p):
            return {"patient_key": keys, "fold": np.zeros(len(keys), int), "y": y,
                    "paired": np.ones(len(keys), bool), "probs": p}

        arms = {"gutcore_ext": ("ext_C2-6_wle_model", "gutcore_vitl14"),
                "usfm_ext": ("ext_C2-6_eus_model", "usfm_vitb16"),
                "mixed_ext": ("ext_C2-6_mixed_usfm_vitb16", "gutcore_vitl14"),
                "gutcore_cv": ("wle_model", "gutcore_vitl14"),
                "usfm_cv": ("eus_model", "usfm_vitb16"),
                "mixed_cv": ("mixed_usfm_vitb16", "gutcore_vitl14")}
        sources = {name: (lambda s, a=arm: source(probs(*a, s))) for name, arm in arms.items()}
        for kind in ("ext", "cv"):
            sources[f"late_{kind}"] = lambda s, k=kind: source(
                (probs(*arms[f"gutcore_{k}"], s) + probs(*arms[f"usfm_{k}"], s)) / 2)
        screen.compare(OUT / "eus" / task, task, sources,
                       [("late_ext", "gutcore_ext"), ("mixed_ext", "gutcore_ext"), ("mixed_ext", "late_ext"),
                        ("usfm_ext", "usfm_cv"), ("late_ext", "late_cv"), ("mixed_ext", "mixed_cv")],
                       populations=("all", "rectum"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("frozen", "probe", "report", "report-eus"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.step == "frozen":
        frozen(torch.device(args.device))
    elif args.step == "probe":
        site_probe()
    elif args.step == "report-eus":
        report_eus()
    else:
        report()


if __name__ == "__main__":
    main()
