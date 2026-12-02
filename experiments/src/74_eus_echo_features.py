"""Hand-crafted EUS echogenicity features (round-3 lead G7, 2026-11-29, Claude).

Clinically, rectal NETs are "round or nodular homogeneous medium-echoic
lesions" in wall layers 2-3, lipomas are hyperechoic, and leiomyomas are
hypoechoic (PMC7811721; grey-value histograms have separated leiomyoma from
GIST). Per EUS frame, on the grey image: statistics inside the largest lesion
box and in a ring around it (the box grown by 50% per side, minus the box):
mean, SD, 10th/90th percentiles and 32-bin entropy inside; mean and SD of the
ring; inside/ring mean ratio and difference; inside coefficient of variation;
box aspect ratio. Patient features are the mean over that patient's EUS frames.

A logistic model (standardised; C chosen on the select split from
0.01/0.1/1/10, fitted on the fit split) is scored alone and late-fused with the
frozen GutCore WLE head (60), and set against frozen USFM. All on the 421 EUS
patients, within 63's nested folds, seeds 42/123/7.

    python -m experiments.src.74_eus_echo_features
"""
from __future__ import annotations

import importlib
import sys

import numpy as np
from PIL import Image

from cadsel.joint_fusion_data import _boxes_for

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60, e49 = screen.e54, screen.e60, screen.e49
OUT = screen.PROJECT_ROOT / "experiments/results/74_eus_echo_features"
NAMES = ("mean_in", "sd_in", "p10_in", "p90_in", "entropy_in", "mean_ring", "sd_ring", "ratio", "diff", "cv_in",
         "aspect")


def frame_features(sample) -> np.ndarray | None:
    with Image.open(sample.image) as raw:
        g = np.asarray(raw.convert("L"), dtype=np.float32)
    H, W = g.shape
    boxes = _boxes_for(sample, W, H)
    if not boxes:
        return None
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    inner = g[y1:y2, x1:x2]
    gx, gy = (x2 - x1) // 2, (y2 - y1) // 2
    X1, Y1, X2, Y2 = max(0, x1 - gx), max(0, y1 - gy), min(W, x2 + gx), min(H, y2 + gy)
    ring_mask = np.zeros((H, W), bool)
    ring_mask[Y1:Y2, X1:X2] = True
    ring_mask[y1:y2, x1:x2] = False
    ring = g[ring_mask]
    hist = np.histogram(inner, bins=32, range=(0, 256))[0].astype(np.float64)
    hist /= hist.sum()
    entropy = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    m_in, m_ring = float(inner.mean()), float(ring.mean()) if ring.size else float(inner.mean())
    return np.array([m_in, inner.std(), np.percentile(inner, 10), np.percentile(inner, 90), entropy,
                     m_ring, ring.std() if ring.size else 0., m_in / max(m_ring, 1.), m_in - m_ring,
                     inner.std() / max(m_in, 1.), (x2 - x1) / (y2 - y1)], dtype=np.float64)


def patient_features() -> dict:
    path = OUT / "eus_echo_features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return {str(k): v for k, v in zip(d["patient_key"], d["features"])}
    per = {}
    frames = [s for s in screen.get_spec("cadsel").manifest() if s.modality == "EUS"]
    skipped = 0
    for i, s in enumerate(sorted(frames, key=lambda s: s.image)):
        f = frame_features(s)
        if f is None:
            skipped += 1
            continue
        per.setdefault(s.patient_key, []).append(f)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(frames)} EUS frames", flush=True)
    out = {k: np.mean(v, axis=0) for k, v in per.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted(out)
    np.savez(path, patient_key=np.array(keys), features=np.stack([out[k] for k in keys]), names=np.array(NAMES))
    print(f"{len(frames)} EUS frames, {skipped} without a usable box; {len(out)} patients", flush=True)
    return out


def echo_model(X_fit, y_fit, X_sel, y_sel, n_classes, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                                               random_state=seed)).fit(X_fit, y_fit)
        bal = e54.bal_acc(y_sel, m.predict(X_sel), n_classes)
        if best is None or bal > best[0]:
            best = (bal, m)
    return best[1]


def main():
    feats = patient_features()
    for task in e49.TASKS:
        n_classes = len(screen.patient_classes(task))
        for seed in e54.SEEDS:
            if (OUT / "oof" / f"echo_only__{task}__s{seed}.npz").exists():
                continue
            rows = []
            for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                fit_e, sel_e = [k for k in fit if k in feats], [k for k in select if k in feats]
                test_e = [k for k in test if k in feats]
                model = echo_model(np.stack([feats[k] for k in fit_e]), np.array([labels[k] for k in fit_e]),
                                   np.stack([feats[k] for k in sel_e]), np.array([labels[k] for k in sel_e]),
                                   n_classes, seed)
                probs = np.zeros((len(test_e), n_classes))
                probs[:, model.classes_] = model.predict_proba(np.stack([feats[k] for k in test_e]))
                rows.extend((k, fold, labels[k], True, p) for k, p in zip(test_e, probs))
            screen.save_oof(OUT, "echo_only", task, seed, rows)
            print(f"{task} seed={seed}: {len(rows)} EUS patients scored", flush=True)
    report(set(feats))


def report(have):
    for task in e49.TASKS:
        def eus_rows(run):
            m = np.array([bool(p) and k in have for k, p in zip(run["patient_key"], run["paired"])])
            return {k: v[m] for k, v in run.items()}

        def frozen(cond, s):
            return eus_rows(screen.frozen_oof(cond, task, s))

        def echo(s):
            run = screen.read_oof(OUT / "oof" / f"echo_only__{task}__s{s}.npz")
            ref = frozen("wle_only", s)
            order = {k: i for i, k in enumerate(run["patient_key"].tolist())}
            idx = np.array([order[k] for k in ref["patient_key"].tolist()])
            out = {k: v[idx] for k, v in run.items()}
            for col in ("y", "fold"):
                if not np.array_equal(out[col], ref[col]):
                    raise ValueError(f"echo OOF disagrees with 60 on {col}")
            return out

        def late(parts):
            for p in parts[1:]:
                if not np.array_equal(p["patient_key"], parts[0]["patient_key"]):
                    raise ValueError("late fusion parts list patients in different orders")
            return dict(parts[0], probs=np.mean([p["probs"] for p in parts], axis=0))

        sources = {
            "wle_only": lambda s: frozen("wle_only", s),
            "usfm_eus_only": lambda s: frozen("eus_only", s),
            "echo_only": echo,
            "late_wle_usfm": lambda s: late([frozen("wle_only", s), frozen("eus_only", s)]),
            "late_wle_echo": lambda s: late([frozen("wle_only", s), echo(s)]),
            "late_wle_usfm_echo": lambda s: late([frozen("wle_only", s), frozen("eus_only", s), echo(s)]),
        }
        screen.compare(OUT / task, task, sources,
                       [("late_wle_echo", "wle_only"), ("late_wle_usfm_echo", "late_wle_usfm"),
                        ("echo_only", "usfm_eus_only")], populations=("eus", "rectum"))
        finetuned_panel(task, eus_rows, echo, late)


def robustness():
    """(a) Site probe, as in 70: can the patient echo features (or frozen USFM features) tell
    Center-1 from Centres 2-6 among NET G1 EUS patients only? (b) One-vs-rest AUROC of each
    echo feature per subtype, on all EUS patients (descriptive)."""
    import csv

    from scipy.stats import rankdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    e73 = importlib.import_module("experiments.src.73_pairing_free_distillation")
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    subtype = {s.patient_key: s.subtype for s in samples}
    teach = e73.teachers()
    keys = sorted(k for k in teach["echo"] if subtype[k] == "NET_G1")
    y = np.array([centre[k] == "Center-1" for k in keys], dtype=int)
    rows = []
    for name in ("echo", "usfm"):
        X = np.stack([teach[name][k] for k in keys])
        p = np.zeros(len(keys))
        for s in e54.SEEDS:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
                p[te] += m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / len(e54.SEEDS)
        r = rankdata(p)
        auc = (r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (1 - y).sum())
        rows.append(dict(features=name, n_center1=int(y.sum()), n_other=int((1 - y).sum()), site_auroc=float(auc)))
        print("site probe", rows[-1], flush=True)
    with (OUT / "site_probe.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = sorted(teach["echo"])
    X = np.stack([teach["echo"][k] for k in keys])
    st = np.array([subtype[k] for k in keys])
    out = []
    for j, feat in enumerate(NAMES):
        row = {"feature": feat}
        for c in ("NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm"):
            pos = st == c
            r = rankdata(X[:, j])
            row[c] = float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
        out.append(row)
    with (OUT / "feature_auroc_one_vs_rest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for row in out:
        print("feature", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def finetuned_panel(task, eus_rows, echo, late):
    """The same contrasts against the fine-tuned 34 models: GutCore WLE and USFM EUS (51 conditions)."""
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("usfm_vitb16", "gutcore_vitl14"))
    wle, eus = groups["wle_model", "gutcore_vitl14", task], groups["eus_model", "usfm_vitb16", task]

    def ft_wle(s):
        run = wle[s]
        e = set(eus[s]["patient_key"].tolist())
        m = np.array([k in e for k in run["patient_key"]])
        out = {"patient_key": run["patient_key"][m], "fold": run["fold"][m], "y": run["y"][m],
               "paired": np.ones(m.sum(), bool), "probs": run["probs_fused"][m]}
        ref = echo(s)                       # same 421 patients; reorder to the echo order
        order = {k: i for i, k in enumerate(out["patient_key"].tolist())}
        idx = np.array([order[k] for k in ref["patient_key"].tolist()])
        out = {k: v[idx] for k, v in out.items()}
        for col in ("y", "fold"):
            if not np.array_equal(out[col], ref[col]):
                raise ValueError(f"fine-tuned WLE run disagrees with the echo OOF on {col}")
        return out

    def ft_eus(s):
        run, ref = eus[s], ft_wle(s)
        order = {k: i for i, k in enumerate(run["patient_key"].tolist())}
        idx = np.array([order[k] for k in ref["patient_key"].tolist()])
        if not np.array_equal(run["y"][idx], ref["y"]):
            raise ValueError("fine-tuned EUS run disagrees on labels")
        return dict(ref, probs=run["probs_fused"][idx])

    sources = {
        "gutcore_ft": ft_wle,
        "usfm_ft_eus_only": ft_eus,
        "echo_only": echo,
        "late_gutcore_usfm_ft": lambda s: late([ft_wle(s), ft_eus(s)]),
        "late_gutcore_ft_echo": lambda s: late([ft_wle(s), echo(s)]),
        "late_gutcore_usfm_ft_echo": lambda s: late([ft_wle(s), ft_eus(s), echo(s)]),
    }
    screen.compare(OUT / "finetuned" / task, task, sources,
                   [("late_gutcore_ft_echo", "gutcore_ft"), ("late_gutcore_ft_echo", "late_gutcore_usfm_ft"),
                    ("late_gutcore_usfm_ft_echo", "late_gutcore_usfm_ft"), ("echo_only", "usfm_ft_eus_only")],
                   populations=("eus", "rectum"))


if __name__ == "__main__":
    if sys.argv[1:] == ["robustness"]:
        robustness()
    else:
        main()
