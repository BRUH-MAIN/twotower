"""Experiment 92: size-anchored NET grading (literature round 6, lead 1; Claude, 2026-12-09).

Among the 454 NETs, the recorded lesion size separates G2 from G1 better than the
fine-tuned GutCore WLE model does (descriptive AUROC 0.646 vs 0.566), and the
image score is at chance below 1 cm. The lesion crops are resized to 224 px, so
the image towers cannot see absolute size. This script asks whether size,
supplied explicitly, helps the 5-way subtype task and NET grading, and whether
an image-derived size proxy (the annotated box's extent) can stand in for it.

  * Descriptive: how size was recorded (precision per centre), box geometry
    against recorded size, and G2-vs-G1 AUROC / average precision of every
    score among true NETs, with size bands.
  * Nested clinical models on the same patient folds as the fine-tuned 34 runs
    (63's splits; C chosen on the inner select split, fitted on fit): size,
    age+sex+size+location, the same without size, WLE box geometry, and
    age+sex+location+box geometry.
  * Late fusion with the fine-tuned GutCore WLE model and the GutCore+USFM
    two-tower model: the equal mean of image and clinical probabilities (no
    fitted weights, as in 49), and a "regrade" that keeps the image model's
    NET mass p(G1)+p(G2) but splits it with a G2-vs-G1 logistic model on size
    fitted on the fit split's NETs (C fixed at 1, class-balanced); "regrade
    blend" splits it with the mean of that and the image's own G2 share.
  * Paired patient bootstrap of the 3-seed ensembles, Holm within each panel
    (63's compare), plus a G2-among-NETs panel.

CPU only, a few minutes.

    python -m experiments.src.92_size_grading
"""
from __future__ import annotations

import csv
import importlib
from collections import Counter

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cadsel.joint_fusion_data import _boxes_for

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
OUT = screen.PROJECT_ROOT / "experiments/results/92_size_grading"
CLASSES = {"binary": ("NET", "non-NET"), "subtype": ("NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm")}
GEOMETRY = ("wle_box_sqrt_area", "wle_box_long", "eus_box_long_px", "eus_box_long")
FEATURE_SETS = {
    "size": ("size",),
    "clinical": ("age", "sex", "size", "location"),
    "clinical_no_size": ("age", "sex", "location"),
    "box": ("wle_box_sqrt_area", "wle_box_long"),
    "clinical_box": ("age", "sex", "location", "wle_box_sqrt_area", "wle_box_long"),
}


# ---------------------------------------------------------------------------
# Patient tables
# ---------------------------------------------------------------------------
def box_geometry() -> dict:
    """patient -> box extent of the largest annotated box, median over frames: WLE sqrt(area fraction) and long
    side / image side; EUS long side in pixels and as a fraction. Reads image headers only."""
    path = OUT / "box_geometry.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return {str(k): dict(zip(GEOMETRY, v)) for k, v in zip(d["patient_key"], d["features"])}
    per: dict = {}
    for s in screen.get_spec("cadsel").manifest():
        with Image.open(s.image) as im:
            W, H = im.size
        boxes = _boxes_for(s, W, H)
        if not boxes:
            continue
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        bw, bh = x2 - x1, y2 - y1
        if s.modality == "WLE":
            per.setdefault((s.patient_key, "WLE"), []).append((np.sqrt(bw * bh / (W * H)), max(bw / W, bh / H)))
        else:
            per.setdefault((s.patient_key, "EUS"), []).append((max(bw, bh), max(bw / W, bh / H)))
    keys = sorted({k for k, _ in per})
    rows = []
    for k in keys:
        w = np.median(per[(k, "WLE")], axis=0) if (k, "WLE") in per else (np.nan, np.nan)
        e = np.median(per[(k, "EUS")], axis=0) if (k, "EUS") in per else (np.nan, np.nan)
        rows.append([*w, *e])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, patient_key=np.array(keys), features=np.array(rows, dtype=np.float64), names=np.array(GEOMETRY))
    return {k: dict(zip(GEOMETRY, r)) for k, r in zip(keys, rows)}


def patient_table() -> dict:
    meta = e49.load_metadata()
    geom = box_geometry()
    nan = dict.fromkeys(GEOMETRY, np.nan)
    return {k: {**v, **geom.get(k, nan)} for k, v in meta.items()}


def design(table: dict, parts: list, features: tuple) -> np.ndarray:
    """Rows for the keys of every part, in order; location one-hot (all locations, so no fitting)."""
    locations = sorted({v["location"] for v in table.values()})
    keys = sum(parts, [])
    cols = []
    for f in features:
        if f == "location":
            cols += [[float(table[k]["location"] == loc) for k in keys] for loc in locations]
        else:
            cols.append([table[k][f] for k in keys])
    return np.array(cols, dtype=np.float64).T


def logistic(C, seed):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed))


def select_model(Xf, yf, Xs, ys, n_classes, seed):
    """C from 0.01..100 by select balanced accuracy; ties go to the C nearest 1 (as in 63)."""
    best = None
    for C in sorted(np.logspace(-2, 2, 9), key=lambda c: abs(np.log(c))):
        m = logistic(C, seed).fit(Xf, yf)
        bal = e54.bal_acc(ys, m.predict(Xs), n_classes)
        if best is None or bal > best[0]:
            best = (bal, m)
    return best[1]


# ---------------------------------------------------------------------------
# Out-of-fold predictions
# ---------------------------------------------------------------------------
def fit_clinical(table: dict) -> None:
    for task in ("binary", "subtype"):
        n = len(CLASSES[task])
        for seed in e54.SEEDS:
            todo = [f for f in FEATURE_SETS if not (OUT / "oof" / f"{f}__{task}__s{seed}.npz").exists()]
            todo += [] if task == "binary" or (OUT / "oof" / f"g2size__{task}__s{seed}.npz").exists() else ["g2size"]
            if not todo:
                continue
            rows = {f: [] for f in todo}
            for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                yf, ys = (np.array([labels[k] for k in part]) for part in (fit, select))
                for name in todo:
                    if name == "g2size":
                        # P(G2 | NET, size) from the fit split's NETs; stored as (p_G1, p_G2) in a 2-column array
                        nets = [k for k in fit if labels[k] in (0, 1)]
                        m = logistic(1.0, seed).fit(design(table, [nets], ("size",)),
                                                    np.array([labels[k] for k in nets]))
                        q = m.predict_proba(design(table, [test], ("size",)))
                        probs = np.zeros((len(test), n))
                        probs[:, :2] = q
                        probs[:, 2:] = 0.0
                        probs[:, :2] /= probs[:, :2].sum(1, keepdims=True)
                    else:
                        X = design(table, [fit, select, test], FEATURE_SETS[name])
                        Xf, Xs, Xt = np.split(X, [len(fit), len(fit) + len(select)])
                        m = select_model(Xf, yf, Xs, ys, n, seed)
                        probs = np.zeros((len(test), n))
                        probs[:, m[-1].classes_] = m.predict_proba(Xt)
                    rows[name].extend(zip(test, [fold] * len(test), [labels[k] for k in test],
                                          [k in paired for k in test], probs))
            for name, data in rows.items():
                screen.save_oof(OUT, name, task, seed, data)
            print(f"{task} seed {seed}: fitted {', '.join(todo)}", flush=True)


def reference(task: str, seed: int) -> dict:
    return screen.read_oof(OUT / "oof" / f"size__{task}__s{seed}.npz")


def finetuned(condition: str, backbone: str, task: str):
    """seed -> run of a fine-tuned 34 model (51 condition), in the reference's order, checked against it."""
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    runs = e51.load_conditions((backbone,), (condition,))[(condition, backbone, task)]

    def source(seed):
        ref, run = reference(task, seed), runs[seed]
        pos = {k: i for i, k in enumerate(run["patient_key"].tolist())}
        idx = np.array([pos[k] for k in ref["patient_key"].tolist()])
        for col in ("y", "fold"):
            if not np.array_equal(run[col][idx], ref[col]):
                raise ValueError(f"{condition} disagrees with 63's splits on {col} (seed {seed})")
        return dict(ref, probs=run["probs_fused"][idx].astype(np.float64))
    return source


def clinical(name: str, task: str):
    return lambda seed: screen.read_oof(OUT / "oof" / f"{name}__{task}__s{seed}.npz")


def late(*sources):
    def source(seed):
        parts = [s(seed) for s in sources]
        for p in parts[1:]:
            if not np.array_equal(p["patient_key"], parts[0]["patient_key"]):
                raise ValueError("late fusion parts list patients in different orders")
        return dict(parts[0], probs=np.mean([p["probs"] for p in parts], axis=0))
    return source


def regrade(image, blend: bool):
    """Keep the image's p(G1)+p(G2); split it by P(G2 | size) (or the mean of that and the image's own share)."""
    def source(seed):
        run, g = image(seed), clinical("g2size", "subtype")(seed)
        if not np.array_equal(run["patient_key"], g["patient_key"]):
            raise ValueError("regrade parts list patients in different orders")
        p = run["probs"].copy()
        net = p[:, 0] + p[:, 1]
        q = g["probs"][:, 1]
        if blend:
            q = (q + p[:, 1] / np.maximum(net, 1e-12)) / 2
        p[:, 0], p[:, 1] = net * (1 - q), net * q
        return dict(run, probs=p)
    return source


# ---------------------------------------------------------------------------
# G2 among true NETs
# ---------------------------------------------------------------------------
def boot_ap(pos: np.ndarray, score: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.empty(len(idx))
    for b, rows in enumerate(idx):
        s, t = score[rows], pos[rows]
        order = np.argsort(-s, kind="stable")
        t = t[order]
        hits = np.cumsum(t)
        out[b] = (hits[t] / (np.flatnonzero(t) + 1)).sum() / t.sum()
    return out


def ap(pos: np.ndarray, score: np.ndarray) -> float:
    return float(boot_ap(pos, score, np.arange(len(pos))[None])[0])


def g2_panel(sources: dict, table: dict, contrasts: list) -> tuple[list, list]:
    """G2-vs-G1 discrimination of each 3-seed ensemble's G2 share among true NETs (all NETs, rectal NETs, and
    the < 1 cm / >= 1 cm bands, which are descriptive). Recorded size itself is the 'recorded_size' row."""
    ens = {}
    for name, src in sources.items():
        runs = [src(s) for s in e54.SEEDS]
        ens[name] = dict(runs[0], probs=np.mean([r["probs"] for r in runs], axis=0))
    ref = next(iter(ens.values()))
    keys, y = ref["patient_key"], ref["y"]
    net = y <= 1
    size = np.array([table[k]["size"] for k in keys])
    rect = np.array([table[k]["location"] == "rectum" for k in keys])
    scores = {name: e["probs"][:, 1] / np.maximum(e["probs"][:, 0] + e["probs"][:, 1], 1e-12)
              for name, e in ens.items()}
    scores["recorded_size"] = np.where(np.isfinite(size), size, np.nanmedian(size))
    rows, versus = [], []
    for pop, mask in (("net", net), ("rectal_net", net & rect), ("net_lt1cm", net & (size < 1)),
                      ("net_ge1cm", net & (size >= 1))):
        yy = np.where(y[mask] == 1, 0, 1)            # boot_auroc counts class 0 as positive: here G2
        pos = yy == 0
        idx = e44.boot_indices(yy, np.random.default_rng(0))
        samples = {}
        for name, sc in scores.items():
            s = sc[mask]
            au = e49.boot_auroc(yy, s, idx)
            apb = boot_ap(pos, s, idx)
            samples[name] = {"auroc": au, "ap": apb}
            lo, hi = np.percentile(au, [2.5, 97.5])
            alo, ahi = np.percentile(apb, [2.5, 97.5])
            rows.append(dict(population=pop, condition=name, n=int(mask.sum()), n_g2=int(pos.sum()),
                             prevalence=float(pos.mean()), auroc=float(e49.boot_auroc(yy, s, np.arange(len(s))[None])[0]),
                             auroc_lo=lo, auroc_hi=hi, ap=ap(pos, s), ap_lo=alo, ap_hi=ahi))
        if pop.startswith("net_") and pop != "net":
            continue
        for metric in ("auroc", "ap"):
            panel = []
            for a, b in contrasts:
                d = samples[a][metric] - samples[b][metric]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                pa = next(r[metric] for r in rows if r["population"] == pop and r["condition"] == a)
                pb = next(r[metric] for r in rows if r["population"] == pop and r["condition"] == b)
                panel.append(dict(population=pop, metric=metric, method=a, reference=b, n=int(mask.sum()),
                                  score=pa, ref_score=pb, delta=pa - pb, lo=lo, hi=hi, p=p))
            for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
                versus.append(dict(r, p_holm=ph))
    return rows, versus


# ---------------------------------------------------------------------------
# Descriptive
# ---------------------------------------------------------------------------
def describe(table: dict) -> None:
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    subtype = {s.patient_key: s.subtype for s in samples}
    keys = sorted(table)
    rows = []
    for c in ["all", *sorted(set(centre.values()))]:
        ks = [k for k in keys if (c == "all" or centre[k] == c) and np.isfinite(table[k]["size"])]
        x = np.array([table[k]["size"] for k in ks])
        tenth = np.isclose(np.round(x * 10), x * 10, atol=1e-6)
        half = np.isclose(np.round(x * 2), x * 2, atol=1e-6)
        rows.append(dict(group=c, n=len(x), median_cm=float(np.median(x)), share_whole_tenths=float(tenth.mean()),
                         share_finer_than_tenths=float((~tenth).mean()), share_multiple_of_half=float(half.mean()),
                         distinct_values=len(set(np.round(x, 3)))))
    write(OUT / "size_precision.csv", rows)
    corr = []
    for f in GEOMETRY:
        for pop in ("all", "net"):
            ks = [k for k in keys if np.isfinite(table[k]["size"]) and np.isfinite(table[k][f])
                  and (pop == "all" or subtype[k].startswith("NET"))]
            if len(ks) < 10:
                continue
            r, p = spearmanr([table[k]["size"] for k in ks], [table[k][f] for k in ks])
            corr.append(dict(feature=f, population=pop, n=len(ks), spearman_with_size=float(r), p=float(p)))
        for c in sorted(set(centre.values())):
            ks = [k for k in keys if centre[k] == c and np.isfinite(table[k]["size"]) and np.isfinite(table[k][f])]
            if len(ks) >= 20:
                r, p = spearmanr([table[k]["size"] for k in ks], [table[k][f] for k in ks])
                corr.append(dict(feature=f, population=c, n=len(ks), spearman_with_size=float(r), p=float(p)))
    write(OUT / "geometry_vs_size.csv", corr)
    print("size precision:", *(f"{r['group']}: n={r['n']} finer-than-0.1cm {r['share_finer_than_tenths']:.2f} "
                                f"multiple-of-0.5 {r['share_multiple_of_half']:.2f}" for r in rows), sep="\n  ")
    print("box geometry vs recorded size (Spearman):",
          *(f"{r['feature']} {r['population']} n={r['n']} rho={r['spearman_with_size']:.3f}" for r in corr), sep="\n  ")
    print("subtypes:", Counter(subtype.values()))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


# ---------------------------------------------------------------------------
def main() -> None:
    table = patient_table()
    describe(table)
    fit_clinical(table)
    for task in ("binary", "subtype"):
        wle = finetuned("wle_model", "gutcore_vitl14", task)
        two = finetuned("mixed_usfm_vitb16", "gutcore_vitl14", task)
        sources = {"wle": wle, "two_tower": two}
        sources.update({f: clinical(f, task) for f in FEATURE_SETS})
        for f in ("size", "clinical", "clinical_no_size", "box", "clinical_box"):
            sources[f"wle+{f}"] = late(wle, clinical(f, task))
        sources["two_tower+clinical"] = late(two, clinical("clinical", task))
        sources["two_tower+clinical_no_size"] = late(two, clinical("clinical_no_size", task))
        contrasts = [(f"wle+{f}", "wle") for f in ("size", "clinical", "clinical_no_size", "box", "clinical_box")]
        contrasts += [("two_tower+clinical", "two_tower"), ("two_tower+clinical_no_size", "two_tower"),
                      ("clinical", "wle"), ("wle+clinical", "wle+clinical_no_size"),
                      ("wle+clinical_box", "wle+clinical_no_size")]
        recall = ()
        if task == "subtype":
            sources["wle_regrade_size"] = regrade(wle, blend=False)
            sources["wle_regrade_blend"] = regrade(wle, blend=True)
            sources["two_tower_regrade_size"] = regrade(two, blend=False)
            sources["wle+clinical_regrade_size"] = regrade(late(wle, clinical("clinical", task)), blend=False)
            contrasts += [("wle_regrade_size", "wle"), ("wle_regrade_blend", "wle"),
                          ("two_tower_regrade_size", "two_tower"), ("wle+clinical_regrade_size", "wle")]
            recall = CLASSES["subtype"]
        screen.compare(OUT / task, task, sources, contrasts, recall_classes=recall)
        if task == "subtype":
            g2 = {k: sources[k] for k in ("wle", "two_tower", "size", "clinical", "box", "clinical_box",
                                          "wle+size", "wle+clinical", "wle+box", "wle_regrade_blend")}
            rows, versus = g2_panel(g2, table, [("recorded_size", "wle"), ("wle+size", "wle"),
                                                ("wle_regrade_blend", "wle"), ("wle+clinical", "wle"),
                                                ("wle+box", "wle"), ("two_tower", "wle")])
            write(OUT / "g2" / "scores.csv", rows)
            write(OUT / "g2" / "versus.csv", versus)
    summary()


def summary() -> None:
    for task in ("binary", "subtype"):
        with (OUT / task / "scores.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        print(f"\n{task}: 3-seed ensembles, balanced accuracy [95% CI]")
        for r in rows:
            extra = (f" G2 recall {float(r['recall_NET_G2']):.3f}" if r.get("recall_NET_G2") else "")
            print(f"  {r['population']:7s} {r['condition']:28s} {float(r['bal']):.3f} "
                  f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}] auroc {float(r['auroc']):.3f}{extra}")
        with (OUT / task / "versus.csv").open() as fh:
            for r in csv.DictReader(fh):
                if r["metric"] in ("bal", "auroc", "recall_NET_G2"):
                    print(f"  {r['population']:7s} {r['metric']:14s} {r['method']:28s} - {r['reference']:22s} "
                          f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")
    with (OUT / "g2" / "scores.csv").open() as fh:
        print("\nG2 vs G1 among true NETs (3-seed ensembles)")
        for r in csv.DictReader(fh):
            print(f"  {r['population']:11s} {r['condition']:20s} n={r['n']:4s} G2={r['n_g2']:3s} "
                  f"AUROC {float(r['auroc']):.3f} [{float(r['auroc_lo']):.3f}, {float(r['auroc_hi']):.3f}] "
                  f"AP {float(r['ap']):.3f} (prevalence {float(r['prevalence']):.3f})")
    with (OUT / "g2" / "versus.csv").open() as fh:
        for r in csv.DictReader(fh):
            print(f"  {r['population']:11s} {r['metric']:5s} {r['method']:20s} - {r['reference']:5s} "
                  f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")


if __name__ == "__main__":
    main()
