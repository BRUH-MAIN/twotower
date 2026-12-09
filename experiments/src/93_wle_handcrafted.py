"""Experiment 93: hand-crafted WLE colour, vessel and surface features at native resolution
(literature round 6, lead 2; Claude, 2026-12-09).

The only image-based rectal NET grading result found is a reader-scored vascular
pattern (Zheng et al., Dig Liver Dis 2025, doi:10.1016/j.dld.2024.12.002), and
endoscopic high-risk signs of rectal NETs are central depression, erosion,
hyperaemia and an irregular surface. Our towers see a 224-px resize of the
lesion crop. This script measures such cues on the native-resolution frame,
inside the largest annotated lesion box and in a ring around it (the box grown
by 50% per side, minus the box; as in 74's echo features):

  * colour (CIELAB, highlights excluded): L*, a*, b* mean and SD inside, ring
    means, inside-minus-ring differences, chroma and hue angle inside;
  * vessels: a Frangi-type vesselness for dark tubular structures on the green
    channel, scales 1.5/3/5 px; mean inside and in the ring, their ratio, and
    the share of inside pixels above the ring's 90th percentile;
  * surface: mean gradient magnitude of L* inside and in the ring; grey-level
    co-occurrence contrast and homogeneity inside; the centre-vs-rim contrast
    of L* and a* within the box (central depression / redness); highlight share;
  * geometry: box aspect ratio and sqrt(area fraction).

Patient features are the mean over that patient's WLE frames. A standardised
logistic model (C from 0.01/0.1/1/10 on the select split, fitted on fit) is
scored alone and late-fused with the frozen GutCore WLE head (60) and the
fine-tuned GutCore WLE model (34, 51 condition wle_model), on 63's nested folds,
seeds 42/123/7, paired bootstrap + Holm (63's compare). NET grading: a
G2-vs-G1 logistic on the hand-crafted features (C fixed at 0.1) inside the
fit split's NETs, used to regrade the image model's NET mass, as in 92.
Descriptive: per-feature one-vs-rest and G2-vs-G1 AUROC, and a site probe
(Center-1 vs Centres 2-6 among NET G1 patients).

    python -m experiments.src.93_wle_handcrafted
"""
from __future__ import annotations

import csv
import importlib
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

from cadsel.joint_fusion_data import _boxes_for

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
OUT = screen.PROJECT_ROOT / "experiments/results/93_wle_handcrafted"
NAMES = ("L_in", "a_in", "b_in", "L_sd_in", "a_sd_in", "b_sd_in", "L_ring", "a_ring", "b_ring",
         "L_diff", "a_diff", "b_diff", "chroma_in", "hue_in",
         "vessel_in", "vessel_ring", "vessel_ratio", "vessel_share_in",
         "grad_in", "grad_ring", "grad_ratio", "glcm_contrast_in", "glcm_homog_in",
         "centre_rim_L", "centre_rim_a", "highlight_share_in", "aspect", "sqrt_area")
SCALES = (1.5, 3.0, 5.0)


def vesselness(g: np.ndarray) -> np.ndarray:
    """Max over scales of a Frangi-type response to dark ridges (vessels on the green channel)."""
    out = np.zeros_like(g)
    for s in SCALES:
        hxx = ndimage.gaussian_filter(g, s, order=(0, 2)) * s * s
        hyy = ndimage.gaussian_filter(g, s, order=(2, 0)) * s * s
        hxy = ndimage.gaussian_filter(g, s, order=(1, 1)) * s * s
        tmp = np.sqrt((hxx - hyy) ** 2 + 4 * hxy ** 2)
        l1, l2 = (hxx + hyy - tmp) / 2, (hxx + hyy + tmp) / 2          # l1 <= l2
        swap = np.abs(l1) > np.abs(l2)
        small, big = np.where(swap, l2, l1), np.where(swap, l1, l2)    # |small| <= |big|
        rb2 = (small / np.where(big == 0, 1e-10, big)) ** 2
        s2 = small ** 2 + big ** 2
        c = 0.5 * np.sqrt(s2.max()) + 1e-10
        v = np.exp(-rb2 / (2 * 0.5 ** 2)) * (1 - np.exp(-s2 / (2 * c ** 2)))
        v[big <= 0] = 0                                                 # dark ridge: big eigenvalue positive
        out = np.maximum(out, v)
    return out


def glcm(q: np.ndarray, levels: int = 32) -> tuple[float, float]:
    """Contrast and homogeneity of the symmetric 1-px horizontal + vertical co-occurrence matrix."""
    pairs = [(q[:, :-1], q[:, 1:]), (q[:-1, :], q[1:, :])]
    m = np.zeros((levels, levels))
    for a, b in pairs:
        m += np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels)
    m = m + m.T
    m /= max(m.sum(), 1)
    i, j = np.indices(m.shape)
    return float((m * (i - j) ** 2).sum()), float((m / (1 + np.abs(i - j))).sum())


def frame_features(args) -> tuple[str, np.ndarray | None]:
    key, image, label = args
    bgr = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    sample = type("S", (), {"label": label})()
    boxes = _boxes_for(sample, W, H)
    if not boxes:
        return key, None
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return key, None
    gx, gy = bw // 2, bh // 2
    X1, Y1, X2, Y2 = max(0, x1 - gx), max(0, y1 - gy), min(W, x2 + gx), min(H, y2 + gy)
    crop = bgr[Y1:Y2, X1:X2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    highlight = (hsv[..., 2] > 230) & (hsv[..., 1] < 40)
    inside = np.zeros(crop.shape[:2], bool)
    inside[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = True
    ring = ~inside
    use_in, use_ring = inside & ~highlight, ring & ~highlight
    if use_in.sum() < 16:
        use_in = inside
    if use_ring.sum() < 16:
        use_ring = ring if ring.sum() >= 16 else inside

    def mean(x, m):
        return float(x[m].mean())

    v = vesselness(crop[..., 1].astype(np.float32) / 255)
    v_ring = v[use_ring]
    thr = np.percentile(v_ring, 90)
    gm = np.hypot(ndimage.sobel(L, 0), ndimage.sobel(L, 1))
    box = L[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    q = np.clip((box / 100 * 32).astype(int), 0, 31)
    contrast, homog = glcm(q)
    cy, cx = np.indices(box.shape)
    r = np.hypot((cy - bh / 2) / (bh / 2), (cx - bw / 2) / (bw / 2))
    centre, rim = r < 0.5, (r >= 0.5) & (r <= 1.0)
    a_box = A[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    m_in = [mean(c, use_in) for c in (L, A, B)]
    m_ring = [mean(c, use_ring) for c in (L, A, B)]
    feats = [*m_in, *(float(c[use_in].std()) for c in (L, A, B)), *m_ring,
             *(a - b for a, b in zip(m_in, m_ring)),
             float(np.hypot(m_in[1], m_in[2])), float(np.degrees(np.arctan2(m_in[2], m_in[1]))),
             mean(v, use_in), float(v_ring.mean()), mean(v, use_in) / max(float(v_ring.mean()), 1e-6),
             float((v[use_in] > thr).mean()),
             mean(gm, use_in), mean(gm, use_ring), mean(gm, use_in) / max(mean(gm, use_ring), 1e-6),
             contrast, homog,
             float(box[centre].mean() - box[rim].mean()), float(a_box[centre].mean() - a_box[rim].mean()),
             float(highlight[inside].mean()), bw / bh, float(np.sqrt(bw * bh / (W * H)))]
    return key, np.array(feats, dtype=np.float64)


def patient_features() -> dict:
    path = OUT / "wle_handcrafted_features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return {str(k): v for k, v in zip(d["patient_key"], d["features"])}
    frames = sorted((s for s in screen.get_spec("cadsel").manifest() if s.modality == "WLE"), key=lambda s: str(s.image))
    jobs = [(s.patient_key, str(s.image), s.label) for s in frames]
    per, skipped = {}, 0
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as pool:
        for i, (key, f) in enumerate(pool.map(frame_features, jobs, chunksize=8)):
            if f is None or not np.isfinite(f).all():
                skipped += 1
            else:
                per.setdefault(key, []).append(f)
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(jobs)} WLE frames", flush=True)
    out = {k: np.mean(v, axis=0) for k, v in per.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted(out)
    np.savez(path, patient_key=np.array(keys), features=np.stack([out[k] for k in keys]), names=np.array(NAMES))
    print(f"{len(jobs)} WLE frames, {skipped} without a usable box; {len(out)} patients", flush=True)
    return out


def fit_oof(feats: dict) -> None:
    e74 = importlib.import_module("experiments.src.74_eus_echo_features")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    for task in ("binary", "subtype"):
        n = len(screen.patient_classes(task))
        for seed in e54.SEEDS:
            names = ["hc_only"] + (["g2hc"] if task == "subtype" else [])
            if all((OUT / "oof" / f"{c}__{task}__s{seed}.npz").exists() for c in names):
                continue
            rows = {c: [] for c in names}
            for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                missing = [k for k in fit + select + test if k not in feats]
                if missing:
                    raise ValueError(f"{len(missing)} patients have no WLE features")
                X = {k: feats[k] for k in fit + select + test}
                model = e74.echo_model(np.stack([X[k] for k in fit]), np.array([labels[k] for k in fit]),
                                       np.stack([X[k] for k in select]), np.array([labels[k] for k in select]),
                                       n, seed)
                probs = np.zeros((len(test), n))
                probs[:, model.classes_] = model.predict_proba(np.stack([X[k] for k in test]))
                rows["hc_only"].extend(zip(test, [fold] * len(test), [labels[k] for k in test],
                                           [k in paired for k in test], probs))
                if task == "subtype":
                    nets = [k for k in fit if labels[k] in (0, 1)]
                    g = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced",
                                                                           max_iter=5000, random_state=seed))
                    g.fit(np.stack([X[k] for k in nets]), np.array([labels[k] for k in nets]))
                    q = np.zeros((len(test), n))
                    q[:, :2] = g.predict_proba(np.stack([X[k] for k in test]))
                    rows["g2hc"].extend(zip(test, [fold] * len(test), [labels[k] for k in test],
                                            [k in paired for k in test], q))
            for c, data in rows.items():
                screen.save_oof(OUT, c, task, seed, data)
            print(f"{task} seed {seed}: fitted {', '.join(names)}", flush=True)


def report() -> None:
    e92 = importlib.import_module("experiments.src.92_size_grading")
    table = e92.patient_table()
    for task in ("binary", "subtype"):
        hc = lambda s, t=task: screen.read_oof(OUT / "oof" / f"hc_only__{t}__s{s}.npz")   # noqa: E731
        wle_ft = e92.finetuned("wle_model", "gutcore_vitl14", task)

        def frozen(s, t=task):
            run, ref = screen.frozen_oof("wle_only", t, s), hc(s)
            if not np.array_equal(run["patient_key"], ref["patient_key"]):
                raise ValueError("frozen head and hand-crafted OOFs list different patients")
            for col in ("y", "fold"):
                if not np.array_equal(run[col], ref[col]):
                    raise ValueError(f"frozen head disagrees on {col}")
            return dict(ref, probs=run["probs"])

        sources = {"wle_ft": wle_ft, "wle_frozen": frozen, "hc_only": hc,
                   "wle_ft+hc": e92.late(wle_ft, hc), "wle_frozen+hc": e92.late(frozen, hc),
                   "wle_ft+size": e92.late(wle_ft, e92.clinical("size", task))}
        contrasts = [("wle_ft+hc", "wle_ft"), ("wle_frozen+hc", "wle_frozen"), ("hc_only", "wle_frozen"),
                     ("wle_ft+hc", "wle_ft+size")]
        recall = ()
        if task == "subtype":
            def regrade_hc(image, blend):
                def source(s):
                    run, g = image(s), screen.read_oof(OUT / "oof" / f"g2hc__subtype__s{s}.npz")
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
            sources["wle_ft_regrade_hc"] = regrade_hc(wle_ft, False)
            sources["wle_ft_regrade_hc_blend"] = regrade_hc(wle_ft, True)
            sources["wle_ft_regrade_size"] = e92.regrade(wle_ft, blend=False)
            contrasts += [("wle_ft_regrade_hc", "wle_ft"), ("wle_ft_regrade_hc_blend", "wle_ft"),
                          ("wle_ft_regrade_hc", "wle_ft_regrade_size")]
            recall = e92.CLASSES["subtype"]
        screen.compare(OUT / task, task, sources, contrasts, recall_classes=recall)
        if task == "subtype":
            g2 = {k: sources[k] for k in ("wle_ft", "wle_frozen", "hc_only", "wle_ft+hc", "wle_ft_regrade_hc_blend")}
            g2["g2hc"] = lambda s: screen.read_oof(OUT / "oof" / f"g2hc__subtype__s{s}.npz")
            rows, versus = e92.g2_panel(g2, table, [("g2hc", "wle_ft"), ("hc_only", "wle_ft"),
                                                    ("wle_ft+hc", "wle_ft"), ("g2hc", "recorded_size")])
            e92.write(OUT / "g2" / "scores.csv", rows)
            e92.write(OUT / "g2" / "versus.csv", versus)
    describe(table)


def describe(table: dict) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    feats = patient_features()
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    subtype = {s.patient_key: s.subtype for s in samples}
    keys = sorted(feats)
    X = np.stack([feats[k] for k in keys])
    st = np.array([subtype[k] for k in keys])
    size = np.array([table[k]["size"] for k in keys])

    def auc(pos, score):
        r = rankdata(score)
        return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))

    rows = []
    net = np.isin(st, ("NET_G1", "NET_G2"))
    small = net & (size < 1)
    for j, f in enumerate(NAMES):
        row = {"feature": f}
        for c in ("NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm"):
            row[f"{c}_vs_rest"] = auc(st == c, X[:, j])
        row["G2_vs_G1"] = auc(st[net] == "NET_G2", X[net, j])
        row["G2_vs_G1_lt1cm"] = auc(st[small] == "NET_G2", X[small, j])
        ok = net & np.isfinite(size)
        row["spearman_size_net"] = float(np.corrcoef(rankdata(X[ok, j]), rankdata(size[ok]))[0, 1])
        rows.append(row)
    e92 = importlib.import_module("experiments.src.92_size_grading")
    e92.write(OUT / "feature_auroc.csv", rows)
    g1 = [k for k in keys if subtype[k] == "NET_G1"]
    y = np.array([centre[k] == "Center-1" for k in g1], dtype=int)
    Xg = np.stack([feats[k] for k in g1])
    p = np.zeros(len(g1))
    for s in e54.SEEDS:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xg, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
            p[te] += m.fit(Xg[tr], y[tr]).predict_proba(Xg[te])[:, 1] / len(e54.SEEDS)
    site = auc(y == 1, p)
    e92.write(OUT / "site_probe.csv", [dict(features="wle_handcrafted", n_center1=int(y.sum()),
                                            n_other=int((1 - y).sum()), site_auroc=site)])
    print(f"site probe (Center-1 vs 2-6 among NET G1): AUROC {site:.3f}")
    top = sorted(rows, key=lambda r: -abs(r["G2_vs_G1"] - 0.5))[:8]
    print("strongest single features for G2 vs G1 (AUROC; <1 cm; Spearman with size):",
          *(f"{r['feature']}: {r['G2_vs_G1']:.3f}; {r['G2_vs_G1_lt1cm']:.3f}; {r['spearman_size_net']:+.2f}" for r in top),
          sep="\n  ")


def summary() -> None:
    for task in ("binary", "subtype"):
        with (OUT / task / "scores.csv").open() as fh:
            print(f"\n{task}: 3-seed ensembles")
            for r in csv.DictReader(fh):
                extra = f" G2 recall {float(r['recall_NET_G2']):.3f}" if r.get("recall_NET_G2") else ""
                print(f"  {r['population']:7s} {r['condition']:24s} bal {float(r['bal']):.3f} "
                      f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}] auroc {float(r['auroc']):.3f}{extra}")
        with (OUT / task / "versus.csv").open() as fh:
            for r in csv.DictReader(fh):
                if r["metric"] in ("bal", "auroc", "recall_NET_G2"):
                    print(f"  {r['population']:7s} {r['metric']:14s} {r['method']:24s} - {r['reference']:20s} "
                          f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] "
                          f"Holm {float(r['p_holm']):.3f}")
    for name in ("scores", "versus"):
        with (OUT / "g2" / f"{name}.csv").open() as fh:
            for r in csv.DictReader(fh):
                if name == "scores" and r["population"] in ("net", "net_lt1cm"):
                    print(f"  G2 {r['population']:9s} {r['condition']:24s} AUROC {float(r['auroc']):.3f} "
                          f"[{float(r['auroc_lo']):.3f}, {float(r['auroc_hi']):.3f}] AP {float(r['ap']):.3f}")
                elif name == "versus" and r["population"] == "net":
                    print(f"  G2 {r['metric']:5s} {r['method']:24s} - {r['reference']:14s} {float(r['delta']):+.3f} "
                          f"[{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")


def main() -> None:
    feats = patient_features()
    fit_oof(feats)
    report()
    summary()


if __name__ == "__main__":
    main()
