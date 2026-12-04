"""Monocular-depth shape features for WLE and EUS (experiment 86, 2026-12-04, Claude).

Question: would a 2D-image-to-depth model enrich the EUS features? An EUS B-mode
frame already is a depth map (row or radius = distance from the transducer,
brightness = echo strength), so a depth model trained on photographs finds no
perspective, occlusion or shading cues there. WLE frames are real perspective
scenes, where depth could describe the lesion's bulge. Both are tested here.

1. Depth Anything V2 Small (``depth-anything/Depth-Anything-V2-Small-hf``, relative
   inverse depth: larger = nearer) on every WLE and EUS frame that has a lesion box,
   full frame at the processor's default 518 px, upsampled back to the frame. The
   map is normalised per frame: (d - median) / (p95 - p5).
2. Diagnostic per frame: R^2 of the normalised map on grey intensity (linear +
   square), on position (row, column, radius from the centre; linear + square) and on
   both. Whole frame on a 64 x 64 grid, and in the lesion region (box + ring). A map
   that intensity and position explain adds little the image encoders lack. Read the
   whole-frame position R^2: in the small lesion region a quadratic in position also
   describes a genuine dome, so the region's position R^2 is high either way.
3. Depth shape features in the largest lesion box and its ring (the box grown by 50%
   per side, minus the box; as in 74): prominence (mean and 90th percentile inside
   minus the ring mean), relief (p90 - p10 inside), SD inside and in the ring,
   gradient magnitude inside and across the box edge (scaled by the box side), and a
   quadratic surface fit inside the box (dome = -(a + b), tilt, residual RMS).
4. Matched WLE control without depth: box geometry and colour inside vs the ring
   (aspect, size relative to the frame, grey level, chromaticity, a yellow index).
   For EUS the control is 74's echo features.
5. Patient features are frame means. Logistic models (median imputation and
   standardisation fitted on the fit split; C from 0.01/0.1/1/10 chosen on the select
   split) are scored alone and late-fused (probability mean) with the fine-tuned
   GutCore WLE run, and on EUS patients with fine-tuned USFM too, in 63's nested
   folds, seeds 42/123/7: 3-seed ensembles, patient bootstrap, Holm per panel.

Boxes are the annotated ones: 82 showed the CV numbers depend on them, so read this
with the same caveat as 74.

    python -m experiments.src.86_depth_features [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import time

import numpy as np
from PIL import Image

from cadsel.joint_fusion_data import _boxes_for

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e74 = importlib.import_module("experiments.src.74_eus_echo_features")
e54, e49 = screen.e54, screen.e49
OUT = screen.PROJECT_ROOT / "experiments/results/86_depth_features"
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
MODEL_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
# A local copy (config, preprocessor config, model.safetensors at MODEL_REVISION) is used when present:
# the Hub download can stall on slow links.
MODEL_DIR = screen.PROJECT_ROOT / "external_data/86_depth/Depth-Anything-V2-Small-hf"
DEPTH_NAMES = ("prom_mean", "prom_peak", "relief_in", "sd_in", "sd_ring", "grad_in", "grad_edge", "dome", "tilt",
               "fit_rms")
COLOUR_NAMES = ("aspect", "size", "grey_in", "grey_ring", "grey_ratio", "grey_sd_in", "r_in", "g_in", "r_diff",
                "g_diff", "yellow_diff")
DIAG_NAMES = ("frame_r2_intensity", "frame_r2_position", "frame_r2_both", "frame_rho_intensity",
              "roi_r2_intensity", "roi_r2_position", "roi_r2_both", "roi_rho_intensity")
GRID = 64
SUBTYPES = ("NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm")


def largest_box(sample, W, H):
    boxes = _boxes_for(sample, W, H)
    if not boxes:
        return None
    box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return box if box[2] - box[0] >= 4 and box[3] - box[1] >= 4 else None


def _pool(a, w, h):
    return np.asarray(Image.fromarray(np.ascontiguousarray(a, dtype=np.float32)).resize((w, h), Image.BOX),
                      dtype=np.float64)


def _r2(y, cols):
    X = np.column_stack([np.ones(len(y)), *cols])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(1 - (y - X @ coef).var() / max(y.var(), 1e-12))


def _explained(dn, grey):
    """R^2 of the depth map on intensity, position and both, plus Spearman rho with intensity."""
    from scipy.stats import spearmanr

    h, w = dn.shape
    y = dn.ravel()
    g = grey.ravel()
    yy, xx = np.mgrid[0:h, 0:w]
    yy, xx = ((yy + 0.5) / h * 2 - 1).ravel(), ((xx + 0.5) / w * 2 - 1).ravel()
    rr = np.hypot(yy, xx)
    inten, pos = [g, g * g], [yy, yy * yy, xx, xx * xx, rr, rr * rr]
    rho = spearmanr(y, g).statistic if g.std() > 0 and y.std() > 0 else np.nan
    return [_r2(y, inten), _r2(y, pos), _r2(y, inten + pos), float(rho)]


def frame_features(d, rgb, box):
    """d: relative inverse depth (H, W); rgb: (H, W, 3) in [0, 1]; box: xyxy pixels."""
    H, W = d.shape
    lo, med, hi = np.percentile(d, [5, 50, 95])
    dn = (d - med) / max(hi - lo, 1e-6)
    grey = rgb.mean(2)
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = max(0, x1 - bw // 2), max(0, y1 - bh // 2), min(W, x2 + bw // 2), min(H, y2 + bh // 2)
    roi, roi_rgb = dn[Y1:Y2, X1:X2], rgb[Y1:Y2, X1:X2]
    ix1, iy1, ix2, iy2 = x1 - X1, y1 - Y1, x2 - X1, y2 - Y1
    inner_m = np.zeros(roi.shape, bool)
    inner_m[iy1:iy2, ix1:ix2] = True
    ring_m = ~inner_m if (~inner_m).any() else inner_m
    inner, ring = roi[inner_m], roi[ring_m]
    side = float(np.sqrt(bw * bh))
    gy, gx = np.gradient(roi)
    gmag = np.hypot(gx, gy) * side
    ex, ey = max(1, bw // 10), max(1, bh // 10)
    band = np.zeros(roi.shape, bool)
    band[max(0, iy1 - ey):iy2 + ey, max(0, ix1 - ex):ix2 + ex] = True
    band[iy1 + ey:iy2 - ey, ix1 + ex:ix2 - ex] = False
    step = max(1, int(np.ceil(max(bw, bh) / 64)))
    ys, xs = np.mgrid[y1:y2:step, x1:x2:step]
    z = dn[ys, xs].ravel()
    u = ((xs + 0.5 - (x1 + x2) / 2) / (bw / 2)).ravel()
    v = ((ys + 0.5 - (y1 + y2) / 2) / (bh / 2)).ravel()
    A = np.stack([u * u, v * v, u * v, u, v, np.ones_like(u)], 1)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    p10, p90 = np.percentile(inner, [10, 90])
    depth = [inner.mean() - ring.mean(), p90 - ring.mean(), p90 - p10, inner.std(), ring.std(),
             gmag[inner_m].mean(), gmag[band].mean(), -(coef[0] + coef[1]), np.hypot(coef[3], coef[4]),
             np.sqrt(np.mean((z - A @ coef) ** 2))]

    cin, cring = roi_rgb[inner_m].mean(0), roi_rgb[ring_m].mean(0)
    chroma_in, chroma_ring = cin / max(cin.sum(), 1e-6), cring / max(cring.sum(), 1e-6)

    def yellow(c):
        return (c[0] + c[1]) / 2 - c[2]

    colour = [bw / bh, side / np.sqrt(W * H), cin.mean(), cring.mean(), cin.mean() / max(cring.mean(), 1e-3),
              roi_rgb[inner_m].mean(1).std(), chroma_in[0], chroma_in[1], chroma_in[0] - chroma_ring[0],
              chroma_in[1] - chroma_ring[1], yellow(cin) - yellow(cring)]

    rh, rw = roi.shape
    diag = (_explained(_pool(dn, GRID, GRID), _pool(grey, GRID, GRID))
            + _explained(_pool(roi, min(GRID, rw), min(GRID, rh)),
                         _pool(grey[Y1:Y2, X1:X2], min(GRID, rw), min(GRID, rh))))
    return np.array(depth), np.array(colour), np.array(diag)


def frames(device):
    """Per-frame depth, colour and diagnostic features for every WLE and EUS frame with a lesion box (cached)."""
    path = OUT / "frame_features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    import hashlib

    local = (MODEL_DIR / "model.safetensors").exists()
    source = str(MODEL_DIR) if local else MODEL_ID
    kwargs = {} if local else {"revision": MODEL_REVISION}
    proc = AutoImageProcessor.from_pretrained(source, **kwargs)
    model = AutoModelForDepthEstimation.from_pretrained(source, **kwargs).to(device).eval()
    sha = hashlib.sha256((MODEL_DIR / "model.safetensors").read_bytes()).hexdigest() if local else None
    samples = sorted((s for s in screen.get_spec("cadsel").manifest() if s.modality in ("WLE", "EUS")),
                     key=lambda s: str(s.image))
    rows, skipped, t0 = [], {"WLE": 0, "EUS": 0}, time.time()
    for i, s in enumerate(samples):
        with Image.open(s.image) as raw:
            img = raw.convert("RGB")
        W, H = img.size
        box = largest_box(s, W, H)
        if box is None:
            skipped[s.modality] += 1
            continue
        inputs = proc(images=img, return_tensors="pt").to(device)
        with torch.inference_mode():
            pred = model(**inputs).predicted_depth
            d = torch.nn.functional.interpolate(pred[:, None].float(), size=(H, W), mode="bicubic",
                                                align_corners=False)[0, 0].cpu().numpy()
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        depth, colour, diag = frame_features(d.astype(np.float64), rgb, box)
        rows.append((s.patient_key, s.modality, str(s.image), depth, colour, diag))
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(samples)} frames ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(patient_key=np.array([r[0] for r in rows]), modality=np.array([r[1] for r in rows]),
               image=np.array([r[2] for r in rows]), depth=np.stack([r[3] for r in rows]),
               colour=np.stack([r[4] for r in rows]), diag=np.stack([r[5] for r in rows]))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    info = dict(model=MODEL_ID, revision=MODEL_REVISION, local_copy=local, weights_sha256=sha, device=str(device),
                frames_scored={m: int((out["modality"] == m).sum()) for m in ("WLE", "EUS")},
                frames_without_box=skipped, seconds=round(time.time() - t0, 1))
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)
    return out


def patient_means(fr, modality, field):
    m = fr["modality"] == modality
    keys, X = fr["patient_key"][m], fr[field][m]
    return {k: X[keys == k].mean(0) for k in np.unique(keys)}


def fit_predict(feats, dim, fit, select, test, labels, n_classes, seed):
    """Logistic model on patient features; patients without features are imputed from the fit split."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def X(keys):
        return np.stack([feats.get(k, np.full(dim, np.nan)) for k in keys])

    yfit, ysel = np.array([labels[k] for k in fit]), np.array([labels[k] for k in select])
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed))
        m.fit(X(fit), yfit)
        bal = e54.bal_acc(ysel, m.predict(X(select)), n_classes)
        if best is None or bal > best[0]:
            best = (bal, m)
    probs = np.zeros((len(test), n_classes))
    probs[:, best[1].classes_] = best[1].predict_proba(X(test))
    return probs


def score_arms(arms, task, restrict=None):
    """Nested-CV OOF predictions for each feature arm; ``restrict`` limits every split to those patients."""
    n_classes = len(screen.patient_classes(task))
    for name, feats in arms.items():
        dim = len(next(iter(feats.values())))
        for seed in e54.SEEDS:
            if (OUT / "oof" / f"{name}__{task}__s{seed}.npz").exists():
                continue
            rows = []
            for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                if restrict is not None:
                    fit, select, test = ([k for k in part if k in restrict] for part in (fit, select, test))
                probs = fit_predict(feats, dim, fit, select, test, labels, n_classes, seed)
                rows.extend((k, fold, labels[k], k in paired if restrict is None else True, p)
                            for k, p in zip(test, probs))
            screen.save_oof(OUT, name, task, seed, rows)
            print(f"{name} {task} seed={seed}: {len(rows)} patients", flush=True)


def late(parts):
    for p in parts[1:]:
        if not np.array_equal(p["patient_key"], parts[0]["patient_key"]):
            raise ValueError("late fusion parts list patients in different orders")
    return dict(parts[0], probs=np.mean([p["probs"] for p in parts], axis=0))


def finetuned(task):
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("usfm_vitb16", "gutcore_vitl14"))
    return groups["wle_model", "gutcore_vitl14", task], groups["eus_model", "usfm_vitb16", task]


def aligned(run, ref, label):
    """A 41 fine-tuned run reordered to ``ref``'s patients, with labels and folds checked."""
    order = {k: i for i, k in enumerate(run["patient_key"].tolist())}
    idx = np.array([order[k] for k in ref["patient_key"].tolist()])
    out = dict(ref, probs=run["probs_fused"][idx])
    for col in ("y", "fold"):
        if not np.array_equal(run[col][idx], ref[col]):
            raise ValueError(f"{label} disagrees with the 86 splits on {col}")
    return out


def report(task):
    oof = lambda name, s: screen.read_oof(OUT / "oof" / f"{name}__{task}__s{s}.npz")  # noqa: E731
    wle_ft, eus_ft = finetuned(task)

    gut = lambda s: aligned(wle_ft[s], oof("wle_depth", s), "GutCore WLE")  # noqa: E731
    sources = {
        "gutcore_ft": gut,
        "wle_colour": lambda s: oof("wle_colour", s),
        "wle_depth": lambda s: oof("wle_depth", s),
        "wle_colour_depth": lambda s: oof("wle_colour_depth", s),
        "late_ft_colour": lambda s: late([gut(s), oof("wle_colour", s)]),
        "late_ft_depth": lambda s: late([gut(s), oof("wle_depth", s)]),
        "late_ft_colour_depth": lambda s: late([gut(s), oof("wle_colour_depth", s)]),
    }
    screen.compare(OUT / "wle" / task, task, sources,
                   [("late_ft_depth", "gutcore_ft"), ("late_ft_colour_depth", "late_ft_colour"),
                    ("wle_colour_depth", "wle_colour"), ("late_ft_colour", "gutcore_ft")],
                   populations=("all", "rectum"))

    eus_ref = lambda s: oof("eus_depth", s)  # noqa: E731
    gut_e = lambda s: aligned(wle_ft[s], eus_ref(s), "GutCore WLE (EUS patients)")  # noqa: E731
    usfm = lambda s: aligned(eus_ft[s], eus_ref(s), "USFM EUS")  # noqa: E731
    sources = {
        "echo_only": lambda s: oof("eus_echo", s),
        "eus_depth": eus_ref,
        "eus_echo_depth": lambda s: oof("eus_echo_depth", s),
        "gutcore_ft": gut_e,
        "usfm_ft": usfm,
        "late_gutcore_usfm_ft": lambda s: late([gut_e(s), usfm(s)]),
        "late_ft_echo": lambda s: late([gut_e(s), usfm(s), oof("eus_echo", s)]),
        "late_ft_depth": lambda s: late([gut_e(s), usfm(s), eus_ref(s)]),
        "late_ft_echo_depth": lambda s: late([gut_e(s), usfm(s), oof("eus_echo_depth", s)]),
    }
    screen.compare(OUT / "eus" / task, task, sources,
                   [("eus_depth", "echo_only"), ("eus_echo_depth", "echo_only"),
                    ("late_ft_depth", "late_gutcore_usfm_ft"), ("late_ft_echo_depth", "late_ft_echo")],
                   populations=("eus", "rectum"))


def check_echo(task):
    """The refitted echo arm must equal 74's echo OOF (same features, folds and C grid)."""
    worst = 0.0
    for s in e54.SEEDS:
        a = screen.read_oof(OUT / "oof" / f"eus_echo__{task}__s{s}.npz")
        b = screen.read_oof(e74.OUT / "oof" / f"echo_only__{task}__s{s}.npz")
        if not (np.array_equal(a["patient_key"], b["patient_key"]) and np.array_equal(a["fold"], b["fold"])):
            raise ValueError("86 echo arm covers different patients or folds than 74")
        worst = max(worst, float(np.abs(a["probs"] - b["probs"]).max()))
    print(f"{task}: max |p(86 echo) - p(74 echo)| = {worst:.2e}", flush=True)
    return worst


def diagnostics(fr):
    rows = []
    for mod in ("WLE", "EUS"):
        D = fr["diag"][fr["modality"] == mod]
        for j, name in enumerate(DIAG_NAMES):
            q1, q2, q3 = np.nanpercentile(D[:, j], [25, 50, 75])
            rows.append(dict(modality=mod, measure=name, n_frames=len(D), median=q2, q1=q1, q3=q3))
            print(f"{mod} {name}: median {q2:.3f} (IQR {q1:.3f}-{q3:.3f})", flush=True)
    screen.write_csv(OUT / "depth_explained.csv", rows)


def feature_auroc(feats, names, path):
    """Descriptive one-vs-rest AUROC of each patient feature per subtype."""
    from scipy.stats import rankdata

    subtype = {s.patient_key: s.subtype for s in screen.get_spec("cadsel").manifest()}
    keys = sorted(feats)
    X = np.stack([feats[k] for k in keys])
    st = np.array([subtype[k] for k in keys])
    out = []
    for j, feat in enumerate(names):
        row = {"feature": feat}
        r = rankdata(X[:, j])
        for c in SUBTYPES:
            pos = st == c
            if pos.any() and (~pos).any():
                row[c] = float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
        out.append(row)
    screen.write_csv(path, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fr = frames(args.device)
    diagnostics(fr)
    wle_depth, wle_colour = patient_means(fr, "WLE", "depth"), patient_means(fr, "WLE", "colour")
    eus_depth = patient_means(fr, "EUS", "depth")
    echo = e74.patient_features()
    both = {k: np.concatenate([wle_colour[k], wle_depth[k]]) for k in wle_depth}
    echo_depth = {k: np.concatenate([echo[k], eus_depth[k]]) for k in echo if k in eus_depth}
    missing = sorted(set(echo) - set(eus_depth))
    print(f"patients: WLE depth {len(wle_depth)}, EUS depth {len(eus_depth)}, echo {len(echo)}, "
          f"echo without EUS depth {len(missing)}", flush=True)
    feature_auroc(wle_depth, DEPTH_NAMES, OUT / "wle_depth_feature_auroc.csv")
    feature_auroc(eus_depth, DEPTH_NAMES, OUT / "eus_depth_feature_auroc.csv")
    for task in e49.TASKS:
        score_arms({"wle_colour": wle_colour, "wle_depth": wle_depth, "wle_colour_depth": both}, task)
        score_arms({"eus_echo": echo, "eus_depth": eus_depth, "eus_echo_depth": echo_depth}, task,
                   restrict=set(echo))
        check_echo(task)
        report(task)


if __name__ == "__main__":
    main()
