"""Experiment 108: clinical concepts, hand-crafted (8a) and from local VLMs (8b/8c, added when the weights are local)
(literature round 7, lead 8; agy 1-2, 5; Codex F1 + F2; Claude session executor, 2026-12-10).

8a: concepts that 93 (WLE colour / vessel / surface) and 74 (EUS echo) do not already measure, at native resolution
inside the largest annotated box (r = normalised elliptical radius of the box-inscribed ellipse, r = 1 on it):
  WLE (CIELAB, specular highlights excluded as in 93)
    depr_slope_L / depr_curv_L    linear slope and quadratic curvature of mean L* over 5 radial rings (0-1):
                                  central depression shading profile (93 only has centre-minus-rim)
    red_slope_a / red_curv_a      the same for a* (redness gradient)
    shading_aniso                 SD of L* over 8 angular sectors (r < 1) / SD of L* inside: one-sided shading
    coherence                     mean structure-tensor coherence of L* inside (sigma 1, rho 4): surface regularity
    orient_entropy                magnitude-weighted gradient-orientation entropy inside (18 bins, normalised)
  EUS (grey level)
    margin_grad                   mean gradient magnitude (sigma 1.5) in 0.85 <= r <= 1.15 / mean in the box +- 50%
    margin_contrast               (mean in 0.6 <= r < 0.85 - mean in 1.15 < r <= 1.4) / SD in r <= 1.4
    margin_irregularity           SD over 16 sectors of the radius of the strongest edge in 0.6 <= r <= 1.4
    glcm_homog                    GLCM homogeneity inside r < 0.8 (32 levels, 93's definition)
  Patient feature = mean over frames.

Heads, PRESPECIFIED (fixed before scoring):
  WLE concepts -> G2 vs G1 among the 455 NETs, 106's harness exactly (63's subtype folds restricted to NETs; frozen
     GutCore logit cross-fitted; L2 logistic, C on select by log loss). Arms: hc_wle (93's 26 non-geometry
     features + GutCore logit = 106 size_free), hc_wle_c (+ the 7 WLE concepts), c_only (7 concepts),
     crl_only (93's centre_rim_L + centre_rim_a: the hand-crafted counterpart). Metrics within_band_auroc
     [PRIMARY], recall_lt1cm_at_spec90 [PRIMARY], auroc, ap; populations net, net_rectal.
     Contrasts (Holm per metric x population): hc_wle_c - hc_wle [PRIMARY], c_only - crl_only.
  EUS concepts -> 101's calibrated WLE + EUS pool on the 421 EUS patients (EUS base = PCA 32 of USFM + 74's echo;
     form chosen on select), tasks binary and subtype. Arms pool_base vs pool_c (echo + the 4 EUS concepts).
     Per-patient log loss, paired class-stratified bootstrap; Holm across the 2 tasks; populations eus, eus_rectal.
  GATE 8a: a block is kept if its PRIMARY contrast has Holm p < 0.05 (WLE: either primary metric on net; EUS:
     pooled log loss on eus) and is not worse on rectal patients (point estimate).
8b/8c (VLM concept tagging, zero-shot VLM baseline) are added to this script once the Qwen3-VL weights are local;
their prompts and concept list are fixed in a separate docstring section before they are scored.

    python -m experiments.src.108_concepts concepts    # CPU, native-resolution frames from CADSEL_DATA_ROOT
    python -m experiments.src.108_concepts heads
Outputs: experiments/results/108_concepts/{wle_concepts,eus_concepts}.npz, grade_{scores,versus}.csv,
eus_losses.csv, params.csv, oof/
"""
from __future__ import annotations

import argparse
import importlib
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

# heavy imports (torch via the harness) happen inside the functions that need them, so pool workers stay small
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/results/108_concepts"
WLE_NAMES = ("depr_slope_L", "depr_curv_L", "red_slope_a", "red_curv_a", "shading_aniso", "coherence",
             "orient_entropy")
EUS_NAMES = ("margin_grad", "margin_contrast", "margin_irregularity", "glcm_homog")


def largest_box(yolo, W, H):
    out = []
    for _c, cx, cy, bw, bh in yolo:
        x1, x2 = int(max(0, (cx - bw / 2) * W)), int(min(W, (cx + bw / 2) * W))
        y1, y2 = int(max(0, (cy - bh / 2) * H)), int(min(H, (cy + bh / 2) * H))
        if x2 - x1 > 4 and y2 - y1 > 4:
            out.append((x1, y1, x2, y2))
    return max(out, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if out else None


def glcm_homog(q, levels=32):
    m = np.zeros((levels, levels))
    for a, b in ((q[:, :-1], q[:, 1:]), (q[:-1, :], q[1:, :])):
        m += np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels)
    m = m + m.T
    m /= max(m.sum(), 1)
    i, j = np.indices(m.shape)
    return float((m / (1 + np.abs(i - j))).sum())


def polar(shape, box, origin):
    x1, y1, x2, y2 = box
    ys, xs = np.indices(shape)
    ys, xs = ys + origin[1] + 0.5, xs + origin[0] + 0.5
    dx, dy = (xs - (x1 + x2) / 2) / ((x2 - x1) / 2), (ys - (y1 + y2) / 2) / ((y2 - y1) / 2)
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def profile(v, r, use):
    edges = np.linspace(0, 1, 6)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = use & (r >= a) & (r < b)
        if m.sum() >= 4:
            xs.append((a + b) / 2)
            ys.append(float(v[m].mean()))
    if len(xs) < 3:
        return np.nan, np.nan
    return float(np.polyfit(xs, ys, 1)[0]), float(np.polyfit(xs, ys, 2)[0])


def wle_frame(args):
    image, yolo = args
    bgr = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    box = largest_box(yolo, W, H)
    if box is None or box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return None
    x1, y1, x2, y2 = box
    crop = bgr[y1:y2, x1:x2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A = lab[..., 0] * 100 / 255, lab[..., 1] - 128
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    use = ~((hsv[..., 2] > 230) & (hsv[..., 1] < 40))
    r, th = polar(L.shape, box, (x1, y1))
    use = use & (r < 1)
    if use.sum() < 32:
        return None
    sL, cL = profile(L, r, use)
    sA, cA = profile(A, r, use)
    sector = ((th + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    secm = [L[use & (sector == k)].mean() for k in range(8) if (use & (sector == k)).sum() >= 4]
    aniso = float(np.std(secm) / (L[use].std() + 1e-6)) if len(secm) >= 4 else np.nan
    g = ndimage.gaussian_filter(L, 1.0)
    ix, iy = ndimage.sobel(g, 1), ndimage.sobel(g, 0)
    jxx, jyy, jxy = (ndimage.gaussian_filter(v, 4.0) for v in (ix * ix, iy * iy, ix * iy))
    tr, det = jxx + jyy, jxx * jyy - jxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    coh = ((l1 - l2) / (l1 + l2 + 1e-6)) ** 2
    mag, ang = np.hypot(ix, iy), np.mod(np.arctan2(iy, ix), np.pi)
    hist = np.bincount((ang[use] / np.pi * 18).astype(int).clip(0, 17), weights=mag[use], minlength=18)
    hist = hist / max(hist.sum(), 1e-9)
    ent = float(-(hist[hist > 0] * np.log(hist[hist > 0])).sum() / np.log(18))
    return np.array([sL, cL, sA, cA, aniso, float(coh[use].mean()), ent])


def eus_frame(args):
    image, yolo = args
    with Image.open(image) as im:
        g0 = np.asarray(im.convert("L"), dtype=np.float32)
    H, W = g0.shape
    box = largest_box(yolo, W, H)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = max(0, x1 - bw // 2), max(0, y1 - bh // 2), min(W, x2 + bw // 2), min(H, y2 + bh // 2)
    g = g0[Y1:Y2, X1:X2]
    r, th = polar(g.shape, box, (X1, Y1))
    gm = ndimage.gaussian_gradient_magnitude(g, 1.5)
    band = (r >= 0.85) & (r <= 1.15)
    inner, outer, disk = (r >= 0.6) & (r < 0.85), (r > 1.15) & (r <= 1.4), r <= 1.4
    if band.sum() < 16 or inner.sum() < 16 or outer.sum() < 16:
        return None
    mgrad = float(gm[band].mean() / (gm.mean() + 1e-6))
    contrast = float((g[inner].mean() - g[outer].mean()) / (g[disk].std() + 1e-6))
    sector = ((th + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    rb = ((r - 0.6) / 0.05).astype(int)
    edges = []
    for k in range(16):
        prof = [gm[(sector == k) & (rb == b)].mean() if ((sector == k) & (rb == b)).sum() >= 2 else np.nan
                for b in range(16)]
        if np.isfinite(prof).sum() >= 8:
            edges.append(0.6 + 0.05 * (np.nanargmax(prof) + 0.5))
    irr = float(np.std(edges)) if len(edges) >= 8 else np.nan
    # GLCM needs a 2-D block: the inner box (central 80% of the box) at native resolution
    cy0, cy1 = y1 - Y1 + int(0.1 * bh), y2 - Y1 - int(0.1 * bh)
    cx0, cx1 = x1 - X1 + int(0.1 * bw), x2 - X1 - int(0.1 * bw)
    block = np.clip(g[cy0:cy1, cx0:cx1].astype(int) * 32 // 256, 0, 31)
    homog = glcm_homog(block) if block.size >= 16 else float(np.nan)
    return np.array([mgrad, contrast, irr, homog])


def concepts():
    screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    from cadsel.data import read_yolo_label
    OUT.mkdir(parents=True, exist_ok=True)
    samples = sorted(screen.get_spec("cadsel").manifest(), key=lambda s: str(s.image))
    for mod, fn, names in (("WLE", wle_frame, WLE_NAMES), ("EUS", eus_frame, EUS_NAMES)):
        path = OUT / f"{mod.lower()}_concepts.npz"
        if path.exists():
            continue
        frames = [s for s in samples if s.modality == mod]
        jobs = [(str(s.image), read_yolo_label(s.label)) for s in frames]
        with ProcessPoolExecutor(max_workers=6) as pool:
            feats = list(pool.map(fn, jobs, chunksize=8))
        per, bad = defaultdict(list), 0
        for s, f in zip(frames, feats):
            if f is None:
                bad += 1
                continue
            per[s.patient_key].append(f)
        out = {k: np.nanmean(np.stack(v), 0) for k, v in per.items()}
        keys = sorted(out)
        np.savez(path, patient_key=np.array(keys), features=np.stack([out[k] for k in keys]), names=np.array(names),
                 frame_ok=np.array([f is not None for f in feats]))
        X = np.stack([out[k] for k in keys])
        print(f"{mod}: {len(frames)} frames, {bad} unusable, {len(keys)} patients; NaN share per concept "
              + " ".join(f"{n} {np.isnan(X[:, i]).mean():.3f}" for i, n in enumerate(names)), flush=True)


def load_block(mod):
    with np.load(OUT / f"{mod}_concepts.npz") as d:
        return {str(k): v for k, v in zip(d["patient_key"], d["features"])}


# ------------------------------------------------------------------------------------------ heads
def grade(wconc):
    """106's G2-vs-G1 harness with the WLE concept block."""
    screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    e54, e49, e44 = screen.e54, screen.e49, screen.e44
    e91 = importlib.import_module("experiments.src.91_cross_modal_alignment")
    e92 = importlib.import_module("experiments.src.92_size_grading")
    e93 = importlib.import_module("experiments.src.93_wle_handcrafted")
    e106 = importlib.import_module("experiments.src.106_size_surface_interaction")
    from sklearn.preprocessing import StandardScaler
    arms = ("hc_wle", "hc_wle_c", "c_only", "crl_only")
    contrasts = [("hc_wle_c", "hc_wle"), ("c_only", "crl_only")]
    surf = e93.patient_features()
    crl = [e93.NAMES.index("centre_rim_L"), e93.NAMES.index("centre_rim_a")]
    with np.load(e91.cache_file("gutcore_vitl14")) as d:
        wle = e91.patient_means(d["WLE_feats"][:, 0].astype(np.float64), d["WLE_patient"], d["WLE_image"])
    nanw = np.full(len(WLE_NAMES), np.nan)

    def design(arm, keys, wle_s, nf):
        blocks = []
        if arm in ("hc_wle", "hc_wle_c"):
            blocks += [np.stack([surf[k][e106.SURF] for k in keys]), np.array([[wle_s[k]] for k in keys])]
        if arm in ("hc_wle_c", "c_only"):
            blocks.append(np.stack([wconc.get(k, nanw) for k in keys]))
        if arm == "crl_only":
            blocks.append(np.stack([surf[k][crl] for k in keys]))
        X = np.concatenate(blocks, 1)
        X = np.where(np.isnan(X), np.nanmedian(X[:nf], 0), X)
        return StandardScaler().fit(X[:nf]).transform(X)

    for seed in e54.SEEDS:
        if all((OUT / "oof" / f"{a}__g2__s{seed}.npz").exists() for a in arms):
            continue
        preds, calls = {a: {} for a in arms}, {a: {} for a in arms}
        for fold, fit, select, test, labels, _ in screen.splits("subtype", seed):
            fit, select, test = ([k for k in part if labels[k] in (0, 1)] for part in (fit, select, test))
            yf, ys = (np.array([labels[k] for k in part]) for part in (fit, select))
            _, wle_s = e106.wle_logit(wle, fit, select, test, yf, ys, seed)
            keys, nf, ns = fit + select + test, len(fit), len(select)
            for arm in arms:
                X = design(arm, keys, wle_s, nf)
                C, m = e106.fit_select(X[:nf], yf, X[nf:nf + ns], ys, e106.C_GRID, seed)
                ps, pt = m.predict_proba(X[nf:nf + ns])[:, 1], m.predict_proba(X[nf + ns:])[:, 1]
                thr = np.quantile(ps[ys == 0], e106.SPEC)
                for k, p in zip(test, pt):
                    preds[arm][k], calls[arm][k] = (fold, labels[k], p), float(p > thr)
            print(f"grade s{seed} fold {fold} done", flush=True)
        for arm in arms:
            keys = sorted(preds[arm])
            path = OUT / "oof" / f"{arm}__g2__s{seed}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, patient_key=np.array(keys), fold=np.array([preds[arm][k][0] for k in keys]),
                     y=np.array([preds[arm][k][1] for k in keys]), p_g2=np.array([preds[arm][k][2] for k in keys]),
                     call=np.array([calls[arm][k] for k in keys]))
    # score: 106's metrics and bootstrap
    meta = e49.load_metadata()
    ens = {}
    for arm in arms:
        runs = [dict(np.load(OUT / "oof" / f"{arm}__g2__s{s}.npz")) for s in e54.SEEDS]
        ens[arm] = (runs[0]["patient_key"], runs[0]["y"], np.mean([r["p_g2"] for r in runs], 0),
                    np.mean([r["call"] for r in runs], 0))
    keys, y = ens[arms[0]][0], ens[arms[0]][1]
    size = np.array([meta[k]["size"] for k in keys])
    band, small = np.where(np.isnan(size), -1, (size >= 1).astype(int)), size < 1
    pops = {"net": np.ones(len(keys), bool), "net_rectal": np.array([meta[k]["location"] == "rectum" for k in keys])}
    scores, versus = [], []
    for pop, mask in pops.items():
        base = np.flatnonzero(mask)
        idx = base[e44.boot_indices(y[base], np.random.default_rng(0))]
        samples = {m: {} for m in e106.METRICS}
        for arm in arms:
            _, _, s, c = ens[arm]
            row = dict(population=pop, arm=arm, n=int(mask.sum()), n_g2=int(y[base].sum()),
                       g1_spec_all=float(1 - c[base][y[base] == 0].mean()))
            for m in e106.METRICS:
                row[m] = e106.metric(m, y, s, c, band, small, base)
                samples[m][arm] = np.array([e106.metric(m, y, s, c, band, small, r) for r in idx])
            scores.append(row)
        for m in e106.METRICS:
            panel = []
            for a, b in contrasts:
                d = samples[m][a] - samples[m][b]
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                sa = next(r[m] for r in scores if r["population"] == pop and r["arm"] == a)
                sb = next(r[m] for r in scores if r["population"] == pop and r["arm"] == b)
                panel.append(dict(population=pop, metric=m, arm=a, reference=b, score=sa, ref_score=sb,
                                  delta=sa - sb, lo=lo, hi=hi, p=p))
            for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
                versus.append(dict(r, p_holm=ph))
    e92.write(OUT / "grade_scores.csv", scores)
    e92.write(OUT / "grade_versus.csv", versus)
    for r in versus:
        print(f"  grade {r['population']:10s} {r['metric']:22s} {r['arm']:9s} - {r['reference']:9s} {r['score']:.3f} vs "
              f"{r['ref_score']:.3f} {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] Holm {r['p_holm']:.3f}", flush=True)


def eus_pool(econc):
    """101's calibrated WLE + EUS pool with the EUS concept block added to the echo features."""
    screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    e54, e49, e44 = screen.e54, screen.e49, screen.e44
    e92 = importlib.import_module("experiments.src.92_size_grading")
    e101 = importlib.import_module("experiments.src.101_eus_pooling_decision")
    meta = e49.load_metadata()
    wle, _, eus, echo = e101.load()
    nane = np.full(len(EUS_NAMES), np.nan)
    rows_out = []
    for task in ("binary", "subtype"):
        n = len(screen.patient_classes(task))
        for seed in e54.SEEDS:
            if all((OUT / "oof" / f"{a}__{task}__s{seed}.npz").exists() for a in ("pool_base", "pool_c")):
                continue
            rows = defaultdict(list)
            for fold, fit, select, test, labels, _ in screen.splits(task, seed):
                yf, ys = np.array([labels[k] for k in fit]), np.array([labels[k] for k in select])
                Xf, Xs, Xt = (np.stack([wle[k] for k in part]) for part in (fit, select, test))
                _, wfull, zf, _, _ = e101.choose_and_crossfit(Xf, yf, Xs, ys, n, seed, e101.log_prior(yf, n))
                zW = dict(zip(select + test, np.concatenate([wfull.z(Xs), wfull.z(Xt)])))
                zW.update(zip(fit, zf))
                ef, es, et = ([k for k in part if k in eus and k in echo] for part in (fit, select, test))
                yef, yes = (np.array([labels[k] for k in part]) for part in (ef, es))
                lpi = e101.log_prior(yef, n)
                ZW = [np.stack([zW[k] for k in part]) for part in (ef, es, et)]
                E = [np.stack([eus[k] for k in part]) for part in (ef, es, et)]
                for arm in ("pool_base", "pool_c"):
                    H = [np.stack([echo[k] if arm == "pool_base" else np.concatenate([echo[k], econc.get(k, nane)])
                                   for k in part]) for part in (ef, es, et)]
                    med = np.nanmedian(H[0], 0)
                    H = [np.where(np.isnan(h), med, h) for h in H]
                    _, efull, zef, _, _ = e101.choose_and_crossfit(E[0], yef, E[1], yes, n, seed, lpi, pca=e101.N_PCA,
                                                                  extra_f=H[0], extra_s=H[1])
                    ZE = [zef, efull.z(E[1], H[1]), efull.z(E[2], H[2])]
                    theta = {f: e101.fit_map(f, ZW[0], ZE[0], lpi, yef) for f in ("linear_w", "log_w")}
                    sel = {f: e101.nll(e101.arm_logp(f, theta[f], ZW[1], ZE[1], lpi), yes).mean() for f in theta}
                    form = min(sel, key=sel.get)
                    lp = e101.arm_logp(form, theta[form], ZW[2], ZE[2], lpi)
                    rows[arm].extend((k, fold, labels[k], True, np.exp(lp[i])) for i, k in enumerate(et))
                print(f"eus {task} s{seed} fold {fold} done", flush=True)
            for arm, data in rows.items():
                screen.save_oof(OUT, arm, task, seed, data)
        runs = {a: [screen.read_oof(OUT / "oof" / f"{a}__{task}__s{s}.npz") for s in e54.SEEDS]
                for a in ("pool_base", "pool_c")}
        keys, y = runs["pool_base"][0]["patient_key"], runs["pool_base"][0]["y"]
        loss = {a: e101.nll(np.mean([r["probs"] for r in rs], 0), y, is_log=False) for a, rs in runs.items()}
        for pop, mask in (("eus", np.ones(len(keys), bool)),
                          ("eus_rectal", np.array([meta[k]["location"] == "rectum" for k in keys]))):
            base = np.flatnonzero(mask)
            idx = base[e44.boot_indices(y[base], np.random.default_rng(0))]
            d = loss["pool_c"] - loss["pool_base"]
            bs = d[idx].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows_out.append(dict(task=task, population=pop, n=int(mask.sum()), pool_c=float(loss["pool_c"][base].mean()),
                                 pool_base=float(loss["pool_base"][base].mean()), delta=float(d[base].mean()),
                                 lo=lo, hi=hi, p=e101.boot_p(bs)))
    for pop in ("eus", "eus_rectal"):
        panel = [r for r in rows_out if r["population"] == pop]
        for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
            r["p_holm"] = ph
    e92.write(OUT / "eus_losses.csv", rows_out)
    for r in rows_out:
        print(f"  eus {r['task']:7s} {r['population']:10s} pool_c {r['pool_c']:.4f} vs pool_base {r['pool_base']:.4f} "
              f"{r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] Holm {r['p_holm']:.3f}", flush=True)


def heads():
    grade(load_block("wle"))
    eus_pool(load_block("eus"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("concepts", "heads"))
    a = p.parse_args()
    concepts() if a.step == "concepts" else heads()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
