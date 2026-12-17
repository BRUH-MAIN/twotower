"""Experiment 107: lesion-local GutCore tokens x input resolution (literature round 7, lead 7; Codex C1;
Claude session executor, 2026-12-10).

Question: is small-lesion grade signal present in frozen GutCore patch tokens but weak in the CLS embedding, and
do more source pixels help beyond a bigger token grid?

Inputs (every WLE frame, eval view only, same raw box and context extent = cadsel _lesion_crop: largest annotated
box + 10% per side, clipped to the frame; the full frame when a frame has no box):
  n336    native crop resized to 336 x 336 (= 59's cached eval view; checked: cosine >= 0.9999 to the cache)
  n504    native crop resized to 504 x 504 (36 x 36 tokens; GutCore uses RoPE with coordinates normalised per
          axis, so the grid changes and nothing is interpolated)
  du504   CONTROL: native crop resized to 336, then up to 504 (same 36 x 36 grid as n504, 336's pixels)
Per input and frame (final-norm tokens, bf16 autocast as 59/97): CLS; BOX = mean of patch tokens whose cell
intersects the lesion box; CENTRE / RIM = mean of box tokens whose cell centre is / is not inside the inner half
of the box (central 50% of its width and height). Native crop and box sizes in source pixels are recorded.
Patient feature = mean over frames.

Arms (image features -> standardised -> L2 logistic; C, and for local arms the variant, chosen on select):
  cls336, cls504, du_cls504                   CLS
  local336, local504, du_local504             variant on select: BOX, or [BOX ; CENTRE - RIM] (the fixed
                                              centre-versus-rim token summary)
  hc                                          93's 26 non-geometry hand-crafted WLE features alone (as 106)
  hc_<image arm>                              hc + that arm's cross-fitted image logit (106's size_free design)

TASK 1 [PRIMARY], G2 vs G1 among the 455 NETs, exactly 106's harness: 63's nested subtype folds restricted to
NETs (seeds 42/123/7), image logit C in 1e-4..1e-1 and combined-head C in 1e-3..10 on the select NETs by log loss;
fit-patient image logits cross-fitted (5 folds) for the combined heads; outer-test 3-seed mean P(G2); calls at
the select-fixed G1 specificity 0.90, averaged over seeds. Populations: net (455), net_lt1cm (recorded size
< 1 cm), net_centre1 (Centre-1 NETs), net_rectal; descriptive net_hipix (NETs whose median native box long
side is >= 504 px, where 504 can add real pixels). Paired G1/G2-stratified patient bootstrap (2000).
Metrics: within_band_auroc [PRIMARY], recall_lt1cm_at_spec90 [PRIMARY], auroc, ap (106's definitions).
Contrast families (Holm within each family x metric x population):
  PRIMARY    local336 - cls336            pooling at the native grid
             cls504 - du_cls504           extra pixels, CLS
             local504 - du_local504       extra pixels, local tokens
             hc_local504 - hc_du_local504 extra pixels add to the hand-crafted features
             hc_local336 - hc_cls336      pooling adds to the hand-crafted features
             hc_local336 - hc             local tokens add to the hand-crafted features
  SECONDARY  cls504 - cls336, local504 - local336, du_cls504 - cls336 (grid / upsampling effect alone),
             hc_cls336 - hc, hc_local504 - hc_local336
TASK 2 [SECONDARY], 5-class subtype on all 641 (63's subtype folds), image arms only: 98's head (class-balanced
logistic, C on select), local variant on select balanced accuracy; screen.compare (bal acc, per-class recall;
populations all / eus / rectum), contrasts = the image-only contrasts above (one Holm family per metric).

GATE (fixed before scoring):
  pooling is the fix   local336 - cls336 > 0 with Holm p < 0.05 in a primary metric on net, while the
                       resolution contrasts stay flat (no Holm-significant gain).
  resolution gain      cls504 - du_cls504 or local504 - du_local504 > 0 with Holm p < 0.05 in a primary metric on
                       net, AND hc_local504 - hc_du_local504 > 0 (point estimate, within_band_auroc) on BOTH
                       net_lt1cm and net_centre1. A gain only in net_hipix narrows the claim to large lesions.
  Anything else: neither supported. More G2 calls at lower G1 specificity are not a win (specificity is
  reported beside recall).

    python -m experiments.src.107_local_tokens_resolution check     # model + grid checks, 8 frames
    python -m experiments.src.107_local_tokens_resolution extract   # GPU, ~15-25 min, cache in external_data/
    python -m experiments.src.107_local_tokens_resolution heads     # CPU heads + report
Outputs: experiments/results/107_local_tokens_resolution/{grade_scores,grade_versus,grade_params,pixels}.csv,
subtype/{scores,versus}.csv, oof/; token pools cached in git-ignored external_data/107_local_tokens/.
"""
from __future__ import annotations

import argparse
import importlib
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
e92 = importlib.import_module("experiments.src.92_size_grading")
e93 = importlib.import_module("experiments.src.93_wle_handcrafted")
e98 = importlib.import_module("experiments.src.98_same_lesion_projector")
e106 = importlib.import_module("experiments.src.106_size_surface_interaction")
from cadsel.joint_fusion_data import _boxes_for, _lesion_crop  # noqa: E402

OUT = screen.PROJECT_ROOT / "experiments/results/107_local_tokens_resolution"
CACHE = screen.PROJECT_ROOT / "external_data/107_local_tokens"
INPUTS = {"n336": 336, "n504": 504, "du504": 504}
POOLS = ("cls", "box", "centre", "rim")
IMG = {"cls336": ("n336", "cls"), "local336": ("n336", "local"), "cls504": ("n504", "cls"),
       "local504": ("n504", "local"), "du_cls504": ("du504", "cls"), "du_local504": ("du504", "local")}
ARMS = tuple(IMG) + ("hc",) + tuple(f"hc_{a}" for a in IMG)
PRIMARY = [("local336", "cls336"), ("cls504", "du_cls504"), ("local504", "du_local504"),
           ("hc_local504", "hc_du_local504"), ("hc_local336", "hc_cls336"), ("hc_local336", "hc")]
SECONDARY = [("cls504", "cls336"), ("local504", "local336"), ("du_cls504", "cls336"), ("hc_cls336", "hc"),
             ("hc_local504", "hc_local336")]
IMG_CONTRASTS = [c for c in PRIMARY + SECONDARY if c[0] in IMG and c[1] in IMG]


# ------------------------------------------------------------------------------------------ extraction
def frames_in_cache_order():
    """WLE samples in 59's cache order (the order every GutCore feature file uses)."""
    base = np.load(e59.cache_path("gutcore"))
    samples = screen.get_spec("cadsel").manifest()
    by_key = {(s.patient_key, str(s.image).replace(chr(92), "/").rsplit("/", 1)[-1]): s
              for s in samples if s.modality == "WLE"}
    keys = list(zip(base["WLE_patient"].tolist(), base["WLE_image"].tolist()))
    assert len(set(keys)) == len(keys) == len(by_key) and set(keys) == set(by_key), "frames differ from 59's cache"
    return [by_key[k] for k in keys], base["WLE_patient"].astype(str), base["WLE_feats"][:, 0].astype(np.float32)


class Views(Dataset):
    def __init__(self, samples):
        self.samples = samples
        self.r336, self.r504 = T.Resize((336, 336)), T.Resize((504, 504))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        with Image.open(s.image) as im0:
            im = im0.convert("RGB")
        W, H = im.size
        boxes = _boxes_for(s, W, H)
        if boxes:
            bx1, by1, bx2, by2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            px, py = int(0.1 * (bx2 - bx1)), int(0.1 * (by2 - by1))
            c1, d1, c2, d2 = max(0, bx1 - px), max(0, by1 - py), min(W, bx2 + px), min(H, by2 + py)
        else:
            bx1, by1, bx2, by2 = c1, d1, c2, d2 = 0, 0, W, H
        crop = _lesion_crop(im, s, 0.1)
        assert crop.size == (c2 - c1, d2 - d1)
        cw, ch = crop.size
        v336 = self.r336(crop)
        views = [v336, self.r504(crop), self.r504(v336)]
        x = [torch.from_numpy(np.asarray(v, dtype=np.uint8).transpose(2, 0, 1).copy()) for v in views]
        box = torch.tensor([(bx1 - c1) / cw, (by1 - d1) / ch, (bx2 - c1) / cw, (by2 - d1) / ch], dtype=torch.float32)
        native = torch.tensor([cw, ch, bx2 - bx1, by2 - by1], dtype=torch.float32)
        return x[0], x[1], x[2], box, native


def pools(model, x, box, size):
    """CLS, BOX, CENTRE, RIM token means and the BOX / CENTRE / RIM token counts for one input size."""
    out = model.forward_features(x)
    cls, tok = out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()
    g = size // 14
    assert tok.shape[1] == g * g, (tok.shape, g)
    edges = torch.arange(g + 1, device=x.device, dtype=torch.float32) / g
    lo, hi, ctr = edges[:-1], edges[1:], (edges[:-1] + edges[1:]) / 2
    x1, y1, x2, y2 = (box[:, i:i + 1] for i in range(4))
    w, h = x2 - x1, y2 - y1
    ix, iy = (hi > x1) & (lo < x2), (hi > y1) & (lo < y2)                    # (B, g) cells overlapping the box
    cx = (ctr >= x1 + 0.25 * w) & (ctr <= x2 - 0.25 * w)
    cy = (ctr >= y1 + 0.25 * h) & (ctr <= y2 - 0.25 * h)
    inter = (iy[:, :, None] & ix[:, None, :]).flatten(1)                     # row-major (y, x), as the tokens
    centre = (cy[:, :, None] & cx[:, None, :]).flatten(1) & inter
    rim = inter & ~centre
    means = []
    for m in (inter, centre, rim):
        m = m.float()
        means.append((m[:, :, None] * tok).sum(1) / m.sum(1, keepdim=True).clamp(min=1))
    counts = torch.stack([inter.sum(1), centre.sum(1), rim.sum(1)], 1)
    return [cls] + means, counts


def load_model(device):
    t = e59.TOWERS["gutcore"]
    model = t["build"](Path(os.environ[t["env"]])).to(device).eval()
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in t["norm"])
    return model, mean, std


@torch.no_grad()
def check(n=8):
    device = torch.device("cuda")
    model, mean, std = load_model(device)
    frames, _, cached = frames_in_cache_order()
    x336, x504, xdu, box, native = next(iter(DataLoader(Views(frames[:n]), batch_size=n)))
    norm = lambda x: (x.to(device).float() / 255 - mean) / std  # noqa: E731
    with torch.autocast("cuda", dtype=torch.bfloat16):
        full = model(norm(x336)).float()
        (cls, b, c, r), cnt = pools(model, norm(x336), box.to(device), 336)
        (cls5, b5, c5, r5), cnt5 = pools(model, norm(x504), box.to(device), 504)
    ref = torch.from_numpy(cached[:n]).to(device)
    cos = torch.nn.functional.cosine_similarity(cls, ref).min().item()
    print(f"336: model() vs forward_features CLS max |d| {(full - cls).abs().max().item():.2e}; "
          f"CLS vs 59 cache min cosine {cos:.6f}", flush=True)
    print(f"336 token counts box/centre/rim per frame: {cnt.tolist()}", flush=True)
    print(f"504 token counts box/centre/rim per frame: {cnt5.tolist()}", flush=True)
    print(f"cosine CLS 336 vs 504: {torch.nn.functional.cosine_similarity(cls, cls5).tolist()}", flush=True)
    print(f"cosine BOX 336 vs 504: {torch.nn.functional.cosine_similarity(b, b5).tolist()}", flush=True)
    print(f"native crop w,h / box w,h: {native.tolist()}", flush=True)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    assert cos > 0.9999 and (cnt[:, 1] > 0).all() and (cnt[:, 2] > 0).all()


@torch.no_grad()
def extract(batch=8):
    path = CACHE / "pools.npz"
    if path.exists():
        return
    device = torch.device("cuda")
    model, mean, std = load_model(device)
    frames, patients, cached = frames_in_cache_order()
    store = {f"{i}_{p}": [] for i in INPUTS for p in POOLS}
    counts, natives, boxes = [], [], []
    t0 = time.time()
    for bi, (x336, x504, xdu, box, native) in enumerate(DataLoader(Views(frames), batch_size=batch, num_workers=0)):
        box = box.to(device)
        cnt_row = []
        for name, x in (("n336", x336), ("n504", x504), ("du504", xdu)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats, cnt = pools(model, (x.to(device).float() / 255 - mean) / std, box, INPUTS[name])
            for p, f in zip(POOLS, feats):
                store[f"{name}_{p}"].append(f.cpu().numpy().astype(np.float16))
            cnt_row.append(cnt.cpu().numpy())
        counts.append(np.concatenate(cnt_row, 1))
        natives.append(native.numpy())
        boxes.append(box.cpu().numpy())
        if bi % 50 == 0:
            print(f"batch {bi} ({(bi + 1) * batch} frames) {time.time() - t0:.0f}s", flush=True)
    arrays = {k: np.concatenate(v) for k, v in store.items()}
    cos = (arrays["n336_cls"].astype(np.float32) * cached).sum(1) / (
        np.linalg.norm(arrays["n336_cls"].astype(np.float32), axis=1) * np.linalg.norm(cached, axis=1))
    print(f"n336 CLS vs 59 cache: mean cosine {cos.mean():.6f}, min {cos.min():.6f}", flush=True)
    assert cos.min() > 0.999
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, patient=patients, counts=np.concatenate(counts), native=np.concatenate(natives),
             box=np.concatenate(boxes), **arrays)
    print(f"saved {path} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------ features
def patient_features():
    """arm -> variant -> patient -> mean frame feature; plus per-patient median native box long side."""
    with np.load(CACHE / "pools.npz") as d:
        arr = {k: d[k].astype(np.float64) for k in d.files if k not in ("patient",)}
        patients = d["patient"].astype(str)
    by = defaultdict(list)
    for i, p in enumerate(patients):
        by[p].append(i)
    out = {}
    for arm, (inp, kind) in IMG.items():
        if kind == "cls":
            variants = {"cls": arr[f"{inp}_cls"]}
        else:
            variants = {"box": arr[f"{inp}_box"],
                        "box_cr": np.concatenate([arr[f"{inp}_box"], arr[f"{inp}_centre"] - arr[f"{inp}_rim"]], 1)}
        out[arm] = {v: {p: f[idx].mean(0) for p, idx in by.items()} for v, f in variants.items()}
    long_side = {p: float(np.median(arr["native"][idx, 2:].max(1))) for p, idx in by.items()}
    return out, long_side, arr, patients


def image_logit(variants, fit, select, test, yf, ys, seed):
    """106's frozen-feature grade logit, with the variant chosen on select as well as C."""
    best = None
    for v, feats in variants.items():
        Xf, Xs = (np.stack([feats[k] for k in part]) for part in (fit, select))
        sc = StandardScaler().fit(Xf)
        C, m = e106.fit_select(sc.transform(Xf), yf, sc.transform(Xs), ys, e106.C_WLE, seed)
        loss = e106.logloss(ys, m.predict_proba(sc.transform(Xs))[:, 1])
        if best is None or loss < best[0] - 1e-12:
            best = (loss, v, C, m, sc)
    _, v, C, m, sc = best
    feats = variants[v]
    Xf, Xs, Xt = (np.stack([feats[k] for k in part]) for part in (fit, select, test))
    logit = dict(zip(select + test, m.decision_function(sc.transform(np.concatenate([Xs, Xt])))))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xf, yf):
        s2 = StandardScaler().fit(Xf[tr])
        m2 = e106.logistic(C, seed).fit(s2.transform(Xf[tr]), yf[tr])
        logit.update(zip([fit[i] for i in te], m2.decision_function(s2.transform(Xf[te]))))
    return v, C, logit


def hc_design(keys, surf, logit, fit_n):
    blocks = [np.stack([surf[k][e106.SURF] for k in keys])]
    if logit is not None:
        blocks.append(np.array([[logit[k]] for k in keys]))
    X = np.concatenate(blocks, 1)
    med = np.nanmedian(X[:fit_n], axis=0)
    X = np.where(np.isnan(X), med, X)
    return StandardScaler().fit(X[:fit_n]).transform(X)


def grade_run(seed, feats, surf):
    preds = {a: {} for a in ARMS}
    calls = {a: {} for a in ARMS}
    params = []
    for fold, fit, select, test, labels, _ in screen.splits("subtype", seed):
        fit, select, test = ([k for k in part if labels[k] in (0, 1)] for part in (fit, select, test))
        yf, ys = (np.array([labels[k] for k in part]) for part in (fit, select))
        keys, nf, ns = fit + select + test, len(fit), len(select)
        row = dict(seed=seed, fold=fold, n_fit=nf, n_fit_g2=int(yf.sum()), n_select_g2=int(ys.sum()), n_test=len(test))
        scored = {}
        logits = {}
        for arm in IMG:
            v, C, logit = image_logit(feats[arm], fit, select, test, yf, ys, seed)
            logits[arm] = logit
            row[f"variant_{arm}"], row[f"C_{arm}"] = v, C
            z = np.array([logit[k] for k in select + test])
            scored[arm] = 1 / (1 + np.exp(-z))
        for arm in ("hc",) + tuple(f"hc_{a}" for a in IMG):
            X = hc_design(keys, surf, None if arm == "hc" else logits[arm[3:]], nf)
            C, m = e106.fit_select(X[:nf], yf, X[nf:nf + ns], ys, e106.C_GRID, seed)
            scored[arm] = m.predict_proba(X[nf:])[:, 1]
            row[f"C_{arm}"] = C
        for arm, p in scored.items():
            ps, pt = p[:ns], p[ns:]
            thr = np.quantile(ps[ys == 0], e106.SPEC)
            for k, q in zip(test, pt):
                preds[arm][k] = (fold, labels[k], q)
                calls[arm][k] = float(q > thr)
        params.append(row)
        print(f"grade s{seed} fold {fold}: " + " ".join(f"{a}={row[f'variant_{a}']}/{row[f'C_{a}']}"
                                                         for a in IMG if IMG[a][1] == "local"), flush=True)
    for arm in ARMS:
        keys = sorted(preds[arm])
        path = OUT / "oof" / f"{arm}__g2__s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, patient_key=np.array(keys), fold=np.array([preds[arm][k][0] for k in keys]),
                 y=np.array([preds[arm][k][1] for k in keys]), p_g2=np.array([preds[arm][k][2] for k in keys]),
                 call=np.array([calls[arm][k] for k in keys]))
    return params


def grade_report(long_side):
    meta = e49.load_metadata()
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    ens = {}
    for arm in ARMS:
        runs = []
        for s in e54.SEEDS:
            with np.load(OUT / "oof" / f"{arm}__g2__s{s}.npz") as d:
                runs.append({k: d[k] for k in d.files})
        for r in runs:
            assert np.array_equal(r["patient_key"], runs[0]["patient_key"]) and np.array_equal(r["y"], runs[0]["y"])
        ens[arm] = (runs[0]["patient_key"], runs[0]["y"], np.mean([r["p_g2"] for r in runs], 0),
                    np.mean([r["call"] for r in runs], 0))
    keys, y = ens[ARMS[0]][0], ens[ARMS[0]][1]
    for arm in ARMS:
        assert np.array_equal(ens[arm][0], keys)
    size = np.array([meta[k]["size"] for k in keys])
    band = np.where(np.isnan(size), -1, (size >= 1).astype(int))
    small = size < 1
    pops = {"net": np.ones(len(keys), bool),
            "net_lt1cm": small,
            "net_centre1": np.array([centre[k] == "Center-1" for k in keys]),
            "net_rectal": np.array([meta[k]["location"] == "rectum" for k in keys]),
            "net_hipix": np.array([long_side[k] >= 504 for k in keys])}
    scores, versus = [], []
    for pop, mask in pops.items():
        base = np.flatnonzero(mask)
        yp = y[base]
        idx = base[e44.boot_indices(yp, np.random.default_rng(0))]
        samples = {m: {} for m in e106.METRICS}
        for arm in ARMS:
            _, _, s, c = ens[arm]
            row = dict(population=pop, arm=arm, n=int(mask.sum()), n_g2=int(yp.sum()),
                       n_g2_lt1cm=int((small[base] & (yp == 1)).sum()),
                       g1_spec_lt1cm=float(1 - c[base][small[base] & (yp == 0)].mean()),
                       g1_spec_all=float(1 - c[base][yp == 0].mean()))
            for m in e106.METRICS:
                row[m] = e106.metric(m, y, s, c, band, small, base)
                samples[m][arm] = np.array([e106.metric(m, y, s, c, band, small, r) for r in idx])
                row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(samples[m][arm], [2.5, 97.5])
            scores.append(row)
        for m in e106.METRICS:
            for family, contrasts in (("primary", PRIMARY), ("secondary", SECONDARY)):
                panel = []
                for a, b in contrasts:
                    d = samples[m][a] - samples[m][b]
                    d = d[np.isfinite(d)]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                    sa = next(r[m] for r in scores if r["population"] == pop and r["arm"] == a)
                    sb = next(r[m] for r in scores if r["population"] == pop and r["arm"] == b)
                    panel.append(dict(population=pop, metric=m, family=family, arm=a, reference=b, n=int(mask.sum()),
                                      score=sa, ref_score=sb, delta=sa - sb, lo=lo, hi=hi, p=p))
                for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
                    versus.append(dict(r, p_holm=ph))
    e92.write(OUT / "grade_scores.csv", scores)
    e92.write(OUT / "grade_versus.csv", versus)
    print("\ngrade scores (3-seed ensembles)")
    for r in scores:
        print(f"  {r['population']:11s} {r['arm']:15s} wbAUROC {r['within_band_auroc']:.3f} "
              f"[{r['within_band_auroc_lo']:.3f}, {r['within_band_auroc_hi']:.3f}] AUROC {r['auroc']:.3f} "
              f"AP {r['ap']:.3f} G2rec<1cm {r['recall_lt1cm_at_spec90']:.3f} G1spec {r['g1_spec_all']:.3f} (n {r['n']}, G2 {r['n_g2']})")
    print("\ngrade versus (Holm per family x population x metric)")
    for r in versus:
        if r["metric"] in ("within_band_auroc", "recall_lt1cm_at_spec90", "auroc"):
            print(f"  {r['family']:9s} {r['population']:11s} {r['metric']:22s} {r['arm']:15s} - {r['reference']:15s} "
                  f"{r['score']:.3f} vs {r['ref_score']:.3f} {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                  f"Holm {r['p_holm']:.3f}")


def subtype_run(seed, feats):
    rows = {a: [] for a in IMG}
    choice = []
    n = len(screen.patient_classes("subtype"))
    for fold, fit, select, test, labels, paired in screen.splits("subtype", seed):
        for arm in IMG:
            best = None
            for v, P in feats[arm].items():
                sel, p = e98.head(P, fit, select, test, labels, n, seed)
                if best is None or sel > best[0] + 1e-12:
                    best = (sel, v, p)
            rows[arm].extend(zip(test, [fold] * len(test), [labels[k] for k in test], [k in paired for k in test],
                                 best[2]))
            choice.append(dict(seed=seed, fold=fold, arm=arm, variant=best[1], select_bal=best[0]))
        print(f"subtype s{seed} fold {fold}: " + " ".join(f"{c['arm']}={c['variant']}/{c['select_bal']:.3f}"
                                                          for c in choice if c["fold"] == fold), flush=True)
    for arm, data in rows.items():
        screen.save_oof(OUT, arm, "subtype", seed, data)
    return choice


def pixels_table(arr, patients, long_side):
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    meta = e49.load_metadata()
    out = []
    groups = defaultdict(list)
    for i, p in enumerate(patients):
        groups[centre[p]].append(i)
        groups["all"].append(i)
    for g, idx in sorted(groups.items()):
        ls = arr["native"][idx, 2:].max(1)
        pats = {patients[i] for i in idx}
        out.append(dict(group=g, frames=len(idx), patients=len(pats),
                        median_box_long_side_px=float(np.median(ls)), p10=float(np.percentile(ls, 10)),
                        p90=float(np.percentile(ls, 90)), frames_ge336=float((ls >= 336).mean()),
                        frames_ge504=float((ls >= 504).mean()),
                        patients_hipix=sum(long_side[p] >= 504 for p in pats),
                        median_box_tokens_336=float(np.median(arr["counts"][idx, 0])),
                        median_box_tokens_504=float(np.median(arr["counts"][idx, 3]))))
    lt1 = [i for i, p in enumerate(patients) if meta[p]["size"] < 1]
    ls = arr["native"][lt1, 2:].max(1)
    out.append(dict(group="size_lt1cm", frames=len(lt1), patients=len({patients[i] for i in lt1}),
                    median_box_long_side_px=float(np.median(ls)), p10=float(np.percentile(ls, 10)),
                    p90=float(np.percentile(ls, 90)), frames_ge336=float((ls >= 336).mean()),
                    frames_ge504=float((ls >= 504).mean()),
                    patients_hipix=sum(long_side[p] >= 504 for p in {patients[i] for i in lt1}),
                    median_box_tokens_336=float(np.median(arr["counts"][lt1, 0])),
                    median_box_tokens_504=float(np.median(arr["counts"][lt1, 3]))))
    e92.write(OUT / "pixels.csv", out)
    for r in out:
        print(r, flush=True)


def heads():
    feats, long_side, arr, patients = patient_features()
    OUT.mkdir(parents=True, exist_ok=True)
    pixels_table(arr, patients, long_side)
    surf = e93.patient_features()
    params, choices = [], []
    for seed in e54.SEEDS:
        params += grade_run(seed, feats, surf)
    e92.write(OUT / "grade_params.csv", params)
    grade_report(long_side)
    for seed in e54.SEEDS:
        choices += subtype_run(seed, feats)
    e92.write(OUT / "subtype_choices.csv", choices)
    sources = {a: (lambda s, a=a: screen.read_oof(OUT / "oof" / f"{a}__subtype__s{s}.npz")) for a in IMG}
    screen.compare(OUT / "subtype", "subtype", sources, IMG_CONTRASTS,
                   recall_classes=screen.patient_classes("subtype"))
    import csv
    with (OUT / "subtype" / "scores.csv").open() as fh:
        for r in csv.DictReader(fh):
            print(f"subtype {r['population']:7s} {r['condition']:12s} bal {float(r['bal']):.3f} "
                  f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}]")
    with (OUT / "subtype" / "versus.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["metric"] == "bal":
                print(f"subtype {r['population']:7s} {r['method']:12s} - {r['reference']:12s} "
                      f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("check", "extract", "heads"))
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    if a.step == "check":
        check()
    elif a.step == "extract":
        extract(a.batch)
    else:
        heads()


if __name__ == "__main__":
    main()
