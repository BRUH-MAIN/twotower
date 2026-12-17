"""Experiment 109: does counterfactual-context training make a WLE head rely less on the context around the lesion?
(literature round 7, lead 9; Codex D1, agy 3; Claude session executor, 2026-12-10).

Views (every WLE frame, frozen GutCore ViT-L/14 at 336 px, bf16 as 59/97). The canvas is a CONTEXT crop: the largest
annotated box + 50% of its size per side, clipped to the frame, resized to 336 x 336. The KEPT region L is the
usual lesion crop (box + 10% per side = "lesion + thin rim"); everything outside L is context. Composites keep L
from the patient's own canvas and feather it over 8 px into the other source (alpha 1 inside L):
  real      the patient's context canvas
  swap_sc   context from a SAME-CLASS donor frame of a DIFFERENT centre (targets centre appearance)
  swap_oc   context from an OPPOSITE-CLASS donor frame of the SAME centre where one exists (class context)
  same_pt   context from another frame of the same patient (no foreign context; missing for 57 one-frame patients)
  sham      the patient's own context mirrored left-right (seam without foreign content: seam control)
  removed   L filled with the mean colour of the patient's context (lesion removal)
Donors: fixed rule, computed once and independent of folds: same location group (rectal / non-rectal) where a
candidate exists, then the nearest frame on canvas geometry (L's normalised box in its own canvas). Per view and
frame: CLS, the mean of patch tokens whose cell intersects L (IN), the mean of the others (OUT), and the counts.

Task: NET vs non-NET, 63's nested binary folds (seeds 42/123/7); patient feature = mean over frames; features
standardised on the fit patients' real views; class-balanced L2 logistic heads fitted by L-BFGS (mean weighted BCE
+ |w|^2 / (2 C n)); C in {0.001, 0.01, 0.1, 1} on select real-view balanced log loss. Arms:
  base      CLS of real views
  aug       base + fit patients' swap_sc and swap_oc patient means as extra rows (fit donors only)
  cons      base + lam * mean_p (w . (f_real - f_swap))^2 over fit patients, swap_sc and swap_oc, fit donors only
  base_tok  all-token mean of real views (= (n_in IN + n_out OUT) / n)
  tokpen    base_tok + lam * Var_p(w . OUT_p) over fit patients (penalise the response to tokens outside L)
  crop      reference: 59's cached lesion-crop CLS (the project's usual WLE input), clean metrics only
lam in {0.1, 1, 10, 100}: the LARGEST lam whose select real-view balanced log loss is within 0.01 of the same
arm's lam = 0 loss (C re-chosen per lam); if none qualifies, the smallest.
Every swap used in training has a fit donor (a frame of a fit patient); select and test views use the fixed rule.

Metrics on outer-test patients (3-seed mean logits per view; logit = log P(non-NET) / P(NET)), per population:
  ctx_sc / ctx_oc / same_pt / sham   mean |logit(view) - logit(real)| / SD(real logits in the population)
  lesion                             the same for the removed view (lesion sensitivity; should stay high)
  flip_sc                            share of patients whose call (logit > 0) changes under swap_sc
  auroc, bal                         clean real-view performance
Populations: rectum [PRIMARY], all, non_c1 (Centres 2-6, the held-out-centre proxy). Class-stratified paired
patient bootstrap (2000).
PRIMARY panel (rectum; one Holm family): {cons - base, aug - base, tokpen - base_tok} x {ctx_sc, lesion, auroc}.
GATE (fixed before scoring): an arm passes if, on rectal patients, ctx_sc is lower with Holm p < 0.05 AND lesion is
not lower by more than 10% of its reference (point estimate) AND AUROC is not lower by more than 0.02 (point).
VALIDITY: the base's ctx_sc must exceed its sham shift (bootstrap 95% CI of ctx_sc - sham above 0 on rectal
patients); otherwise the swap measures seams, and the lead is falsified as run. An arm whose sham shift falls as
much as its ctx_sc, or whose gain is only flatter scores, does not pass (both are standardised by the arm's SD).

    python -m experiments.src.109_context_counterfactual extract   # laptop GPU, ~30-40 min, cache in external_data/
    python -m experiments.src.109_context_counterfactual heads     # CPU
Outputs: experiments/results/109_context_counterfactual/{scores,versus,params,donors}.csv, oof/.
"""
from __future__ import annotations

import argparse
import importlib
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e92 = importlib.import_module("experiments.src.92_size_grading")
e107 = importlib.import_module("experiments.src.107_local_tokens_resolution")
from cadsel.joint_fusion_data import _boxes_for  # noqa: E402

OUT = screen.PROJECT_ROOT / "experiments/results/109_context_counterfactual"
CACHE = screen.PROJECT_ROOT / "external_data/109_context_cf"
SIZE, FEATHER, PAD_CTX, PAD_L = 336, 8.0, 0.5, 0.1
VIEWS = ("real", "swap_sc", "swap_oc", "same_pt", "sham", "removed")
ARMS = ("base", "aug", "cons", "base_tok", "tokpen", "crop")
C_GRID = (0.001, 0.01, 0.1, 1.0)
LAMS = (0.1, 1.0, 10.0, 100.0)
PRIMARY = [("cons", "base"), ("aug", "base"), ("tokpen", "base_tok")]
PRIMARY_METRICS = ("ctx_sc", "lesion", "auroc")
METRICS = ("ctx_sc", "ctx_oc", "same_pt", "sham", "lesion", "flip_sc", "auroc", "bal")


# ------------------------------------------------------------------------------------------ geometry + donors
def geometry(frames):
    """Per frame: context crop, L box in source pixels, and L's normalised box in its canvas."""
    rows = []
    for s in frames:
        with Image.open(s.image) as im:
            W, H = im.size
        bx1, by1, bx2, by2 = max(_boxes_for(s, W, H), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        bw, bh = bx2 - bx1, by2 - by1
        c = (max(0, bx1 - int(PAD_CTX * bw)), max(0, by1 - int(PAD_CTX * bh)),
             min(W, bx2 + int(PAD_CTX * bw)), min(H, by2 + int(PAD_CTX * bh)))
        L = (max(0, bx1 - int(PAD_L * bw)), max(0, by1 - int(PAD_L * bh)),
             min(W, bx2 + int(PAD_L * bw)), min(H, by2 + int(PAD_L * bh)))
        cw, ch = c[2] - c[0], c[3] - c[1]
        g = ((L[0] - c[0]) / cw, (L[1] - c[1]) / ch, (L[2] - c[0]) / cw, (L[3] - c[1]) / ch)
        rows.append((c, g))
    return rows


def donors(frames, geo):
    """Fixed donor rule: frame index per view (or -1), independent of folds."""
    meta = e49.load_metadata()
    g = np.array([r[1] for r in geo])
    cls = np.array([0 if s.subtype.startswith("NET") else 1 for s in frames])
    cen = np.array([s.center for s in frames])
    pat = np.array([s.patient_key for s in frames])
    rect = np.array([meta[p]["location"] == "rectum" for p in pat])
    out = {v: np.full(len(frames), -1) for v in ("swap_sc", "swap_oc", "same_pt")}

    def nearest(i, cand):
        cand = np.flatnonzero(cand)
        if len(cand) == 0:
            return -1
        d = np.linalg.norm(g[cand] - g[i], axis=1)
        return int(cand[np.lexsort((cand, d))[0]])

    for i in range(len(frames)):
        other = pat != pat[i]
        loc = rect == rect[i]
        sc = other & (cls == cls[i]) & (cen != cen[i])
        out["swap_sc"][i] = nearest(i, sc & loc) if (sc & loc).any() else nearest(i, sc)
        oc = other & (cls != cls[i])
        for cand in (oc & loc & (cen == cen[i]), oc & (cen == cen[i]), oc & loc, oc):
            if cand.any():
                out["swap_oc"][i] = nearest(i, cand)
                break
        out["same_pt"][i] = nearest(i, (pat == pat[i]) & (np.arange(len(frames)) != i))
    return out


# ------------------------------------------------------------------------------------------ views
def canvas(path, c):
    with Image.open(path) as im0:
        im = im0.convert("RGB")
    return np.asarray(im.crop(c).resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32)


def alpha_for(g):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    x1, y1, x2, y2 = (v * SIZE for v in g)
    dx = np.maximum(np.maximum(x1 - xx, 0), xx - x2)
    dy = np.maximum(np.maximum(y1 - yy, 0), yy - y2)
    return np.clip(1 - np.hypot(dx, dy) / FEATHER, 0, 1)[:, :, None]


class Views(Dataset):
    def __init__(self, frames, geo, don):
        self.frames, self.geo, self.don = frames, geo, don

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        c, g = self.geo[i]
        real = canvas(self.frames[i].image, c)
        a = alpha_for(g)
        ctx_mean = real[a[:, :, 0] == 0].mean(0) if (a == 0).any() else real.reshape(-1, 3).mean(0)
        views, valid = [real], []
        for v in ("swap_sc", "swap_oc", "same_pt"):
            j = self.don[v][i]
            if j < 0:
                views.append(real)
                valid.append(False)
                continue
            views.append(a * real + (1 - a) * canvas(self.frames[j].image, self.geo[j][0]))
            valid.append(True)
        views.append(a * real + (1 - a) * real[:, ::-1])
        views.append(a * ctx_mean + (1 - a) * real)
        x = np.stack([np.clip(np.rint(v), 0, 255).astype(np.uint8).transpose(2, 0, 1) for v in views])
        return torch.from_numpy(x), torch.tensor(g, dtype=torch.float32), torch.tensor(valid)


def in_out(model, x, g):
    """CLS, mean of patch tokens whose cell intersects L (IN), mean of the others (OUT), IN count."""
    out = model.forward_features(x)
    cls, tok = out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()
    n = SIZE // 14
    assert tok.shape[1] == n * n
    edges = torch.arange(n + 1, device=x.device, dtype=torch.float32) / n
    lo, hi = edges[:-1], edges[1:]
    x1, y1, x2, y2 = (g[:, i:i + 1] for i in range(4))
    inside = (((hi > y1) & (lo < y2))[:, :, None] & ((hi > x1) & (lo < x2))[:, None, :]).flatten(1).float()
    n_in = inside.sum(1, keepdim=True)
    s_in = (inside[:, :, None] * tok).sum(1)
    return cls, s_in / n_in.clamp(min=1), (tok.sum(1) - s_in) / (n * n - n_in).clamp(min=1), n_in[:, 0]


@torch.no_grad()
def extract(batch=4):
    path = CACHE / "views.npz"
    if path.exists():
        return
    frames, patients, _ = e107.frames_in_cache_order()
    t0 = time.time()
    geo = geometry(frames)
    don = donors(frames, geo)
    print(f"geometry + donors {time.time() - t0:.0f}s; missing: " +
          ", ".join(f"{v} {(d < 0).sum()}" for v, d in don.items()), flush=True)
    device = torch.device("cuda")
    model, mean, std = e107.load_model(device)
    feats = {f"{v}_{k}": [] for v in VIEWS for k in ("cls", "in", "out")}
    counts, valids = [], []
    loader = DataLoader(Views(frames, geo, don), batch_size=batch, num_workers=2)
    for bi, (x, g, valid) in enumerate(loader):
        B = x.shape[0]
        x = (x.flatten(0, 1).to(device).float() / 255 - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = in_out(model, x, g.to(device).repeat_interleave(len(VIEWS), 0))
        for name, arr in zip(("cls", "in", "out"), res[:3]):
            arr = arr.reshape(B, len(VIEWS), -1).cpu().numpy().astype(np.float16)
            for vi, v in enumerate(VIEWS):
                feats[f"{v}_{name}"].append(arr[:, vi])
        counts.append(res[3].reshape(B, len(VIEWS)).cpu().numpy())
        valids.append(valid.numpy())
        if bi % 100 == 0:
            print(f"batch {bi} ({(bi + 1) * batch} frames) {time.time() - t0:.0f}s", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, patient=patients, n_in=np.concatenate(counts), valid=np.concatenate(valids),
             geometry=np.array([r[1] for r in geo]), **{f"donor_{v}": d for v, d in don.items()},
             **{k: np.concatenate(v) for k, v in feats.items()})
    print(f"saved {path} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------ heads
def load():
    with np.load(CACHE / "views.npz") as d:
        data = {k: d[k] for k in d.files}
    patients = data["patient"].astype(str)
    n_tok = (SIZE // 14) ** 2
    a = data["n_in"].astype(np.float64) / n_tok                       # (N, views) share of tokens inside L
    fam = {"cls": {}, "tok": {}, "out": {}}
    for vi, v in enumerate(VIEWS):
        fam["cls"][v] = data[f"{v}_cls"].astype(np.float64)
        i_, o_ = data[f"{v}_in"].astype(np.float64), data[f"{v}_out"].astype(np.float64)
        fam["tok"][v] = a[:, vi:vi + 1] * i_ + (1 - a[:, vi:vi + 1]) * o_
        fam["out"][v] = (1 - a[:, vi:vi + 1]) * o_                     # OUT's share of the all-token mean
    valid = {"swap_sc": data["valid"][:, 0], "swap_oc": data["valid"][:, 1], "same_pt": data["valid"][:, 2]}
    donor_pat = {v: np.where(data[f"donor_{v}"] >= 0, patients[np.maximum(data[f"donor_{v}"], 0)], "")
                 for v in ("swap_sc", "swap_oc", "same_pt")}
    _, _, crop = e107.frames_in_cache_order()
    return patients, fam, valid, donor_pat, crop.astype(np.float64)


def pmean(feat, patients, keep=None):
    by = defaultdict(list)
    for i, p in enumerate(patients):
        if keep is None or keep[i]:
            by[p].append(i)
    return {p: feat[idx].mean(0) for p, idx in by.items()}


def fit_head(X, y, C, lam=0.0, D=None):
    X = torch.as_tensor(X, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    cw = len(y) / (2 * np.maximum(np.bincount(y, minlength=2), 1))
    wi = torch.as_tensor(cw[y], dtype=torch.float64)
    Dt = torch.as_tensor(D, dtype=torch.float64) if lam and D is not None and len(D) else None
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=2000, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=30, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = (wi * F.binary_cross_entropy_with_logits(z, yt, reduction="none")).sum() / wi.sum()
        loss = loss + (w @ w) / (2 * C * len(y))
        if Dt is not None:
            loss = loss + lam * ((Dt @ w) ** 2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def bal_logloss(y, z):
    l = np.logaddexp(0, -z) * (y == 1) + np.logaddexp(0, z) * (y == 0)
    return float(np.mean([l[y == c].mean() for c in (0, 1)]))


def choose(Xf, yf, Xs, ys, lam=0.0, D=None, extra=None):
    """C on select real-view balanced log loss; extra = (X, y) rows appended to the fit rows (aug)."""
    best = None
    Xt, yt = (Xf, yf) if extra is None else (np.concatenate([Xf, extra[0]]), np.concatenate([yf, extra[1]]))
    for C in C_GRID:
        w, b = fit_head(Xt, yt, C, lam, D)
        loss = bal_logloss(ys, Xs @ w + b)
        if best is None or loss < best[0] - 1e-12:
            best = (loss, C, w, b)
    return best


def run(seed, patients, fam, valid, donor_pat, crop):
    out, params = {a: {} for a in ARMS}, []
    full = {f: {v: pmean(fam[f][v], patients, valid.get(v)) for v in VIEWS} for f in fam}
    crop_p = pmean(crop, patients)
    for fold, fit, select, test, labels, _ in screen.splits("binary", seed):
        fitset = set(fit)
        yf, ys = (np.array([labels[k] for k in part]) for part in (fit, select))
        row = dict(seed=seed, fold=fold, n_fit=len(fit))
        for family, arms in (("cls", ("base", "aug", "cons")), ("tok", ("base_tok", "tokpen"))):
            real = full[family]["real"]
            Rf = np.stack([real[k] for k in fit])
            mu, sd = Rf.mean(0), Rf.std(0) + 1e-6
            z = lambda v: (v - mu) / sd  # noqa: E731
            Xf, Xs = z(Rf), z(np.stack([real[k] for k in select]))
            # fit-donor swap means for fit patients (training only)
            keep = {v: valid[v] & np.isin(donor_pat[v], list(fitset)) for v in ("swap_sc", "swap_oc")}
            fitdon = {v: pmean(fam[family][v], patients, keep[v]) for v in keep}
            realdon = {v: pmean(fam[family]["real"], patients, keep[v]) for v in keep}   # same frames as fitdon
            pairs = [(k, v) for v in ("swap_sc", "swap_oc") for k in fit if k in fitdon[v]]
            base = choose(Xf, yf, Xs, ys)
            for arm in arms:
                if arm in ("base", "base_tok"):
                    loss, C, w, b, lam = *base, 0.0
                elif arm == "aug":
                    extra = (z(np.stack([fitdon[v][k] for k, v in pairs])), np.array([labels[k] for k, _ in pairs]))
                    loss, C, w, b = choose(Xf, yf, Xs, ys, extra=extra)
                    lam = 0.0
                    row["aug_rows"] = len(pairs)
                else:
                    if arm == "cons":
                        D = np.stack([(realdon[v][k] - fitdon[v][k]) / sd for k, v in pairs])
                    else:
                        O = np.stack([full["out"]["real"][k] for k in fit]) / sd
                        D = O - O.mean(0)
                    cands = [(lam_, *choose(Xf, yf, Xs, ys, lam_, D)) for lam_ in LAMS]
                    ok = [c for c in cands if c[1] <= base[0] + 0.01]
                    lam, loss, C, w, b = max(ok, key=lambda c: c[0]) if ok else cands[0]
                row[f"C_{arm}"], row[f"lam_{arm}"], row[f"sel_loss_{arm}"] = C, lam, loss
                for k in test:
                    logits = [float(z(full[family][v][k]) @ w + b) if k in full[family][v] else np.nan for v in VIEWS]
                    out[arm][k] = (fold, labels[k], logits)
        # crop reference: the usual lesion-crop CLS, base head
        Rf = np.stack([crop_p[k] for k in fit])
        mu, sd = Rf.mean(0), Rf.std(0) + 1e-6
        loss, C, w, b = choose((Rf - mu) / sd, yf, (np.stack([crop_p[k] for k in select]) - mu) / sd, ys)
        row["C_crop"] = C
        for k in test:
            out["crop"][k] = (fold, labels[k], [float((crop_p[k] - mu) / sd @ w + b)] + [np.nan] * (len(VIEWS) - 1))
        params.append(row)
        print(f"s{seed} fold {fold}: " + " ".join(f"{a} C={row.get(f'C_{a}')} lam={row.get(f'lam_{a}')}"
                                                  for a in ARMS if a != "crop") + f" aug_rows={row.get('aug_rows')}",
              flush=True)
    for arm in ARMS:
        keys = sorted(out[arm])
        path = OUT / "oof" / f"{arm}__binary__s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, patient_key=np.array(keys), fold=np.array([out[arm][k][0] for k in keys]),
                 y=np.array([out[arm][k][1] for k in keys]), logits=np.array([out[arm][k][2] for k in keys]),
                 views=np.array(VIEWS))
    return params


def metric(name, y, L, rows):
    real = L[rows, 0]
    sd = real.std() + 1e-12
    col = {"ctx_sc": 1, "ctx_oc": 2, "same_pt": 3, "sham": 4, "lesion": 5}
    if name in col:
        return float(np.nanmean(np.abs(L[rows, col[name]] - real)) / sd)
    if name == "flip_sc":
        m = np.isfinite(L[rows, 1])
        return float(((L[rows, 1][m] > 0) != (real[m] > 0)).mean())
    if name == "auroc":
        return e107.e106.auc(real[y[rows] == 1], real[y[rows] == 0])[0]
    pred = (real > 0).astype(int)
    return float(np.mean([(pred[y[rows] == c] == c).mean() for c in (0, 1)]))


def report():
    meta = e49.load_metadata()
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    ens = {}
    for arm in ARMS:
        runs = [dict(np.load(OUT / "oof" / f"{arm}__binary__s{s}.npz")) for s in e54.SEEDS]
        for r in runs:
            assert np.array_equal(r["patient_key"], runs[0]["patient_key"]) and np.array_equal(r["y"], runs[0]["y"])
        ens[arm] = np.mean([r["logits"] for r in runs], 0)
        keys, y = runs[0]["patient_key"], runs[0]["y"]
    pops = {"rectum": np.array([meta[k]["location"] == "rectum" for k in keys]),
            "all": np.ones(len(keys), bool),
            "non_c1": np.array([centre[k] != "Center-1" for k in keys])}
    scores, versus = [], []
    for pop, mask in pops.items():
        base = np.flatnonzero(mask)
        idx = base[e44.boot_indices(y[base], np.random.default_rng(0))]
        samples = {m: {} for m in METRICS}
        for arm in ARMS:
            row = dict(population=pop, arm=arm, n=int(mask.sum()), n_non_net=int(y[base].sum()))
            ms = ("auroc", "bal") if arm == "crop" else METRICS
            for m in ms:
                row[m] = metric(m, y, ens[arm], base)
                samples[m][arm] = np.array([metric(m, y, ens[arm], r) for r in idx])
                row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(samples[m][arm], [2.5, 97.5])
            scores.append(row)

        def panel(family, tests):
            rows = []
            for m, a, b in tests:
                d = samples[m][a] - samples[m][b] if b in samples[m] else samples[m][a] - samples[b][a]
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                sa = next(r[m] for r in scores if r["population"] == pop and r["arm"] == a)
                sb = (next(r[m] for r in scores if r["population"] == pop and r["arm"] == b) if b in samples[m]
                      else next(r[b] for r in scores if r["population"] == pop and r["arm"] == a))
                rows.append(dict(population=pop, family=family, metric=m, arm=a, reference=b, n=int(mask.sum()),
                                 score=sa, ref_score=sb, delta=sa - sb, lo=lo, hi=hi, p=p))
            for r, ph in zip(rows, e44.holm([r["p"] for r in rows])):
                versus.append(dict(r, p_holm=ph))

        panel("primary", [(m, a, b) for a, b in PRIMARY for m in PRIMARY_METRICS])
        panel("secondary", [(m, a, b) for a, b in PRIMARY for m in METRICS if m not in PRIMARY_METRICS])
        # validity: context swap shift minus sham-seam shift, per arm (reference column = sham)
        panel("validity", [("ctx_sc", a, "sham") for a in ARMS if a != "crop"])
        panel("crop_reference", [(m, a, "crop") for a in ("base", "cons", "base_tok", "tokpen") for m in ("auroc", "bal")])
    e92.write(OUT / "scores.csv", scores)
    e92.write(OUT / "versus.csv", versus)
    for r in scores:
        print(f"  {r['population']:7s} {r['arm']:8s} " + " ".join(
            f"{m} {r[m]:.3f}" for m in METRICS if m in r), flush=True)
    for r in versus:
        print(f"  {r['family']:14s} {r['population']:7s} {r['metric']:8s} {r['arm']:8s} - {r['reference']:8s} "
              f"{r['score']:.3f} vs {r['ref_score']:.3f} {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
              f"Holm {r['p_holm']:.3f}", flush=True)


def donor_summary(patients, valid, donor_pat):
    meta = e49.load_metadata()
    samples = {s.patient_key: s for s in screen.get_spec("cadsel").manifest()}
    rows = []
    for v in ("swap_sc", "swap_oc", "same_pt"):
        ok = valid[v]
        dp = donor_pat[v][ok]
        own = patients[ok]
        rows.append(dict(view=v, frames=int(ok.sum()), missing=int((~ok).sum()),
                         donor_patients=len(set(dp)), max_frames_per_donor_patient=max(Counter(dp).values()),
                         same_class=float(np.mean([samples[a].subtype.startswith("NET") ==
                                                   samples[b].subtype.startswith("NET") for a, b in zip(own, dp)])),
                         same_centre=float(np.mean([samples[a].center == samples[b].center for a, b in zip(own, dp)])),
                         same_location=float(np.mean([(meta[a]["location"] == "rectum") == (meta[b]["location"] == "rectum")
                                                      for a, b in zip(own, dp)]))))
    e92.write(OUT / "donors.csv", rows)
    for r in rows:
        print(r, flush=True)


def heads():
    patients, fam, valid, donor_pat, crop = load()
    OUT.mkdir(parents=True, exist_ok=True)
    donor_summary(patients, valid, donor_pat)
    params = []
    for seed in e54.SEEDS:
        if all((OUT / "oof" / f"{a}__binary__s{seed}.npz").exists() for a in ARMS):
            continue
        params += run(seed, patients, fam, valid, donor_pat, crop)
    if params:
        e92.write(OUT / "params.csv", params)
    report()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("extract", "heads"))
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    extract(a.batch) if a.step == "extract" else heads()


if __name__ == "__main__":
    main()
