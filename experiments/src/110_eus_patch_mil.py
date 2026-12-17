"""Experiment 110 (I2): whole-frame EUS patch MIL with frozen USFM (literature round 7, lead 10; Codex I2;
Claude session executor, 2026-12-10). The wall-trace arm (I1) is separate: it needs a traced-boundary quality
check by a person, which this session cannot do without viewing patient images.

Question: does EUS information outside the annotated lesion crop (peri-lesional wall, whole frame) add to the
calibrated WLE + EUS pool, and is any gain anatomical rather than group context?

Patches (every EUS frame, 54's frame order): acoustic area = pixels with grey level > 8 and chroma (max - min of
RGB) < 40, 5 x 5 opening, largest component, holes filled. Overlays and the picture-in-picture WLE inset (111:
Centre 4/5 bottom-left) are colour, so every pixel with chroma >= 40 is set to black before patching. Square
windows of side 1/4 of the acoustic area's shorter bounding-box side, stride half a window, kept when >= 50% of the
window is acoustic area; each resized to 224 and encoded by frozen USFM ViT-B/16 (54's tower and normaliser).
Banks by position relative to the largest annotated box: LESION (window overlaps the box by >= 25% of the window),
PERI (not lesion; window centre within one box long side of the box), FAR (the rest). Box-relative coordinates
(dx / box w, dy / box h, clipped to +-5) are kept per patch.

EUS variants (patient level, then the SAME pipeline as 101's EUS base: PCA 32 + 74's echo features, class-balanced
logistic, C on select by prior-corrected log loss, cross-fitted fit z):
  crop        54's cached lesion-crop USFM features (101's baseline)
  whole       mean of all patch features          lesion / peri / far   mean of that bank's patches
  attn        gated-attention MIL over all patches (patch feature + box-relative coords + bank one-hot ->
              128-d, dropout 0.25, AdamW lr 1e-3, weight decay 1e-2; steps in {50, 100, 200, 400} on select
              balanced log loss), its 128-d attention-pooled embedding; cross-fitted (5 inner folds) for fit patients
  topk        mean of the raw USFM features of the 8 patches with the highest attention (same network)
Pool: 101's maps on the cross-fitted fit EUS patients (linear_w and log_w, form chosen on select by log loss) with
101's frozen GutCore WLE base; outputs on outer-test EUS patients, 3-seed mean probabilities. Shuffle control:
each variant's test EUS z permuted within label-free groups (centre, rectal, size >= 1 cm), 20 permutations,
mean per-patient log loss.

Tasks binary and subtype, 63's nested folds (seeds 42/123/7), EUS patients only (421; rectal EUS 361).
Paired class-stratified patient bootstrap (2000) of mean per-patient log loss differences.
PRIMARY panel per task (Holm across 3, EUS patients): pool_whole - pool_crop, pool_peri - pool_crop,
pool_attn - pool_crop.
SECONDARY (Holm across the family per task x population): pool_lesion / pool_far / pool_topk - pool_crop;
eus_cal_<v> - eus_cal_crop for every v; pool_<v> - pool_<v>_shuffled for whole, peri, attn.
GATE (fixed before scoring): a variant passes if its pooled log loss is lower than pool_crop with Holm p < 0.05 on
EUS patients AND not higher on rectal EUS patients (point estimate) AND pool_far's gain over pool_crop is less than
half of the variant's gain (else: far-field context) AND pool_<v> - pool_<v>_shuffled < 0 with a bootstrap 95% CI
below 0 (else: group context).

    python -m experiments.src.110_eus_patch_mil check     # tower + crop agreement with 54's cache, patch counts
    python -m experiments.src.110_eus_patch_mil extract   # laptop GPU, ~10 min; cache in external_data/110_eus_patches/
    python -m experiments.src.110_eus_patch_mil heads
Outputs: experiments/results/110_eus_patch_mil/{losses,scores,params,patches}.csv, oof/.
"""
from __future__ import annotations

import argparse
import importlib
import time
from collections import defaultdict

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy import ndimage
from scipy.special import log_softmax, softmax
from torch import nn
from torch.utils.data import DataLoader, Dataset

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
e92 = importlib.import_module("experiments.src.92_size_grading")
e101 = importlib.import_module("experiments.src.101_eus_pooling_decision")
from cadsel.joint_fusion_data import _boxes_for, _lesion_crop  # noqa: E402
from cadsel.joint_fusion_model import build_tower, model_normalizers  # noqa: E402

OUT = screen.PROJECT_ROOT / "experiments/results/110_eus_patch_mil"
CACHE = screen.PROJECT_ROOT / "external_data/110_eus_patches"
BANKS = ("lesion", "peri", "far")
VARIANTS = ("crop", "whole", "lesion", "peri", "far", "attn", "topk")
PRIMARY = [("pool_whole", "pool_crop"), ("pool_peri", "pool_crop"), ("pool_attn", "pool_crop")]
SECONDARY = ([("pool_lesion", "pool_crop"), ("pool_far", "pool_crop"), ("pool_topk", "pool_crop")]
             + [(f"eus_cal_{v}", "eus_cal_crop") for v in VARIANTS if v != "crop"]
             + [(f"pool_{v}", f"pool_{v}_shuffled") for v in ("whole", "peri", "attn")])
SHUFFLED = ("whole", "peri", "attn")
STEPS = (50, 100, 200, 400)
TOPK = 8


# ------------------------------------------------------------------------------------------ patches
def eus_frames():
    base = np.load(e59.cache_path("gutcore"))
    samples = screen.get_spec("cadsel").manifest()
    by_key = {(s.patient_key, str(s.image).replace(chr(92), "/").rsplit("/", 1)[-1]): s
              for s in samples if s.modality == "EUS"}
    keys = list(zip(base["EUS_patient"].tolist(), base["EUS_image"].tolist()))
    assert len(set(keys)) == len(keys) == len(by_key) and set(keys) == set(by_key), "frames differ from the cache"
    return [by_key[k] for k in keys], base["EUS_patient"].astype(str), base["EUS_feats"][:, 0].astype(np.float32)


def acoustic(a):
    grey, chroma = a.mean(2), a.max(2) - a.min(2)
    m = ndimage.binary_opening((grey > 8) & (chroma < 40), structure=np.ones((5, 5)))
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones(grey.shape, bool), chroma
    j = int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))) + 1
    return ndimage.binary_fill_holes(lab == j), chroma


class Patches(Dataset):
    def __init__(self, frames):
        self.frames = frames
        self.crop_tf = T.Resize((224, 224))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        s = self.frames[i]
        with Image.open(s.image) as im0:
            im = im0.convert("RGB")
        W, H = im.size
        a = np.asarray(im, dtype=np.int16)
        mask, chroma = acoustic(a)
        clean = np.where((chroma >= 40)[:, :, None], 0, a).astype(np.uint8)
        bx1, by1, bx2, by2 = max(_boxes_for(s, W, H), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        bw, bh = bx2 - bx1, by2 - by1
        ys, xs = np.nonzero(mask)
        ax1, ax2, ay1, ay2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        w = max(16, int(round(min(ax2 - ax1, ay2 - ay1) / 4)))
        st = max(1, w // 2)
        integ = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        patches, meta = [], []
        for y0 in range(ay1, max(ay1, ay2 - w) + 1, st):
            for x0 in range(ax1, max(ax1, ax2 - w) + 1, st):
                x1, y1 = min(x0 + w, W), min(y0 + w, H)
                area = (x1 - x0) * (y1 - y0)
                if area <= 0:
                    continue
                inside = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
                if inside < 0.5 * area:
                    continue
                ov = max(0, min(x1, bx2) - max(x0, bx1)) * max(0, min(y1, by2) - max(y0, by1)) / area
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                dist = max(max(bx1 - cx, cx - bx2, 0), max(by1 - cy, cy - by2, 0))
                bank = 0 if ov >= 0.25 else (1 if dist <= max(bw, bh) else 2)
                patch = Image.fromarray(clean[y0:y1, x0:x1]).resize((224, 224), Image.BILINEAR)
                patches.append(np.asarray(patch).transpose(2, 0, 1))
                meta.append((bank, np.clip((cx - (bx1 + bx2) / 2) / bw, -5, 5), np.clip((cy - (by1 + by2) / 2) / bh, -5, 5)))
        crop = np.asarray(self.crop_tf(_lesion_crop(im, s, 0.1)), dtype=np.uint8).transpose(2, 0, 1)
        if not patches:            # tiny acoustic area: fall back to the whole frame as one far-field patch
            patches = [np.asarray(Image.fromarray(clean).resize((224, 224), Image.BILINEAR)).transpose(2, 0, 1)]
            meta = [(2, 0.0, 0.0)]
        return (torch.from_numpy(np.stack(patches)), torch.tensor(meta, dtype=torch.float32),
                torch.from_numpy(crop.copy()), i)


def collate(batch):
    return batch


def tower(device):
    norm = model_normalizers({"EUS": e54.TOWERS["EUS"]}, screen.get_spec("cadsel").modality_stats())["EUS"]
    return build_tower(e54.TOWERS["EUS"], "partial").to(device).eval(), norm


@torch.no_grad()
def encode(model, norm, x, device, chunk=64):
    out = []
    for c in x.split(chunk):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(model(norm(c.to(device).float())).float().cpu())
    return torch.cat(out)


def check(n=8):
    device = torch.device("cuda")
    model, norm = tower(device)
    frames, _, cached = eus_frames()
    ds = Patches(frames)
    items = [ds[i] for i in range(n)]
    crops = encode(model, norm, torch.stack([it[2] for it in items]), device).numpy()
    cos = (crops * cached[:n]).sum(1) / (np.linalg.norm(crops, axis=1) * np.linalg.norm(cached[:n], axis=1))
    print(f"crop vs 54 cache cosine: min {cos.min():.6f}", flush=True)
    for it in items:
        b = it[1][:, 0].long()
        print(f"frame {it[3]}: {len(b)} patches, banks lesion/peri/far {[(b == k).sum().item() for k in range(3)]}",
              flush=True)
    assert cos.min() > 0.999


def extract():
    path = CACHE / "patches.npz"
    if path.exists():
        return
    device = torch.device("cuda")
    model, norm = tower(device)
    frames, patients, cached = eus_frames()
    feats, metas, frame_of, crops = [], [], [], np.zeros((len(frames), 768), np.float32)
    t0 = time.time()
    loader = DataLoader(Patches(frames), batch_size=4, num_workers=2, collate_fn=collate)
    for bi, batch in enumerate(loader):
        x = torch.cat([b[0] for b in batch])
        f = encode(model, norm, torch.cat([x, torch.stack([b[2] for b in batch])]), device)
        feats.append(f[:len(x)].numpy().astype(np.float16))
        crops[[b[3] for b in batch]] = f[len(x):].numpy()
        for b in batch:
            metas.append(b[1].numpy())
            frame_of.append(np.full(len(b[1]), b[3]))
        if bi % 100 == 0:
            print(f"batch {bi} ({(bi + 1) * 4} frames, {sum(len(m) for m in metas)} patches) {time.time() - t0:.0f}s",
                  flush=True)
    cos = (crops * cached).sum(1) / (np.linalg.norm(crops, axis=1) * np.linalg.norm(cached, axis=1))
    print(f"crop vs 54 cache: mean cosine {cos.mean():.6f}, min {cos.min():.6f}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, feats=np.concatenate(feats), meta=np.concatenate(metas), frame=np.concatenate(frame_of),
             patient=patients, crop_check_cosine=cos)
    print(f"saved {path} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------ MIL
class GatedAttention(nn.Module):
    def __init__(self, d_in, d=128, da=64, n=2):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU())
        self.v, self.u, self.w = nn.Linear(d, da), nn.Linear(d, da), nn.Linear(da, 1)
        self.drop, self.cls = nn.Dropout(0.25), nn.Linear(d, n)

    def forward(self, x, mask):
        h = self.inp(x)
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1).masked_fill(~mask, -1e4)
        att = torch.softmax(a, 1)
        z = (att.unsqueeze(-1) * h).sum(1)
        return self.cls(self.drop(z)), z, a


def bags(keys, bag):
    """Padded (B, P, D) inputs and masks for the patients in keys."""
    P = max(len(bag[k]) for k in keys)
    D = bag[keys[0]].shape[1]
    x = np.zeros((len(keys), P, D), np.float32)
    m = np.zeros((len(keys), P), bool)
    for i, k in enumerate(keys):
        x[i, :len(bag[k])], m[i, :len(bag[k])] = bag[k], True
    return torch.from_numpy(x), torch.from_numpy(m)


def train_mil(fit, yf, bag, n, seed, device, steps_eval=None, select=None, ys=None):
    """Train on fit; returns {steps: state} at the STEPS checkpoints (or only steps_eval)."""
    torch.manual_seed(seed)
    net = GatedAttention(bag[fit[0]].shape[1], n=n).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    x, m = (t.to(device) for t in bags(fit, bag))
    y = torch.as_tensor(yf, device=device)
    w = torch.as_tensor(len(yf) / (n * np.maximum(np.bincount(yf, minlength=n), 1)), dtype=torch.float32,
                        device=device)
    want = STEPS if steps_eval is None else (steps_eval,)
    states = {}
    for step in range(1, max(want) + 1):
        net.train()
        loss = nn.functional.cross_entropy(net(x, m)[0], y, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in want:
            states[step] = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return net, states


@torch.no_grad()
def mil_outputs(net, state, keys, bag, raw, device):
    net.load_state_dict(state)
    net.eval()
    x, m = (t.to(device) for t in bags(keys, bag))
    logits, z, a = net(x, m)
    emb = z.cpu().numpy().astype(np.float64)
    top = []
    for i, k in enumerate(keys):
        sc = a[i, :len(bag[k])].cpu().numpy()
        top.append(raw[k][np.argsort(-sc)[:TOPK]].mean(0))
    return logits.cpu().numpy(), emb, np.stack(top)


def mil_features(fit, select, test, yf, ys, bag, raw, n, seed, device):
    """attn / topk patient features: cross-fitted for fit, full-fit model (steps on select) for select + test."""
    net, states = train_mil(fit, yf, bag, n, seed, device)
    best = None
    for step, st in states.items():
        logits, _, _ = mil_outputs(net, st, select, bag, raw, device)
        loss = e101.nll(log_softmax(logits, axis=1), ys).mean()
        if best is None or loss < best[0] - 1e-12:
            best = (loss, step)
    step = best[1]
    _, emb_st, top_st = mil_outputs(net, states[step], select + test, bag, raw, device)
    attn = dict(zip(select + test, emb_st))
    topk = dict(zip(select + test, top_st))
    from sklearn.model_selection import StratifiedKFold
    for j, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(yf)), yf)):
        sub = [fit[i] for i in tr]
        net_j, st_j = train_mil(sub, yf[tr], bag, n, seed * 10 + j, device, steps_eval=step)
        held = [fit[i] for i in te]
        _, e, t = mil_outputs(net_j, st_j[step], held, bag, raw, device)
        attn.update(zip(held, e))
        topk.update(zip(held, t))
    return attn, topk, step


# ------------------------------------------------------------------------------------------ heads
def load_patches():
    with np.load(CACHE / "patches.npz") as d:
        feats, meta, frame, patients = d["feats"].astype(np.float32), d["meta"], d["frame"], d["patient"].astype(str)
    per = defaultdict(list)
    for i, f in enumerate(frame):
        per[patients[f]].append(i)
    raw, bag, means = {}, {}, {v: {} for v in ("whole",) + BANKS}
    for p, idx in per.items():
        idx = np.array(idx)
        raw[p] = feats[idx]
        bank = meta[idx, 0].astype(int)
        onehot = np.eye(3, dtype=np.float32)[bank]
        bag[p] = np.concatenate([feats[idx], meta[idx, 1:3].astype(np.float32), onehot], 1)
        means["whole"][p] = feats[idx].mean(0).astype(np.float64)
        for b, name in enumerate(BANKS):
            if (bank == b).any():
                means[name][p] = feats[idx][bank == b].mean(0).astype(np.float64)
    return raw, bag, means, meta, frame, patients


def run(task, seed, wle, crop, echo, raw, bag, means, meta_tab, device):
    n = len(screen.patient_classes(task))
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    group = {k: (centre[k], meta_tab[k]["location"] == "rectum", meta_tab[k]["size"] >= 1) for k in meta_tab}
    rng = np.random.default_rng(seed)
    rows, shuffled, params = defaultdict(list), defaultdict(dict), []
    for fold, fit, select, test, labels, paired in screen.splits(task, seed):
        y = labels
        yf, ys = np.array([y[k] for k in fit]), np.array([y[k] for k in select])
        lpi_all = e101.log_prior(yf, n)
        Xf, Xs, Xt = (np.stack([wle[k] for k in part]) for part in (fit, select, test))
        Cw, wfull, zf, _, _ = e101.choose_and_crossfit(Xf, yf, Xs, ys, n, seed, lpi_all)
        zW = dict(zip(select + test, np.concatenate([wfull.z(Xs), wfull.z(Xt)])))
        zW.update(zip(fit, zf))
        ok = lambda k: k in crop and k in echo and k in raw and all(k in means[b] for b in BANKS)  # noqa: E731
        ef, es, et = ([k for k in part if ok(k)] for part in (fit, select, test))
        yef, yes, yet = (np.array([y[k] for k in part]) for part in (ef, es, et))
        lpi = e101.log_prior(yef, n)
        feats = {"crop": crop, "whole": means["whole"], **{b: means[b] for b in BANKS}}
        attn, topk, step = mil_features(ef, es, et, yef, yes, bag, raw, n, seed * 100 + fold, device)
        feats["attn"], feats["topk"] = attn, topk
        row = dict(task=task, seed=seed, fold=fold, n_fit=len(ef), n_select=len(es), n_test=len(et), mil_steps=step,
                   C_wle=Cw)
        ZWf, ZWs, ZWt = (np.stack([zW[k] for k in part]) for part in (ef, es, et))
        Hf, Hs, Ht = (np.stack([echo[k] for k in part]) for part in (ef, es, et))
        for v in VARIANTS:
            Ef, Es, Et = (np.stack([feats[v][k] for k in part]) for part in (ef, es, et))
            Ce, efull, zef, _, _ = e101.choose_and_crossfit(Ef, yef, Es, yes, n, seed, lpi, pca=e101.N_PCA,
                                                             extra_f=Hf, extra_s=Hs)
            ZEf, ZEs, ZEt = zef, efull.z(Es, Hs), efull.z(Et, Ht)
            theta = {f: e101.fit_map(f, ZWf, ZEf, lpi, yef) for f in ("eus_cal", "linear_w", "log_w")}
            sel = {f: e101.nll(e101.arm_logp(f, theta[f], ZWs, ZEs, lpi), yes).mean() for f in ("linear_w", "log_w")}
            form = min(sel, key=sel.get)
            lp_pool = e101.arm_logp(form, theta[form], ZWt, ZEt, lpi)
            lp_eus = e101.arm_logp("eus_cal", theta["eus_cal"], ZWt, ZEt, lpi)
            row[f"C_{v}"], row[f"form_{v}"] = Ce, form
            for i, k in enumerate(et):
                rows[f"pool_{v}"].append((k, fold, y[k], True, np.exp(lp_pool[i])))
                rows[f"eus_cal_{v}"].append((k, fold, y[k], True, np.exp(lp_eus[i])))
            if v in SHUFFLED:
                groups = defaultdict(list)
                for i, k in enumerate(et):
                    groups[group[k]].append(i)
                losses = np.zeros((20, len(et)))
                for r in range(20):
                    perm = np.arange(len(et))
                    for idx in groups.values():
                        perm[idx] = rng.permutation(idx)
                    losses[r] = e101.nll(e101.arm_logp(form, theta[form], ZWt, ZEt[perm], lpi), yet)
                for i, k in enumerate(et):
                    shuffled[v][k] = losses[:, i].mean()
        params.append(row)
        print(f"{task} s{seed} fold {fold}: mil steps {step} " +
              " ".join(f"{v}:{row[f'form_{v}']}/C{row[f'C_{v}']}" for v in VARIANTS), flush=True)
    for a, data in rows.items():
        screen.save_oof(OUT, a, task, seed, data)
    for v, d in shuffled.items():
        keys = sorted(d)
        path = OUT / "shuffle" / f"{v}__{task}__s{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, patient_key=np.array(keys), loss=np.array([d[k] for k in keys]))
    return params


def report(task, meta_tab):
    n = len(screen.patient_classes(task))
    arms = [f"{p}_{v}" for p in ("pool", "eus_cal") for v in VARIANTS]
    runs = {a: [screen.read_oof(OUT / "oof" / f"{a}__{task}__s{s}.npz") for s in e54.SEEDS] for a in arms}
    keys, y = runs[arms[0]][0]["patient_key"], runs[arms[0]][0]["y"]
    for a in arms:
        for r in runs[a]:
            assert np.array_equal(r["patient_key"], keys) and np.array_equal(r["y"], y)
    probs = {a: np.mean([r["probs"] for r in runs[a]], 0) for a in arms}
    loss = {a: e101.nll(probs[a], y, is_log=False) for a in arms}
    for v in SHUFFLED:
        sh = []
        for s in e54.SEEDS:
            with np.load(OUT / "shuffle" / f"{v}__{task}__s{s}.npz") as d:
                assert np.array_equal(np.sort(d["patient_key"]), keys)
                order = np.argsort(d["patient_key"])
                sh.append(d["loss"][order])
        loss[f"pool_{v}_shuffled"] = np.mean(sh, 0)      # per-seed expected loss, averaged (not an ensemble)
    pops = {"eus": np.ones(len(keys), bool), "eus_rectal": np.array([meta_tab[k]["location"] == "rectum" for k in keys])}
    out_scores, out_loss = [], []
    for pop, mask in pops.items():
        base = np.flatnonzero(mask)
        idx = base[e44.boot_indices(y[base], np.random.default_rng(0))]
        for a in list(loss):
            row = dict(task=task, population=pop, arm=a, n=int(mask.sum()), log_loss=float(loss[a][base].mean()))
            if a in probs:
                pred = probs[a][base].argmax(1)
                row["bal"] = e44.bal_acc(y[base], pred, n)
                if task == "binary":
                    row["auroc"] = e44.auroc(y[base], probs[a][base])
            out_scores.append(row)
        for family, contrasts in (("primary", PRIMARY), ("secondary", SECONDARY)):
            panel = []
            for a, b in contrasts:
                d = loss[a] - loss[b]
                bs = d[idx].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                panel.append(dict(task=task, population=pop, family=family, arm=a, reference=b, n=int(mask.sum()),
                                  log_loss=float(loss[a][base].mean()), ref_log_loss=float(loss[b][base].mean()),
                                  delta=float(d[base].mean()), lo=lo, hi=hi, p=e101.boot_p(bs)))
            for r, ph in zip(panel, e44.holm([r["p"] for r in panel])):
                out_loss.append(dict(r, p_holm=ph))
    return out_scores, out_loss


def patch_table(meta, frame, patients):
    centre = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    groups = defaultdict(list)
    for i, f in enumerate(frame):
        groups[centre[patients[f]]].append(i)
        groups["all"].append(i)
    rows = []
    for g, idx in sorted(groups.items()):
        idx = np.array(idx)
        frames_g = len(set(frame[idx]))
        bank = meta[idx, 0].astype(int)
        rows.append(dict(group=g, frames=frames_g, patches=len(idx), patches_per_frame=len(idx) / frames_g,
                         **{f"share_{b}": float((bank == k).mean()) for k, b in enumerate(BANKS)}))
    e92.write(OUT / "patches.csv", rows)
    for r in rows:
        print(r, flush=True)


def heads():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_tab = e49.load_metadata()
    wle, _, crop, echo = e101.load()
    raw, bag, means, meta, frame, patients = load_patches()
    OUT.mkdir(parents=True, exist_ok=True)
    patch_table(meta, frame, patients)
    params, scores, losses = [], [], []
    for task in ("binary", "subtype"):
        for seed in e54.SEEDS:
            if (OUT / "oof" / f"pool_topk__{task}__s{seed}.npz").exists():
                continue
            params += run(task, seed, wle, crop, echo, raw, bag, means, meta_tab, device)
        s, lo = report(task, meta_tab)
        scores += s
        losses += lo
    if params:
        e92.write(OUT / "params.csv", params)
    e92.write(OUT / "scores.csv", scores)
    e92.write(OUT / "losses.csv", losses)
    for r in losses:
        print(f"  {r['task']:7s} {r['population']:10s} {r['family']:9s} {r['arm']:22s} - {r['reference']:14s} "
              f"{r['log_loss']:.4f} vs {r['ref_log_loss']:.4f} {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] "
              f"Holm {r['p_holm']:.3f}", flush=True)
    for r in scores:
        print(f"  {r['task']:7s} {r['population']:10s} {r['arm']:22s} log loss {r['log_loss']:.4f} "
              f"bal {r.get('bal', float('nan')):.3f} auroc {r.get('auroc', float('nan')):.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("check", "extract", "heads"))
    a = p.parse_args()
    {"check": check, "extract": extract, "heads": heads}[a.step]()


if __name__ == "__main__":
    main()
