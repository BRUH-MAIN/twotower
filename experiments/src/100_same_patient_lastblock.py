"""Experiment 100: GutCore's last block continued with same-patient positives
(literature round 6, lead 9 follow-up; Codex G1; Claude, 2026-12-09).

98 trained a small projector on frozen GutCore features with same-patient InfoNCE
positives and gained subtype balanced accuracy over the frozen features. Here the
encoder itself moves: GutCore's 24th (last) block and its final norm are trained,
blocks 1-23 stay frozen. Because everything before the last block is frozen and
54's views are deterministic (the eval view plus 4 views under 34's training
augmentation, seeded per frame), the tokens entering the last block are computed
once and cached (fp16, git-ignored ``external_data/100_lastblock/``); training then
only runs one ViT-L block, which fits the laptop GPU.

Arms, as in 98 (InfoNCE, temperature 0.1, 128 pairs per step, fit patients only,
label-free; the encoder output is GutCore's normalised CLS token):
  * same_patient: positives are augmented views of two DIFFERENT frames of one patient;
  * same_image: positives are two augmented views of ONE frame (augmentation control);
  * identity: the released last block (= frozen GutCore at 336 px).
AdamW (lr 1e-5 after 50 warm-up steps, weight decay 0.05); snapshots at 100, 300
and 1000 steps, chosen on select by the head's balanced accuracy. Eval-view CLS
features are averaged per patient and read out with 98's standardised logistic
head. 63's nested folds, seeds 42/123/7; one encoder per fold serves both tasks.
Paired bootstrap + Holm (63's compare), also against 98's projector arms.

    python -m experiments.src.100_same_patient_lastblock [--check] [--step extract|train|report|all] [--ram]
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54 = screen.e54
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
e98 = importlib.import_module("experiments.src.98_same_lesion_projector")
ROOT = screen.PROJECT_ROOT
OUT = ROOT / "experiments/results/100_same_patient_lastblock"
CACHE = ROOT / "external_data/100_lastblock"
TOKENS = CACHE / "tokens_block23.f16"
ARMS = ("identity", "same_image", "same_patient")
CHECKPOINTS = (100, 300, 1000)
BATCH, TAU, LR, WD, WARMUP = 128, 0.1, 1e-5, 0.05, 50
VIEWS = 5                       # eval view + 4 augmented (54's FrameViews, N_AUG = 4)
CHUNK = 64                      # sequences per forward/backward chunk (gradient caching keeps the loss exact)


def gutcore():
    t = e59.TOWERS["gutcore"]
    model = t["build"](Path(os.environ[t["env"]])).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, t


class LastBlock(nn.Module):
    """GutCore's last block + the norm its CLS token goes through + its head (identity for the encoder)."""

    def __init__(self, model):
        super().__init__()
        self.block = copy.deepcopy(model.blocks[-1])
        cls_norm = model.cls_norm if getattr(model, "untie_cls_and_patch_norms", False) else model.norm
        self.norm = copy.deepcopy(cls_norm)
        self.head = copy.deepcopy(model.head)

    def forward(self, tokens, rope):
        x = self.block(tokens, rope)
        return self.head(self.norm(x[:, :1])[:, 0])        # LayerNorm is per token: same as norm(x)[:, 0]


@torch.no_grad()
def trunk(model, x):
    """Tokens entering the last block, and the RoPE tables for this grid."""
    t, (H, W) = model.prepare_tokens_with_masks(x, None)
    rope = model.rope_embed(H=H, W=W) if model.rope_embed is not None else None
    for blk in model.blocks[:-1]:
        t = blk(t, rope)
    return t, rope


def frames_in_cache_order():
    base = np.load(e59.cache_path("gutcore"))
    samples = screen.get_spec("cadsel").manifest()
    by_key = {(s.patient_key, str(s.image).replace(chr(92), "/").rsplit("/", 1)[-1]): s
              for s in samples if s.modality == "WLE"}
    keys = list(zip(base["WLE_patient"].tolist(), base["WLE_image"].tolist()))
    assert len(set(keys)) == len(keys) == len(by_key) and set(keys) == set(by_key), "frames differ from 59's cache"
    return [by_key[k] for k in keys], base["WLE_patient"].astype(str), base["WLE_feats"][:, 0].astype(np.float32)


def check(n=4):
    """The split model reproduces GutCore's CLS output on real frames."""
    device = torch.device("cuda")
    model, t = gutcore()
    model.to(device)
    last = LastBlock(model).to(device).eval()
    frames, _, _ = frames_in_cache_order()
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in t["norm"])
    x = next(iter(DataLoader(e54.FrameViews(frames[:n], VIEWS - 1, img_size=t["img"]), batch_size=n)))
    x = (x.flatten(0, 1).to(device).float() / 255 - mean) / std
    with torch.no_grad():
        full = model(x).float()
        tok, rope = trunk(model, x)
        split = last(tok, rope).float()
    cos = nn.functional.cosine_similarity(full, split).min().item()
    print(f"check: tokens {tuple(tok.shape)}, max |full - split| {(full - split).abs().max().item():.2e}, "
          f"min cosine {cos:.6f}", flush=True)
    assert cos > 0.9999
    return tuple(tok.shape[1:])


@torch.no_grad()
def extract(batch=4):
    if (CACHE / "tokens.done").exists():
        return
    device = torch.device("cuda")
    model, t = gutcore()
    model.to(device)
    last = LastBlock(model).to(device).eval()
    frames, _, cached = frames_in_cache_order()
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in t["norm"])
    loader = DataLoader(e54.FrameViews(frames, VIEWS - 1, img_size=t["img"]), batch_size=batch, num_workers=4)
    CACHE.mkdir(parents=True, exist_ok=True)
    store, cls, t0, i = None, [], time.time(), 0
    for x in loader:
        B = x.shape[0]
        x = (x.flatten(0, 1).to(device).float() / 255 - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok, rope = trunk(model, x)
            cls.append(last(tok, rope).float().reshape(B, VIEWS, -1)[:, 0].cpu().numpy())
        if store is None:
            T, D = tok.shape[1:]
            store = np.lib.format.open_memmap(TOKENS.with_suffix(".npy"), mode="w+", dtype=np.float16,
                                              shape=(len(frames), VIEWS, T, D))
        store[i:i + B] = tok.to(torch.float16).reshape(B, VIEWS, *tok.shape[1:]).cpu().numpy()
        i += B
        if (i // batch) % 100 == 0:
            print(f"extract: {i}/{len(frames)} frames ({time.time() - t0:.0f}s)", flush=True)
    store.flush()
    cls = np.concatenate(cls)
    cos = (cls * cached).sum(1) / (np.linalg.norm(cls, axis=1) * np.linalg.norm(cached, axis=1))
    print(f"extract: {store.shape} in {time.time() - t0:.0f}s; eval-view CLS vs 59's cache: mean cosine "
          f"{cos.mean():.5f}, min {cos.min():.5f}", flush=True)
    assert cos.mean() > 0.999
    (CACHE / "tokens.done").write_text(f"{store.shape}\n")


def tokens(ram=False):
    """The cached tokens: memory-mapped, or read into RAM (16.8 GB; the cluster job has 64 GB)."""
    arr = np.load(TOKENS.with_suffix(".npy"), mmap_mode="r")
    if ram:
        t0 = time.time()
        arr = np.array(arr)                           # a real copy (ascontiguousarray returns a contiguous memmap)
        print(f"tokens in RAM: {arr.shape} ({arr.nbytes / 2**30:.1f} GiB, {time.time() - t0:.0f}s)", flush=True)
    return arr


@torch.no_grad()
def rope_for(model, device):
    """RoPE tables for the 336-px grid, read off the model's own token preparation."""
    img = e59.TOWERS["gutcore"]["img"]
    _, (H, W) = model.prepare_tokens_with_masks(torch.zeros(1, 3, img, img, device=device), None)
    return model.rope_embed(H=H, W=W) if model.rope_embed is not None else None


def train(model, store, frames, fit, arm, seed, device, rope):
    """Last-block snapshots at CHECKPOINTS steps. Gradient caching: embeddings without grad, loss gradients with
    respect to them, then chunked re-forwards with those gradients (exactly the full-batch InfoNCE gradient)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # eval mode while training: no drop-path / sample-drop, so the no-grad pass and the re-forward with gradients
    # are the same function (gradient caching is exact); gradients flow in eval mode all the same
    last = LastBlock(model).to(device).eval()
    for prm in last.parameters():                     # the copies inherit the frozen model's requires_grad=False
        prm.requires_grad_(True)
    opt = torch.optim.AdamW(last.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    pool = [k for k in fit if len(frames[k]) >= 2] if arm == "same_patient" else list(fit)
    snaps, t0 = {}, time.time()
    for step in range(1, max(CHECKPOINTS) + 1):
        pick = rng.choice(len(pool), size=min(BATCH, len(pool)), replace=False)
        idx = []
        for j in pick:
            fr = frames[pool[j]]
            f1, f2 = rng.choice(fr, size=2, replace=False) if arm == "same_patient" else (rng.choice(fr),) * 2
            v1, v2 = rng.choice(np.arange(1, VIEWS), size=2, replace=arm == "same_patient")
            idx.append((f1, v1, f2, v2))
        order = np.array([(f, v) for f1, v1, f2, v2 in idx for f, v in ((f1, v1), (f2, v2))])
        x = torch.from_numpy(np.stack([store[f, v] for f, v in order])).to(device)     # (2B, T, D) fp16
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = torch.cat([last(c.float(), rope).float() for c in x.split(CHUNK)])
        z = z.detach().requires_grad_(True)
        zn = nn.functional.normalize(z, dim=1)
        za, zb = zn[0::2], zn[1::2]
        logits = za @ zb.T / TAU
        target = torch.arange(len(za), device=device)
        loss = (nn.functional.cross_entropy(logits, target) + nn.functional.cross_entropy(logits.T, target)) / 2
        loss.backward()
        opt.zero_grad()
        for c, g in zip(x.split(CHUNK), z.grad.split(CHUNK)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = last(c.float(), rope).float()
            out.backward(g)
        opt.step()
        sched.step()
        if step in CHECKPOINTS:
            snaps[step] = {k: v.detach().clone() for k, v in last.state_dict().items()}
            print(f"    {arm} step {step}: loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    return snaps


@torch.no_grad()
def encode(model, store, frames, keys, state, device, rope):
    """Patient means of the eval-view CLS through a last block (the released one when state is None)."""
    last = LastBlock(model).to(device).eval()
    if state is not None:
        last.load_state_dict(state)
    idx = sorted({i for k in keys for i in frames[k]})
    feats = {}
    for c in range(0, len(idx), CHUNK):
        part = idx[c:c + CHUNK]
        x = torch.from_numpy(np.stack([store[i, 0] for i in part])).to(device).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = last(x, rope).float().cpu().numpy()
        feats.update(zip(part, out))
    return {k: np.mean([feats[i] for i in frames[k]], 0).astype(np.float64) for k in keys}


def run(ram=False):
    device = torch.device("cuda")
    model, _ = gutcore()
    model.to(device)
    rope = rope_for(model, device)
    store = tokens(ram)
    _, patients, _ = frames_in_cache_order()
    frames = {}
    for i, p in enumerate(patients):
        frames.setdefault(p, []).append(i)
    tasks = ("binary", "subtype")
    part_dir = OUT / "partial"
    part_dir.mkdir(parents=True, exist_ok=True)
    for seed in e54.SEEDS:
        if all((OUT / "oof" / f"{a}__{t}__s{seed}.npz").exists() for a in ARMS for t in tasks):
            continue
        rows = {(a, t): [] for a in ARMS for t in tasks}
        splits = {t: list(screen.splits(t, seed)) for t in tasks}
        for fold in range(len(splits["binary"])):
            _, fit, select, test, _, _ = splits["binary"][fold]
            assert tuple(splits["subtype"][fold][1:4]) == (fit, select, test), "task folds differ"
            keys = fit + select + test
            for arm in ARMS:
                part = part_dir / f"s{seed}_f{fold}_{arm}.npz"
                if part.exists():
                    with np.load(part, allow_pickle=False) as d:
                        for t in tasks:
                            rows[(arm, t)].extend(zip(d[f"{t}_key"].tolist(), d[f"{t}_fold"].tolist(),
                                                      d[f"{t}_y"].tolist(), d[f"{t}_paired"].tolist(),
                                                      list(d[f"{t}_p"])))
                    continue
                t0 = time.time()
                cands = {0: None} if arm == "identity" else train(model, store, frames, fit, arm,
                                                                    seed * 100 + fold, device, rope)
                enc = {step: encode(model, store, frames, keys, st, device, rope) for step, st in cands.items()}
                save = {}
                for t in tasks:
                    _, _, _, _, labels, paired = splits[t][fold]
                    n = len(screen.patient_classes(t))
                    best = None
                    for step, P in enc.items():
                        sel, p = e98.head(P, fit, select, test, labels, n, seed)
                        if best is None or sel > best[0] + 1e-12:
                            best = (sel, step, p)
                    data = list(zip(test, [fold] * len(test), [labels[k] for k in test],
                                    [k in paired for k in test], best[2]))
                    rows[(arm, t)].extend(data)
                    save.update({f"{t}_key": np.array(test), f"{t}_fold": np.full(len(test), fold),
                                 f"{t}_y": np.array([labels[k] for k in test]),
                                 f"{t}_paired": np.array([k in paired for k in test]), f"{t}_p": best[2],
                                 f"{t}_step": best[1]})
                    print(f"s{seed} fold {fold} {arm:12s} {t:7s}: step {best[1]} select bal {best[0]:.3f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
                np.savez(part, **save)
        for (a, t), data in rows.items():
            screen.save_oof(OUT, a, t, seed, data)


def report():
    tasks = ("binary", "subtype")
    for t in tasks:
        sources = {a: (lambda s, a=a, t=t: screen.read_oof(OUT / "oof" / f"{a}__{t}__s{s}.npz")) for a in ARMS}
        for a in ("same_patient", "same_image"):
            sources[f"proj98_{a}"] = lambda s, a=a, t=t: screen.read_oof(e98.OUT / "oof" / f"{a}__{t}__s{s}.npz")
        contrasts = [("same_patient", "identity"), ("same_image", "identity"), ("same_patient", "same_image"),
                     ("same_patient", "proj98_same_patient")]
        screen.compare(OUT / t, t, sources, contrasts, recall_classes=screen.patient_classes(t))
        with (OUT / t / "scores.csv").open() as fh:
            for r in csv.DictReader(fh):
                print(f"{t:8s} {r['population']:7s} {r['condition']:20s} bal {float(r['bal']):.3f} "
                      f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}] auroc {float(r['auroc']):.3f}")
        with (OUT / t / "versus.csv").open() as fh:
            for r in csv.DictReader(fh):
                if r["metric"] in ("bal", "auroc") or (t == "subtype" and r["metric"] == "recall_NET_G2"):
                    print(f"  {r['population']:7s} {r['metric']:13s} {r['method']:13s} - {r['reference']:20s} "
                          f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] "
                          f"Holm {float(r['p_holm']):.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="only verify the split model against GutCore")
    p.add_argument("--step", choices=("extract", "train", "report", "all"), default="all")
    p.add_argument("--ram", action="store_true", help="train from tokens read into RAM, not memory-mapped")
    a = p.parse_args()
    if a.check:
        check()
        return
    if a.step in ("extract", "all"):
        extract()
    if a.step in ("train", "all"):
        run(a.ram)
    if a.step in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
