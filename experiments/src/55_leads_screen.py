"""Experiment 55 -- frozen-feature screen of three leads (2026-11-28).

Uses 54's cache (pretrained DINOv3 ViT-S/16 on WLE, USFM ViT-B/16 on EUS,
lesion crops, untouched towers) and 54's head trainer and nested protocol:
patient-level 5-fold split per seed (42, 123, 7), a 20% select split of each
outer-train fold, AdamW, batch 8, up to 100 epochs, early stop after 20, the
best select epoch scored on the outer fold. Only the conditions below differ.

Leads:

1. **Privileged EUS -> WLE distillation** (``wle_kd_late``, ``wle_kd_eus``).
   A WLE-only student, trained with 54's class-weighted CE plus
   ``ALPHA * T^2 * KL(teacher_T || student_T)`` on the fit patients who have
   EUS. EUS is used in training only; the student is scored on WLE alone, on
   all 641 patients. Teachers are cross-fitted inside the outer fit split
   (5 inner folds; each teacher's select split is the outer select split), so
   every soft label comes from heads that never saw that patient, the outer
   select patients, or any outer test patient. ``late``: the mean of a WLE
   head and an EUS head (late fusion); ``eus``: the EUS head alone. After
   PaGKD (arXiv 2601.09209) and ADD (arXiv 2505.19319), which distil NBI into
   white light; here logit-level only, pre-specified ALPHA 0.5, T 2.

2. **Balanced softmax** (``wle_only__bsm``, ``gated__bsm``): unweighted CE on
   ``logits + log(prior)``, prior from the fit patients' labels; prediction
   from the raw logits (Ren et al. 2020; equal to Menon et al.'s logit-adjusted
   loss at tau 1). Reference: the same head with 54's weighted CE.

3. **Gate without the availability flag** (``gated__noavail``): 54's gated
   head with the gate's two availability inputs held at 1. A missing EUS
   stream is still a zero vector, so this removes the explicit flag, not all
   availability information (limitation 11 in PAPER_PACK).

``wle_only`` is re-trained here as a harness check: it must reproduce 54's
own ``wle_only`` OOF exactly.

Outputs in ``experiments/results/55_leads_screen/``: ``oof/``, ``scores.csv``
(3-seed ensemble and seed mean; all / eus / rectum / no_eus; subtype
per-class recall), ``versus.csv`` (ensemble minus reference, paired patient
bootstrap, Holm per task x population x metric over the family of
candidate-reference pairs).

    python -m experiments.src.55_leads_screen               # train + report
    python -m experiments.src.55_leads_screen --step report
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.data import patient_level_folds, patient_level_split
from cadsel.external_datasets import get_spec
from cadsel.fusion import FusionHead
from finetune_classifier import compute_classification_class_weights

e54 = importlib.import_module("experiments.src.54_fusion_operator_screen")
exp44, exp49 = e54.exp44, e54.exp49

OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "55_leads_screen"
N_AUG = 4
ALPHA, TEMP, INNER_K = 0.5, 2.0, 5
WLE, BOTH = ["WLE"], ["WLE", "EUS"]
# name: (modalities, fusion, loss, noavail, kd teacher)
CONDITIONS = {
    "wle_only": (WLE, "gated", "wce", False, None),
    "wle_kd_late": (WLE, "gated", "wce", False, "late"),
    "wle_kd_eus": (WLE, "gated", "wce", False, "eus"),
    "wle_only__bsm": (WLE, "gated", "bsm", False, None),
    "gated__bsm": (BOTH, "gated", "bsm", False, None),
    "gated__noavail": (BOTH, "gated", "wce", True, None),
}
# candidate -> reference, compared as 3-seed ensembles
VERSUS = {
    "wle_kd_late": "wle_only", "wle_kd_eus": "wle_only",
    "wle_only__bsm": "wle_only", "gated__bsm": "gated", "gated__noavail": "gated",
}


class ConstantFlags(nn.Module):
    """Wraps a fusion module so it always sees both streams flagged present."""

    def __init__(self, fuse: nn.Module) -> None:
        super().__init__()
        self.inner = fuse

    def forward(self, a, b, flags):
        return self.inner(a, b, torch.ones_like(flags))


def train_head(feats, mods, fusion, loss_kind, noavail, fit, sel, test, labels, n_classes, seed, fold,
               teacher: dict | None = None, predict: list | None = None):
    """54's ``train_head`` with a loss switch, the constant-flag gate and an
    optional distillation target. With every option off it is 54's function
    call for call, so it draws the same random numbers. Returns the test
    probabilities (and those for ``predict`` if given) and the select record."""
    torch.manual_seed(seed * 100 + fold)
    rng = np.random.default_rng(seed * 100 + fold)
    head = FusionHead({m: feats.dims[m] for m in mods}, n_classes, fusion=fusion, film=False,
                      modalities=mods).to(feats.device)
    if noavail:
        head.fuse = ConstantFlags(head.fuse)
    ytr = np.array([labels[k] for k in fit])
    weight = torch.tensor(compute_classification_class_weights(ytr, n_classes),
                          dtype=torch.float32, device=feats.device)
    prior = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    log_prior = torch.tensor(np.log(np.maximum(prior, 1) / prior.sum()), dtype=torch.float32,
                             device=feats.device)
    opt = torch.optim.AdamW(head.parameters(), lr=e54.LR, weight_decay=e54.WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    ysel = np.array([labels[k] for k in sel])
    sel_batch = feats.batch(sel, mods, False, rng)
    best, best_state = {"bal": -1.0, "epoch": 0}, None
    fit = np.array(fit)
    for epoch in range(e54.EPOCHS):
        head.train()
        keys = fit[rng.permutation(len(fit))]
        for start in range(0, len(fit), e54.BATCH):
            chunk = keys[start:start + e54.BATCH]
            y = torch.tensor([labels[k] for k in chunk], device=feats.device)
            logits = head(feats.batch(chunk, mods, True, rng))
            if loss_kind == "bsm":
                loss = F.cross_entropy(logits + log_prior, y)
            else:
                loss = F.cross_entropy(logits, y, weight=weight)
            if teacher is not None:
                has = [i for i, k in enumerate(chunk) if k in teacher]
                if has:
                    t = torch.tensor(np.stack([teacher[chunk[i]] for i in has]), dtype=torch.float32,
                                     device=feats.device)
                    t = torch.softmax(torch.log(t.clamp_min(1e-8)) / TEMP, dim=1)
                    s = F.log_softmax(logits[has] / TEMP, dim=1)
                    # mean over the batch, so patients without EUS dilute it as in CE
                    kd = F.kl_div(s, t, reduction="sum") / len(chunk)
                    loss = loss + ALPHA * TEMP ** 2 * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            pred = head(sel_batch).argmax(1).cpu().numpy()
        bal = e54.bal_acc(ysel, pred, n_classes)
        sched.step(bal)
        if bal > best["bal"]:
            best = {"bal": bal, "epoch": epoch + 1}
            best_state = copy.deepcopy(head.state_dict())
        if (epoch + 1) - best["epoch"] >= e54.PATIENCE:
            break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        probs = torch.softmax(head(feats.batch(test, mods, False, rng)).float(), 1).cpu().numpy()
        extra = (torch.softmax(head(feats.batch(predict, mods, False, rng)).float(), 1).cpu().numpy()
                 if predict else None)
    return probs, extra, {**best, "epochs_run": epoch + 1}


def cross_fitted_teachers(feats, fit, sel, labels, n_classes, seed, fold) -> dict:
    """Soft labels for the fit patients with EUS from heads that never saw them:
    {"late": {key: probs}, "eus": {key: probs}}."""
    fit = np.array(fit)
    y = np.array([labels[k] for k in fit])
    has_eus = np.array([k in feats.frames["EUS"] for k in fit])
    out = {"late": {}, "eus": {}}
    skf = StratifiedKFold(INNER_K, shuffle=True, random_state=seed * 100 + fold)
    for j, (tr, ho) in enumerate(skf.split(fit, y)):
        held = [k for k in fit[ho] if k in feats.frames["EUS"]]
        if not held:
            continue
        tseed = 10_000 + seed * 10 + j
        tr_w = list(fit[tr])
        tr_e = [k for k in fit[tr] if k in feats.frames["EUS"]]
        sel_e = [k for k in sel if k in feats.frames["EUS"]]
        pw, _, _ = train_head(feats, WLE, "gated", "wce", False, tr_w, sel, held, labels, n_classes,
                              tseed, fold)
        pe, _, _ = train_head(feats, ["EUS"], "gated", "wce", False, tr_e, sel_e, held, labels, n_classes,
                              tseed, fold)
        for k, a, b in zip(held, pw, pe):
            out["eus"][k] = b
            out["late"][k] = (a + b) / 2
    assert len(out["eus"]) == int(has_eus.sum())
    return out


def train(conditions, tasks, seeds, device) -> None:
    spec = get_spec("cadsel")
    samples = spec.manifest()
    feats = e54.Features(e54.cache_path(N_AUG), device)
    subtype = {s.patient_key: s.subtype for s in samples}
    (OUT_DIR / "oof").mkdir(parents=True, exist_ok=True)
    for task in tasks:
        classes = spec.classes(task)
        labels = {k: classes.index(spec.label_of(st, task)) for k, st in subtype.items()}
        for seed in seeds:
            folds = patient_level_folds(samples, n_folds=e54.N_FOLDS, seed=seed, strata_key=spec.strata_key)
            splits = []
            for k, (outer_train, test) in enumerate(folds):
                fit, sel = patient_level_split(outer_train, val_fraction=e54.INNER, seed=seed + 1000 + k,
                                               strata_key=spec.strata_key)
                splits.append([sorted({s.patient_key for s in part}) for part in (fit, sel, test)])
            teachers: dict[int, dict] = {}
            for cond in conditions:
                path = OUT_DIR / "oof" / f"{cond}__{task}__s{seed}.npz"
                if path.exists():
                    continue
                mods, fusion, loss_kind, noavail, kd = CONDITIONS[cond]
                has = lambda p: any(p in feats.frames[m] for m in mods)   # noqa: E731
                t0, rows, info = time.time(), [], []
                for k, (fit, sel, test) in enumerate(splits):
                    fit, sel, test = ([p for p in part if has(p)] for part in (fit, sel, test))
                    teacher = None
                    if kd is not None:
                        if k not in teachers:
                            teachers[k] = cross_fitted_teachers(feats, fit, sel, labels, len(classes), seed, k)
                        teacher = teachers[k][kd]
                    probs, _, best = train_head(feats, mods, fusion, loss_kind, noavail, fit, sel, test,
                                                labels, len(classes), seed, k, teacher=teacher)
                    rows += [(p, k, labels[p], pr) for p, pr in zip(test, probs)]
                    info.append({"fold": k, **best, "n_teacher": len(teacher) if teacher else 0})
                keys = np.array([r[0] for r in rows])
                np.savez(path, patient_key=keys, fold=np.array([r[1] for r in rows]),
                         y=np.array([r[2] for r in rows]), probs=np.stack([r[3] for r in rows]),
                         paired=np.array([all(p in feats.frames[m] for m in BOTH) for p in keys]))
                path.with_suffix(".json").write_text(json.dumps(info))
                y, pr = np.array([r[2] for r in rows]), np.stack([r[3] for r in rows])
                print(f"[{task} s{seed}] {cond:15s} bal={e54.bal_acc(y, pr.argmax(1), len(classes)):.4f} "
                      f"epochs={[i['epochs_run'] for i in info]} ({time.time() - t0:.0f}s)", flush=True)
                if cond == "wle_only":
                    ref = np.load(e54.OUT_DIR / "oof" / f"wle_only__{task}__s{seed}.npz")
                    same = (np.array_equal(ref["patient_key"], keys)
                            and np.allclose(ref["probs"], pr, atol=1e-6))
                    print(f"    harness check vs 54 wle_only: {'IDENTICAL' if same else 'DIFFERS'}", flush=True)


def load(cond: str, task: str, seed: int) -> dict | None:
    path = OUT_DIR / "oof" / f"{cond}__{task}__s{seed}.npz"
    if not path.exists():
        path = e54.OUT_DIR / "oof" / f"{cond}__{task}__s{seed}.npz"      # 54's references
    if not path.exists():
        return None
    d = np.load(path)
    order = np.argsort(d["patient_key"])
    return {k: d[k][order] for k in ("patient_key", "y", "probs", "paired")}


def ensemble(cond: str, task: str) -> dict | None:
    runs = [load(cond, task, s) for s in e54.SEEDS]
    if any(r is None for r in runs):
        return None
    assert all(np.array_equal(r["patient_key"], runs[0]["patient_key"]) for r in runs)
    return {**runs[0], "probs": np.mean([r["probs"] for r in runs], axis=0), "seeds": runs}


def pop_mask(pop: str, r: dict, meta: dict) -> np.ndarray:
    if pop == "no_eus":
        return ~r["paired"]
    return exp49.population_mask(pop, r["patient_key"], r["paired"], meta)


POPS = ("all", "eus", "rectum", "no_eus")


def report() -> None:
    meta = exp49.load_metadata()
    spec = get_spec("cadsel")
    scores, versus = [], []
    for task in ("binary", "subtype"):
        classes = spec.classes(task)
        n = len(classes)
        names = sorted(set(CONDITIONS) | set(VERSUS.values()))
        ens = {c: e for c in names if (e := ensemble(c, task)) is not None}
        for cond, r in ens.items():
            for pop in POPS:
                m = pop_mask(pop, r, meta)
                y, pr = r["y"][m], r["probs"][m]
                if len(np.unique(y)) < 2:
                    continue
                idx = exp44.boot_indices(y, np.random.default_rng(0))
                row = exp49.score_row(y, pr, idx, n)
                seed_bal = [e54.bal_acc(s["y"][m], s["probs"][m].argmax(1), n) for s in r["seeds"]]
                out = {"task": task, "condition": cond, "population": pop, "n": int(m.sum()),
                       "ens_bal": row["bal"], "ens_bal_lo": row["bal_lo"], "ens_bal_hi": row["bal_hi"],
                       "ens_auroc": row.get("auroc"), "ens_macro_f1": row.get("macro_f1"),
                       "seed_mean_bal": float(np.mean(seed_bal))}
                pred = pr.argmax(1)
                for c, name in enumerate(classes):
                    out[f"recall_{name}"] = float((pred[y == c] == c).mean()) if (y == c).any() else None
                scores.append(out)
        for pop in POPS:
            for metric in (("bal", "auroc") if n == 2 else ("bal",)):
                panel = []
                for cand, ref in VERSUS.items():
                    if cand not in ens or ref not in ens:
                        continue
                    a, b = ens[cand], ens[ref]
                    assert np.array_equal(a["patient_key"], b["patient_key"])
                    m = pop_mask(pop, a, meta)
                    y = a["y"][m]
                    if len(np.unique(y)) < 2:
                        continue
                    idx = exp44.boot_indices(y, np.random.default_rng(0))
                    if metric == "bal":
                        bc = exp49.boot_bal(y, a["probs"][m].argmax(1), idx, n)
                        br = exp49.boot_bal(y, b["probs"][m].argmax(1), idx, n)
                    else:
                        bc = exp49.boot_auroc(y, a["probs"][m][:, 0], idx)
                        br = exp49.boot_auroc(y, b["probs"][m][:, 0], idx)
                    d, lo, hi, p = exp49.delta(bc, br)
                    panel.append({"task": task, "population": pop, "n": int(m.sum()), "metric": metric,
                                  "candidate": cand, "reference": ref, "delta": d, "lo": lo, "hi": hi, "p": p})
                for row, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                    row["p_holm"] = ph
                versus += panel
    for name, rows in (("scores", scores), ("versus", versus)):
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with (OUT_DIR / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {OUT_DIR / f'{name}.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--step", choices=["train", "report", "all"], default="all")
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--tasks", default="binary,subtype")
    p.add_argument("--seeds", default=",".join(map(str, e54.SEEDS)))
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.step in ("train", "all"):
        train(a.conditions.split(","), a.tasks.split(","), [int(s) for s in a.seeds.split(",")], device)
    if a.step in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
