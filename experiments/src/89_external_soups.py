"""Held-out-centre weight soups (weight-editing lead 3, 2026-12-07, Claude).

User: "start a new research on our project, mainly with the field of model weight editing";
lead 3 of the weight-editing scan (HANDOFF, logs/weight-editing-2026-12-06/).

In the Centre 1 -> Centres 2-6 runs (34 --external-test-centres, tag __ext-C2-6) the three seeds
train on the same pool (Centre 1) and are tested on the same 104 patients, so averaging their
weights cannot put a test patient into training. (Within the 5-fold CV it would: the outer folds
depend on the seed, cadsel/data.py.) Every seed fine-tunes the same pretrained towers (the last 4
blocks), but its attention pools, encoders and fusion head start from a seed-specific random init,
where averaging is meaningless. So only the backbones are averaged and each seed keeps its own head:

  own    seed s's model as trained; it must reproduce 34's recorded test balanced accuracy exactly
  soup   uniform soup (Wortsman et al., ICML 2022): the mean of the three seeds' backbones, with
         seed s's head
  stock  Model Stock (Jang et al., ECCV 2024): per backbone tensor, w = t * mean_s(w_s) + (1 - t) * w_0,
         w_0 the pretrained weights, t = N cos / (1 + (N - 1) cos) with cos the mean pairwise cosine
         of the updates w_s - w_0 (t clipped to [0, 1]); with seed s's head

Backbone parameters equal across the seeds (the frozen blocks) must equal the pretrained weights
of a freshly built model, or it stops; float buffers (BatchNorm statistics in CNN towers) are
averaged uniformly in both soups; integer buffers stay seed s's. Nothing is tuned: no select split
is clean here (each seed's select split is in the other seeds' fit sets), so the comparison is
fixed in advance: soup vs own and stock vs own, each as a 3-seed ensemble (63's compare averages
the seeds: the three heads on the averaged backbone vs the three original models), for the GutCore
WLE model, the USFM EUS model and their warm-started two-tower (Holm over the six contrasts of a
task). Centres 2-6 hold 3 NET G2 patients, so subtype grade results are descriptive.

    # GPU, where the checkpoints are (a run directory per --runs-dir; searched in order)
    python -m experiments.src.89_external_soups --runs-dir DIR [--runs-dir DIR] [--num-workers 1] [--device cuda]
    # anywhere with the oof/ archives: paired bootstrap, all and rectal patients
    python -m experiments.src.89_external_soups --report
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from cadsel.config import PROJECT_ROOT
from cadsel.joint_fusion_model import JointTwoTowerModel, model_normalizers

e41 = importlib.import_module("experiments.src.41_two_tower_ablation_bargraphs")
screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
OUT = PROJECT_ROOT / "experiments/results/89_external_soups"
SEEDS = (42, 123, 7)
TASKS = ("binary", "subtype")
ARMS = ("own", "soup", "stock")
CONFIG = "freeze-partial__fusion-gated__loss-weighted_ce__moddrop0.3__mf4__ep100__es20__lesioncrop__nested0.2"
FAMILIES = {   # name -> run name with {wle}, {eus}, {task}, {config}, {seed}
    "wle": "joint_{wle}__{task}__{config}__ext-C2-6__mod-WLE__s{seed}",
    "eus": "joint_{eus}__{task}__{config}__ext-C2-6__mod-EUS__s{seed}",
    "mixed": "joint_{wle}__{task}__{config}__ext-C2-6__eus-{eus}__warmstart__keep1__s{seed}",
}


def build_model(ck: dict, n_classes: int) -> JointTwoTowerModel:
    """As 41 builds it for rescoring; the backbones come out with their pretrained weights."""
    return JointTwoTowerModel(n_classes, backbone=ck.get("backbone", "efficientnet_b0"), freeze=ck["freeze"],
                              fusion=ck["fusion"], modality_dropout=ck["modality_dropout"],
                              unfreeze_last_n=ck.get("unfreeze_last_n", 4), modalities=ck.get("modalities"),
                              aux_heads=ck.get("aux_heads", False), aux_detach=ck.get("aux_detach", False),
                              tower_backbones=ck.get("tower_backbones"), align_dim=ck.get("align_dim", 0),
                              film=ck.get("film", False), hierarchical=ck.get("hierarchical", False),
                              pool=ck.get("pool", "attention"))


def soups(states: list[dict], anchor: dict, params: set) -> tuple[dict, dict, dict]:
    """(uniform soup, Model Stock, {tensor: t}) over the ``backbones.`` tensors of ``states``.
    Integer buffers are left out (each seed keeps its own)."""
    uniform, stock, ts = {}, {}, {}
    names = sorted(k for k in anchor if k.startswith("backbones."))
    for s in states:
        if sorted(k for k in s if k.startswith("backbones.")) != names:
            raise ValueError("a seed's checkpoint has other backbone tensors than the freshly built model")
    n = len(states)
    for k in names:
        ws = [s[k] for s in states]
        w0 = anchor[k]
        if any(w.shape != w0.shape or w.dtype != w0.dtype for w in ws):
            raise ValueError(f"{k}: shape/dtype differs between the seeds or from the pretrained model")
        if not w0.is_floating_point():
            if k in params:
                raise ValueError(f"{k}: integer parameter")
            continue
        if k not in params:                       # float buffer: uniform mean in both soups
            uniform[k] = stock[k] = torch.stack([w.double() for w in ws]).mean(0).to(w0.dtype)
            continue
        if all(torch.equal(w, ws[0]) for w in ws[1:]):
            if not torch.equal(ws[0], w0):
                raise ValueError(f"{k}: identical in every seed but not the pretrained weights")
            continue                              # frozen: nothing to average
        mean = torch.stack([w.double() for w in ws]).mean(0)
        uniform[k] = mean.to(w0.dtype)
        deltas = [(w.double() - w0.double()).flatten() for w in ws]
        cos = [torch.nn.functional.cosine_similarity(deltas[i], deltas[j], dim=0).item()
               for i in range(n) for j in range(i + 1, n)]
        c = float(np.mean(cos))
        t = float(np.clip(n * c / (1 + (n - 1) * c), 0.0, 1.0)) if 1 + (n - 1) * c > 0 else 0.0
        ts[k] = t
        stock[k] = (t * mean + (1 - t) * w0.double()).to(w0.dtype)
    if not ts:
        raise ValueError("no backbone parameter differs between the seeds")
    return uniform, stock, ts


@torch.no_grad()
def predict(model, batches, normalizers, device) -> np.ndarray:
    """fp32 on 41's test batches, as 34's test pass and 41's rescoring (every modality present)."""
    out = []
    for images, masks in batches:
        x = e41._normalize_frames(images, normalizers, device)
        logits = model(x, {m: masks[m].to(device) for m in masks})
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def find_run(name: str, dirs: list[Path]) -> tuple[dict, Path]:
    for d in dirs:
        path = d / f"{name}.json"
        if path.exists():
            run = json.loads(path.read_text())
            if run["folds_done"] != run["n_splits"] or run["n_splits"] != 1:
                raise SystemExit(f"{name}: not a finished held-out-centre run")
            ck = d / name / "fold0_best.pt"
            if not ck.exists():
                raise SystemExit(f"{ck} missing")
            return run, ck
    raise SystemExit(f"{name}.json not in any --runs-dir")


def score_family(family: str, task: str, names: dict, dirs: list[Path], device, num_workers: int, out: Path):
    t0 = time.time()
    found = {s: find_run(names[s], dirs) for s in SEEDS}
    runs = {s: r for s, (r, _) in found.items()}
    first = runs[SEEDS[0]]
    for s, run in runs.items():
        for key in ("task", "external_test_centres", "img_size", "max_frames", "lesion_crop", "modalities",
                    "tower_backbones", "inner_val_fraction", "freeze", "unfreeze_last_n", "fusion", "pool"):
            if run.get(key) != first.get(key):
                raise SystemExit(f"{family} {task}: s{s} differs from s{SEEDS[0]} in {key}")
    spec, mods = e41._run_spec(first)
    classes = spec.classes(task)
    paired_keys = {smp.patient_key for smp in spec.manifest() if smp.modality == "EUS"}
    cks = {s: torch.load(path, map_location="cpu", weights_only=False) for s, (_, path) in found.items()}
    anchor_model = build_model(cks[SEEDS[0]], len(classes))
    anchor = {k: v.detach().clone() for k, v in anchor_model.state_dict().items()}
    params = {n for n, _ in anchor_model.named_parameters()}
    del anchor_model
    uniform, stock, ts = soups([cks[s]["model_state_dict"] for s in SEEDS], anchor, params)
    tv = np.array(list(ts.values()))
    print(f"  {family} {task}: {len(ts)} backbone parameter tensors differ between seeds; Model Stock t "
          f"mean {tv.mean():.3f} (min {tv.min():.3f}, max {tv.max():.3f})", flush=True)

    rows = {}
    for s in SEEDS:
        run = runs[s]
        inp = e41.build_fold_inputs(run, num_workers)[0]
        keys = np.array(inp["patient_keys"])
        y = np.array([classes.index(spec.label_of(st, task)) for st in inp["subtypes"]])
        normalizers = model_normalizers(run.get("tower_backbones") or {m: run["backbone"] for m in mods},
                                        spec.modality_stats())
        model = build_model(cks[s], len(classes)).to(device).eval()
        model.load_checkpoint_state(cks[s]["model_state_dict"])
        probs = {"own": predict(model, inp["batches"], normalizers, device)}
        recorded = run["folds"][0]["ablations"]["fused"]["unpaired"]["bal"]
        bal = e41.recorded_metrics(probs["own"].argmax(1), y, len(classes))["bal"]
        if abs(bal - recorded) > 1e-9:
            raise SystemExit(f"{names[s]}: rescored test bal {bal:.6f} != recorded {recorded:.6f}")
        for arm, soup in (("soup", uniform), ("stock", stock)):
            model.load_checkpoint_state(cks[s]["model_state_dict"])
            unexpected = model.load_state_dict(soup, strict=False).unexpected_keys
            if unexpected:
                raise ValueError(f"unexpected soup keys {unexpected[:3]}")
            probs[arm] = predict(model, inp["batches"], normalizers, device)
        order = np.argsort(keys)
        rows[s] = {"patient_key": keys[order], "y": y[order], **{a: p[order] for a, p in probs.items()}}
        scored = {a: e41.recorded_metrics(p.argmax(1), y, len(classes))["bal"] for a, p in probs.items()}
        print(f"    s{s}: test bal own {scored['own']:.4f} (= recorded), soup {scored['soup']:.4f}, "
              f"stock {scored['stock']:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ref = rows[SEEDS[0]]
    for s in SEEDS[1:]:
        if not (np.array_equal(rows[s]["patient_key"], ref["patient_key"]) and np.array_equal(rows[s]["y"], ref["y"])):
            raise SystemExit(f"{family} {task}: seeds cover different test patients")
    (out / "oof").mkdir(parents=True, exist_ok=True)
    path = out / "oof" / f"{family}__{task}.npz"
    np.savez_compressed(path, patient_key=ref["patient_key"], y=ref["y"],
                        paired=np.array([k in paired_keys for k in ref["patient_key"]]),
                        run_names=json.dumps(names), stock_t=json.dumps(ts),
                        **{f"probs_{a}_s{s}": rows[s][a] for s in SEEDS for a in ARMS})
    print(f"  {family} {task}: {len(ref['y'])} test patients -> {path} ({time.time() - t0:.0f}s)", flush=True)


def report(out: Path, tasks=TASKS) -> None:
    oof41 = e41.OUT_DIR / "oof"
    for task in tasks:
        data = {f: np.load(out / "oof" / f"{f}__{task}.npz") for f in FAMILIES}
        ref = data["wle"]
        keys = ref["patient_key"]
        for f, d in data.items():
            if not (np.array_equal(d["patient_key"], keys) and np.array_equal(d["y"], ref["y"])):
                raise ValueError(f"{f} {task}: other test patients than the WLE model")
            # the own arm must equal 41's rescoring of the same run, where 41's archive is here
            for s, name in zip(SEEDS, (json.loads(str(d["run_names"]))[str(s)] for s in SEEDS)):
                p41 = oof41 / f"{name}.npz"
                if p41.exists():
                    o = np.load(p41)
                    order = np.argsort(o["patient_key"])
                    if not (np.array_equal(o["patient_key"][order], keys)
                            and np.allclose(o["probs_fused"][order], d[f"probs_own_s{s}"], atol=1e-5)):
                        raise ValueError(f"{name}: own arm differs from 41's archive")

        def source(f, arm, s):
            d = data[f]
            return {"patient_key": keys, "fold": np.zeros(len(keys), int), "y": d["y"], "paired": d["paired"],
                    "probs": d[f"probs_{arm}_s{s}"]}

        sources = {f"{f}_{a}": (lambda s, f=f, a=a: source(f, a, s)) for f in FAMILIES for a in ARMS}
        contrasts = [(f"{f}_{a}", f"{f}_own") for f in FAMILIES for a in ("soup", "stock")]
        screen.compare(out / task, task, sources, contrasts, populations=("all", "rectum"),
                       recall_classes=("NET_G2",) if task == "subtype" else ())
        # single models: each seed's own model vs its head on each averaged backbone
        with open(out / task / "single_models.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["family", "arm", "seed", "n", "acc", "bal", "auroc"])
            for f, d in data.items():
                for a in ARMS:
                    for s in SEEDS:
                        m = e41.fold_metrics(d[f"probs_{a}_s{s}"], d["y"], task)
                        w.writerow([f, a, s, m["n"], f"{m['acc']:.4f}", f"{m['bal']:.4f}", f"{m['auroc']:.4f}"])
        print(f"wrote {out / task}/{{scores,versus,single_models}}.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, action="append",
                   help="directory holding <run>.json and <run>/fold0_best.pt; repeatable, searched in order "
                        "(default experiments/results/joint_fusion_runs)")
    p.add_argument("--wle-backbone", default="gutcore_vitl14")
    p.add_argument("--eus-backbone", default="usfm_vitb16")
    p.add_argument("--config", default=CONFIG, help="run-name middle (smoke tests only)")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        report(args.out, args.tasks)
        return
    dirs = args.runs_dir or [PROJECT_ROOT / "experiments/results/joint_fusion_runs"]
    device = torch.device(args.device)
    print(f"89: {len(args.families)} families x {len(args.tasks)} tasks x {len(SEEDS)} seeds on {device}", flush=True)
    for task in args.tasks:
        for family in args.families:
            names = {s: FAMILIES[family].format(wle=args.wle_backbone, eus=args.eus_backbone, task=task,
                                                 config=args.config, seed=s) for s in SEEDS}
            score_family(family, task, names, dirs, device, args.num_workers, args.out)
    print("89: done", flush=True)


if __name__ == "__main__":
    main()
