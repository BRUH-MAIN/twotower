"""Experiment 116: TUSA as the fine-tuned EUS tower (Claude, session pair-views, 2026-12-18).

Why: in 67's frozen screen TUSA beat USFM on EUS-only binary AUROC (0.847 vs 0.693) and on rectal balanced
accuracy in the gated two-tower (0.740 vs 0.655, Holm 0.024); the two-tower AUROC gain was not significant.
Here TUSA becomes a trainable 34 tower (``tusa_swin`` in cadsel/joint_fusion_model.py) with the headline recipe.

Steps:
  ref     (laptop) 67's cached eval-view TUSA features (view 0 of tusa__gutcore_wle__lesioncrop__v4.npz), keyed
          by patient and file name so another copy of the images (the cluster's Images/Full) can be matched
  checks  (GPU) B2, before any training:
          identity  USFM and GutCore towers, and the GutCore + USFM two-tower, built by the code before this change
                    (--before: that commit's joint_fusion_model.py) and now: same weights, same outputs (exactly)
          cosine    tusa_swin on 34's eval input (lesion crop -> 224 px -> ImageNet normalisation, autocast) vs 67's
                    cached features (crop -> 128 px directly). Median below 0.98 = STOP. Control: the same tower fed
                    67's single 128 px resize, which should match the cache up to fp16 noise
          bn_grads  one training step of the EUS-only and the GutCore + TUSA models: the latent BatchNorm's running
                    statistics do not change, only the intended layers receive gradients or change
          Exit code 1 if anything fails; "CHECKS PASS" / "CHECKS FAIL" on the last line.
  report  (laptop, after 41 rescoring) B4 with 63's compare (3-seed ensembles, paired class-stratified patient
          bootstrap, Holm within population x metric):
          two_tower  TUSA two-tower vs USFM two-tower, and vs GutCore WLE alone; all, EUS patients, rectal
          eus_only   TUSA vs USFM, EUS-only models; EUS patients, rectal EUS patients
          Primary (fixed): all-patient AUROC, TUSA vs USFM two-tower. If it is not significant, USFM stays the
          headline EUS tower. Everything else is secondary.

    python -m experiments.src.116_tusa_tower ref --out external_data/116_tusa_tower/tusa_eval_view.npz
    python -m experiments.src.116_tusa_tower checks --before OLD_joint_fusion_model.py --ref ... --out DIR
    python -m experiments.src.116_tusa_tower report
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cadsel.config import PROJECT_ROOT
from cadsel.external_datasets import get_spec
from cadsel.joint_fusion_data import _lesion_crop

OUT = PROJECT_ROOT / "experiments/results/116_tusa_tower"
CACHE67 = PROJECT_ROOT / "external_data/lead-us-weights/tusa__gutcore_wle__lesioncrop__v4.npz"
SEEDS = (42, 123, 7)
CFG = "freeze-partial__fusion-gated__loss-weighted_ce__moddrop0.3__mf4__ep100__es20__lesioncrop__nested0.2"
# report sources: exact run names (41's oof/) and the 51 condition each must fall under
RUNS = {
    "tusa_2t": ("joint_gutcore_vitl14__binary__" + CFG + "__eus-tusa_swin__warmstart__keep1", "mixed_tusa_swin"),
    "usfm_2t": ("joint_gutcore_vitl14__binary__" + CFG + "__eus-usfm_vitb16__warmstart__keep1", "mixed_usfm_vitb16"),
    "gutcore_wle": ("joint_gutcore_vitl14__binary__" + CFG + "__mod-WLE", "wle_model"),
    "tusa_eus": ("joint_tusa_swin__binary__" + CFG + "__mod-EUS", "eus_model"),
    "usfm_eus": ("joint_usfm_vitb16__binary__" + CFG + "__mod-EUS", "eus_model"),
}
TRAINED_HERE = ("tusa_2t", "tusa_eus")
COSINE_STOP = 0.98


def frame_key(s) -> str:
    return f"{s.patient_key}|{Path(s.image).name}"


def eus_frames():
    return [s for s in get_spec("cadsel").manifest() if s.modality == "EUS"]


# ---------------------------------------------------------------------------
# ref (laptop)
# ---------------------------------------------------------------------------
def ref(out: Path) -> None:
    frames = sorted(eus_frames(), key=lambda s: s.image)      # 67's extraction order
    with np.load(CACHE67, allow_pickle=False) as d:
        feats, patients = d["EUS_feats"], d["EUS_patient"]
    if not np.array_equal(patients, [s.patient_key for s in frames]):
        raise SystemExit("67's TUSA cache does not follow this manifest's frame order")
    keys = np.array([frame_key(s) for s in frames])
    assert len(set(keys.tolist())) == len(keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, keys=keys, feats=feats[:, 0])                  # view 0 = eval view (plain resize)
    print(f"ref: {len(keys)} EUS frames x {feats.shape[-1]} -> {out}")


# ---------------------------------------------------------------------------
# checks (GPU)
# ---------------------------------------------------------------------------
def load_before(path: Path):
    spec = importlib.util.spec_from_file_location("cadsel._joint_fusion_model_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert not hasattr(module, "_build_tusa_tower"), f"{path} already has the TUSA tower"
    return module


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


@torch.no_grad()
def check_identity(before, device) -> list[dict]:
    from cadsel import joint_fusion_model as now
    rows = []
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 3, 224, 224, generator=g).to(device)
    for backbone in ("usfm_vitb16", "gutcore_vitl14"):
        towers = []
        for module in (before, now):
            torch.manual_seed(0)
            towers.append(module.build_tower(backbone, "partial").to(device).eval())
        sd = [t.state_dict() for t in towers]
        same_state = sd[0].keys() == sd[1].keys() and all(torch.equal(sd[0][k], sd[1][k]) for k in sd[0])
        same_trainable = ([n for n, p in towers[0].named_parameters() if p.requires_grad]
                          == [n for n, p in towers[1].named_parameters() if p.requires_grad])
        d32 = max_diff(towers[0](x), towers[1](x))
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            d16 = max_diff(towers[0](x), towers[1](x))
        rows.append({"check": "identity", "what": backbone, "same_state": same_state,
                     "same_trainable": same_trainable, "max_abs_diff_fp32": d32, "max_abs_diff_autocast": d16,
                     "pass": same_state and same_trainable and d32 == 0 and d16 == 0})
        del towers
        torch.cuda.empty_cache()
    models = []
    for module in (before, now):
        torch.manual_seed(0)
        models.append(module.JointTwoTowerModel(2, backbone="gutcore_vitl14", freeze="partial", fusion="gated",
                                                tower_backbones={"EUS": "usfm_vitb16"}).to(device).eval())
    images = {m: torch.randn(2, 4, 3, 224, 224, generator=g).to(device) for m in ("WLE", "EUS")}
    masks = {"WLE": torch.ones(2, 4, device=device), "EUS": torch.tensor([[1., 1, 0, 0], [1, 1, 1, 1]], device=device)}
    sd = [m.state_dict() for m in models]
    same_state = sd[0].keys() == sd[1].keys() and all(torch.equal(sd[0][k], sd[1][k]) for k in sd[0])
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        d16 = max_diff(models[0](images, masks), models[1](images, masks))
    d32 = max_diff(models[0](images, masks), models[1](images, masks))
    rows.append({"check": "identity", "what": "two-tower gutcore_vitl14 + usfm_vitb16", "same_state": same_state,
                 "same_trainable": True, "max_abs_diff_fp32": d32, "max_abs_diff_autocast": d16,
                 "pass": same_state and d32 == 0 and d16 == 0})
    del models
    torch.cuda.empty_cache()
    return rows


class EvalFrames(Dataset):
    """Each EUS frame as 34 evaluates it (lesion crop, Resize to img_size; uint8 CHW)."""

    def __init__(self, frames, img_size):
        self.frames, self.tf = frames, T.Resize((img_size, img_size))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        s = self.frames[i]
        with Image.open(s.image) as im0:
            im = _lesion_crop(im0.convert("RGB"), s)
        return torch.from_numpy(np.asarray(self.tf(im), dtype=np.uint8).transpose(2, 0, 1).copy())


@torch.no_grad()
def check_cosine(ref_path: Path, device, workers: int, out: Path) -> list[dict]:
    from cadsel.joint_fusion_model import build_tower, tower_normalizers
    with np.load(ref_path, allow_pickle=False) as d:
        ref_keys, ref_feats = d["keys"].tolist(), d["feats"].astype(np.float32)
    frames = eus_frames()
    pos = {k: i for i, k in enumerate(ref_keys)}
    keys = [frame_key(s) for s in frames]
    if sorted(keys) != sorted(ref_keys):
        raise SystemExit(f"EUS frames differ from the reference: {len(set(keys) ^ set(ref_keys))} unmatched")
    target = torch.from_numpy(ref_feats[[pos[k] for k in keys]])
    tower = build_tower("tusa_swin", "partial").to(device).eval()
    norm = tower_normalizers("tusa_swin", ["EUS"])["EUS"]
    rows, sims = [], {}
    for path, size in (("via224_34", 224), ("direct128_67", 128)):
        feats = []
        for batch in DataLoader(EvalFrames(frames, size), batch_size=32, num_workers=workers):
            x = norm(batch.to(device).float())
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                feats.append(tower(x).float().cpu())
        cos = F.cosine_similarity(torch.cat(feats), target, dim=1).numpy()
        sims[path] = cos
        rows.append({"check": "cosine", "what": path, "n_frames": len(cos), "median": float(np.median(cos)),
                     "mean": float(cos.mean()), "p05": float(np.percentile(cos, 5)), "min": float(cos.min()),
                     "frac_ge_0.98": float((cos >= COSINE_STOP).mean()),
                     "pass": bool(np.median(cos) >= COSINE_STOP) if path == "via224_34" else True})
        print(f"cosine {path}: median {np.median(cos):.4f}, mean {cos.mean():.4f}, 5th pct "
              f"{np.percentile(cos, 5):.4f}, min {cos.min():.4f}", flush=True)
    np.savez(out / "cosine_per_frame.npz", keys=np.array(keys), **sims)
    return rows


def check_bn_grads(device) -> list[dict]:
    from cadsel.joint_fusion_model import JointTwoTowerModel
    rows = []
    tusa_parts = ("backbones.EUS.vit.layers4.", "backbones.EUS.vit.layers4c.", "backbones.EUS.head.")
    gutcore_parts = tuple(f"backbones.WLE.blocks.{i}." for i in range(20, 24)) + ("backbones.WLE.norm.",)
    for what, kwargs, parts in (
            ("eus_only tusa_swin", dict(backbone="tusa_swin", modalities=["EUS"]), tusa_parts),
            ("two-tower gutcore_vitl14 + tusa_swin",
             dict(backbone="gutcore_vitl14", tower_backbones={"EUS": "tusa_swin"}), tusa_parts + gutcore_parts)):
        torch.manual_seed(0)
        model = JointTwoTowerModel(2, freeze="partial", fusion="gated", **kwargs).to(device)
        model.train()
        bn = model.backbones["EUS"].head[1]
        intended = {n for n, _ in model.named_parameters() if n.startswith(parts + ("head.",))}
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        stats0 = {k: v.clone() for k, v in bn.state_dict().items() if "running" in k or "num_batches" in k}
        params0 = {n: p.detach().clone() for n, p in model.named_parameters()}
        running = sorted(n for n, _ in model.backbones["EUS"].named_buffers() if "running" in n)
        g = torch.Generator().manual_seed(1)
        images = {m: torch.randn(4, 4, 3, 224, 224, generator=g).to(device) for m in model.modalities}
        masks = {m: torch.ones(4, 4, device=device) for m in model.modalities}
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            loss = F.cross_entropy(model(images, masks), torch.tensor([0, 1, 0, 1], device=device))
        scaler.scale(loss).backward()
        with_grad = {n for n, p in model.named_parameters() if p.grad is not None and bool(p.grad.abs().sum() > 0)}
        scaler.step(opt)
        scaler.update()
        changed = {n for n, p in model.named_parameters() if not torch.equal(p.detach(), params0[n])}
        tower_intended = {n for n in intended if n.startswith(parts)}
        stats_same = all(torch.equal(v, bn.state_dict()[k]) for k, v in stats0.items())
        row = {"check": "bn_grads", "what": what, "bn_eval_in_train": not bn.training,
               "running_stat_buffers": ";".join(running), "bn_stats_unchanged": stats_same,
               "trainable_eq_intended": trainable == intended, "n_trainable": len(trainable),
               "grads_outside_intended": len(with_grad - intended), "changed_outside_intended": len(changed - intended),
               "tower_params_without_grad": len(tower_intended - with_grad),
               "tower_params_unchanged": len(tower_intended - changed),
               "head_params_without_grad": len({n for n in intended - tower_intended} - with_grad)}
        row["pass"] = (row["bn_eval_in_train"] and stats_same and row["trainable_eq_intended"]
                       and not row["grads_outside_intended"] and not row["changed_outside_intended"]
                       and not row["tower_params_without_grad"] and not row["tower_params_unchanged"]
                       and running == ["head.1.running_mean", "head.1.running_var"])
        rows.append(row)
        print(f"bn_grads {what}: {row}", flush=True)
        del model, opt
        torch.cuda.empty_cache()
    return rows


def checks(before: Path, ref_path: Path, out: Path, device, workers: int) -> int:
    e63 = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    out.mkdir(parents=True, exist_ok=True)
    rows = check_identity(load_before(before), device)
    for r in rows:
        print(f"identity {r['what']}: {r}", flush=True)
    rows += check_cosine(ref_path, device, workers, out)
    rows += check_bn_grads(device)
    e63.write_csv(out / "checks.csv", rows)
    failed = [f"{r['check']} {r['what']}" for r in rows if not r["pass"]]
    stop = any(r["check"] == "cosine" and not r["pass"] for r in rows)
    print("CHECKS PASS" if not failed else f"CHECKS FAIL{' (STOP: cosine median below 0.98)' if stop else ''}: "
          f"{failed}", flush=True)
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# report (laptop)
# ---------------------------------------------------------------------------
def report() -> None:
    e63 = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    e114 = importlib.import_module("experiments.src.114_pair_views")
    e44, e49 = e63.e44, e63.e49
    if (OUT / "two_tower" / "versus.csv").exists():
        raise SystemExit(f"{OUT / 'two_tower'} exists: never overwrite a result folder")
    oof_dir = e51.exp42.OOF_DIR
    # run JSONs: cluster_runs first. The laptop's joint_fusion_runs holds a different USFM EUS-only training
    # under the same names; 41's oof/ (and the USFM two-tower's warm start) are the cluster's (checked 12-18)
    run_dirs = tuple(reversed(e114.RUN_DIRS))
    runs, rescore, epochs = {}, [], []
    for arm, (stem, cond) in RUNS.items():
        m = e51.exp42.RUN_RE.match(f"{stem}__s42")
        found = next((c for c, rx in e51.CONDITIONS.items() if re.search(rx, m["config"])), None)
        if found != cond:
            raise SystemExit(f"{stem}: 51 files it under {found}, expected {cond}")
        runs[arm] = {}
        for seed in SEEDS:
            name = f"{stem}__s{seed}"
            with np.load(oof_dir / f"{name}.npz", allow_pickle=False) as d:
                order = np.argsort(d["patient_key"])
                runs[arm][seed] = {k: d[k][order] for k in d.files}
            worst = e114.recorded_check(name, runs[arm][seed], run_dirs)
            rescore.append({"arm": arm, "seed": seed, "run_name": name, "max_abs_bal_minus_recorded": worst})
            print(f"41 vs recorded: {arm:12s} s{seed:<4d} max |bal - recorded| = {worst:.6f}", flush=True)
            if arm in TRAINED_HERE:
                for f in e114.run_json(name, run_dirs)["folds"]:
                    epochs.append({"arm": arm, "seed": seed, "fold": f["fold"], "best_epoch": f["best"]["epoch"],
                                   "epochs_run": len(f["history"]), "select_bal": f["best"]["bal"],
                                   "peak_mem_gb": f.get("peak_mem_gb"), "elapsed_sec": f.get("elapsed_sec")})
    if any(r["max_abs_bal_minus_recorded"] for r in rescore if r["arm"] in TRAINED_HERE):
        raise SystemExit("41 does not reproduce every recorded fold score of the TUSA runs")
    OUT.mkdir(parents=True, exist_ok=True)
    e63.write_csv(OUT / "rescore_check.csv", rescore)
    e63.write_csv(OUT / "epochs.csv", epochs)

    def source(arm, ref_arm):
        def get(seed):
            run, ref = runs[arm][seed], runs[ref_arm][seed]
            for k in ("patient_key", "fold", "y"):
                if not np.array_equal(run[k], ref[k]):
                    raise ValueError(f"{arm} s{seed}: {k} differs from {ref_arm}")
            # paired (has both modalities) from the two-tower reference: a WLE-only run marks every patient paired
            return {"patient_key": run["patient_key"], "fold": run["fold"], "y": run["y"], "paired": ref["paired"],
                    "probs": run["probs_fused"]}
        return get

    panels = {
        "two_tower": ({a: source(a, "usfm_2t") for a in ("tusa_2t", "usfm_2t", "gutcore_wle")},
                      [("tusa_2t", "usfm_2t"), ("tusa_2t", "gutcore_wle")], ("all", "eus", "rectum")),
        "eus_only": ({a: source(a, "usfm_eus") for a in ("tusa_eus", "usfm_eus")},
                     [("tusa_eus", "usfm_eus")], ("eus", "rectum")),
    }
    for panel, (sources, contrasts, pops) in panels.items():
        e63.compare(OUT / panel, "binary", sources, contrasts, populations=pops)

    meta = e49.load_metadata()
    per_seed = []
    for panel, (sources, _, pops) in panels.items():
        for arm, get in sources.items():
            for seed in SEEDS:
                run = get(seed)
                for pop in pops:
                    m = e49.population_mask(pop, run["patient_key"], run["paired"], meta)
                    y, p = run["y"][m], run["probs"][m]
                    per_seed.append({"panel": panel, "arm": arm, "seed": seed, "population": pop, "n": int(m.sum()),
                                     "auroc": e44.auroc(y, p), "bal": e44.bal_acc(y, p.argmax(1), 2)})
    e63.write_csv(OUT / "per_seed.csv", per_seed)

    import csv
    with (OUT / "two_tower" / "versus.csv").open() as fh:
        primary = next(r for r in csv.DictReader(fh) if r["population"] == "all" and r["metric"] == "auroc"
                       and r["method"] == "tusa_2t" and r["reference"] == "usfm_2t")
    delta, lo, hi, p = (float(primary[k]) for k in ("delta", "lo", "hi", "p"))
    print(f"PRIMARY all-patient AUROC, TUSA vs USFM two-tower: {float(primary['score']):.3f} vs "
          f"{float(primary['ref_score']):.3f}, delta {delta:+.3f} [{lo:+.3f}, {hi:+.3f}], p {p:.3g} "
          f"(Holm over the panel's 2 contrasts {float(primary['p_holm']):.3g})", flush=True)
    if p < 0.05 and lo > 0:
        verdict = ("READING: TUSA two-tower beats the USFM two-tower on all-patient AUROC. TUSA was picked from "
                   "several ultrasound encoders screened on these same patients (67), so the gain may be optimistic.")
    elif p < 0.05 and hi < 0:
        verdict = "READING: TUSA two-tower is worse than the USFM two-tower on all-patient AUROC; USFM stays."
    else:
        verdict = ("READING: the primary contrast is not significant: USFM stays the headline EUS tower. (TUSA was "
                   "picked from several ultrasound encoders screened on these same patients (67), so even a gain "
                   "would have been optimistic.)")
    print(verdict, flush=True)
    (OUT / "reading.txt").write_text(verdict + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("ref", "checks", "report"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--before", type=Path, help="checks: joint_fusion_model.py from before the TUSA tower")
    p.add_argument("--ref", type=Path, help="checks: the ref step's npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()
    if args.step == "ref":
        ref(args.out or PROJECT_ROOT / "external_data/116_tusa_tower/tusa_eval_view.npz")
    elif args.step == "checks":
        if not (args.before and args.ref):
            raise SystemExit("checks needs --before and --ref")
        sys.exit(checks(args.before, args.ref, args.out or OUT / "checks", torch.device(args.device),
                        args.num_workers))
    else:
        report()


if __name__ == "__main__":
    main()
