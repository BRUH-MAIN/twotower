"""Experiment 58 -- rescore trained runs on every frame (PAPER_PACK §12 item 5; 2026-11-28).

34 and 41 score a patient on ``max_frames`` (4) frames per modality, drawn
with replacement under a fixed seed, so a patient with 9 frames is judged on
at most 4 of them and one with 2 frames on duplicates. This rescores the
same checkpoints on every frame of each modality, once each, in a fixed
order (padded per batch and masked, which the attention pooling ignores).
Nothing else changes: the same fold checkpoints, test patients, lesion crop
and normalisation as 41's ``score_run``, which is reused as is.

Runs: the models in the paper's final comparisons (the DINOv3 WLE model, the
USFM / USF-MAE EUS models, the DINOv3 two-tower re-baseline, the mixed
two-towers of sets J and L), 3 seeds x 2 tasks each.

Two steps:
  * ``score`` (where the checkpoints are; the cluster): one OOF file per run,
    with 41's fields, in ``--out``.
  * ``report`` (laptop): ``versus.csv`` in ``experiments/results/58_all_frames/``,
    all frames minus 4 frames per condition as 3-seed ensembles, paired
    patient bootstrap, Holm over conditions per task x population x metric.

    python -m experiments.src.58_all_frames_rescore score --runs-dir RUNS --names names.txt --out DIR
    python -m experiments.src.58_all_frames_rescore report
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.data import patient_level_folds
from cadsel.joint_fusion_data import INPUT_VARIANTS, JointPatientDataset, _lesion_crop

e41 = importlib.import_module("experiments.src.41_two_tower_ablation_bargraphs")

OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "58_all_frames"
BATCH = 8


class AllFrames(Dataset):
    """Every frame of each of the run's modalities for one patient, sorted by
    file name, preprocessed exactly as ``JointPatientDataset._sample_modality``
    does at test time."""

    def __init__(self, ds: JointPatientDataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds.patient_keys)

    def __getitem__(self, i: int):
        key = self.ds.patient_keys[i]
        out = {}
        for m in self.ds.modalities:
            pool = sorted(self.ds.frames[key].get(m, []), key=lambda s: str(s.image))
            frames = []
            for s in pool:
                with Image.open(s.image) as im0:
                    im = im0.convert("RGB")
                if self.ds.input_variant is not None:
                    im = INPUT_VARIANTS[self.ds.input_variant](im, s)
                elif self.ds.lesion_crop:
                    im = _lesion_crop(im, s)
                frames.append(np.asarray(self.ds.transform(im), dtype=np.uint8))
            out[m] = np.stack(frames) if frames else np.zeros((0, self.ds.img_size, self.ds.img_size, 3), np.uint8)
        return out


def pad_collate(batch):
    images, masks = {}, {}
    for m in batch[0]:
        T = max(1, max(len(b[m]) for b in batch))
        H, W = batch[0][m].shape[1:3]
        x = np.zeros((len(batch), T, H, W, 3), np.uint8)
        k = np.zeros((len(batch), T), np.float32)
        for i, b in enumerate(batch):
            x[i, :len(b[m])] = b[m]
            k[i, :len(b[m])] = 1.0
        images[m] = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 1, 4, 2, 3)))
        masks[m] = torch.from_numpy(k)
    return images, masks


def build_all_frame_inputs(run: dict, num_workers: int) -> list[dict]:
    """41's ``build_fold_inputs`` with every frame instead of ``max_frames`` draws."""
    spec, mods = e41._run_spec(run)
    assert not run.get("paired_only") and not run.get("external_test_centres")
    samples = spec.manifest()
    folds = patient_level_folds(samples, n_folds=run["n_splits"], seed=run["seed"], strata_key=spec.strata_key)
    out = []
    for k, (_, test_samples) in enumerate(folds):
        test_samples = [s for s in test_samples if s.modality in mods]
        ds = JointPatientDataset(test_samples, run["task"], img_size=run["img_size"],
                                 max_frames=run["max_frames"], train=False, seed=run["seed"],
                                 lesion_crop=run.get("lesion_crop", False), bg_remove_prob=0.0,
                                 input_variant=run.get("input_variant"), modalities=mods,
                                 classes=spec.classes(run["task"]), label_of=spec.label_of)
        loader = DataLoader(AllFrames(ds), batch_size=BATCH, shuffle=False, collate_fn=pad_collate,
                            num_workers=num_workers)
        batches = list(loader)
        out.append({"patient_keys": list(ds.patient_keys),
                    "subtypes": [ds.subtype[key] for key in ds.patient_keys], "batches": batches})
        n_frames = sum(int(b[1][m].sum()) for b in batches for m in mods)
        print(f"    fold {k}: {len(ds)} test patients, {n_frames} frames", flush=True)
    return out


def score(runs_dir: Path, names: list[str], out: Path, num_workers: int) -> None:
    e41.RESULTS_DIR = runs_dir
    device = torch.device("cuda")
    out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads((runs_dir / f"{n}.json").read_text()) for n in names]
    groups = defaultdict(list)
    for run in runs:
        if (out / f"{run['run_name']}.npz").exists():
            continue
        key = (run["seed"], run["n_splits"], run["img_size"], run.get("lesion_crop", False),
               run.get("dataset", "cadsel"), tuple(run.get("modalities") or ()), run.get("input_variant"))
        groups[key].append(run)
    for key, group in groups.items():
        t0 = time.time()
        print(f"seed {key[0]} modalities {key[5] or 'both'}: {len(group)} run(s)", flush=True)
        inputs = build_all_frame_inputs(group[0], num_workers)
        print(f"  inputs built ({time.time() - t0:.0f}s)", flush=True)
        for run in group:
            pred = e41.score_run(run, inputs, device)
            gaps = []
            for f in run["folds"]:
                sel = pred["fold"] == f["fold"]
                m = e41.fold_metrics(pred["probs_fused"][sel], pred["y"][sel], run["task"])
                gaps.append(m["bal"] - f["ablations"]["fused"]["unpaired"]["bal"])
            print(f"  {run['run_name'][:70]:70s} all-frames minus recorded fold bal: "
                  f"mean {np.mean(gaps):+.4f}, range [{min(gaps):+.4f}, {max(gaps):+.4f}]", flush=True)
            np.savez_compressed(out / f"{run['run_name']}.npz", **pred)
        del inputs


def report() -> None:
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    exp49, exp44, exp42 = e51.exp49, e51.exp44, e51.exp42
    meta = exp49.load_metadata()
    # patients with EUS frames (a single-modality run's ``paired`` marks every patient it scores)
    from cadsel.external_datasets import get_spec
    has_eus = {s.patient_key for s in get_spec("cadsel").manifest() if s.modality == "EUS"}
    four, every = defaultdict(dict), defaultdict(dict)
    for path in sorted((OUT_DIR / "oof").glob("*.npz")):
        m = exp42.RUN_RE.match(path.stem)
        cond = next((c for c, rx in e51.CONDITIONS.items() if re.search(rx, m["config"])), None)
        key = (cond, m["backbone"], m["task"])
        for store, p in ((every, path), (four, exp42.OOF_DIR / path.name)):
            d = np.load(p)
            order = np.argsort(d["patient_key"])
            store[key][int(m["seed"])] = {k: d[k][order] for k in d.files}
    rows = []
    for task in exp49.TASKS:
        n = 2 if task == "binary" else 5
        for pop in ("all", "eus", "rectum"):
            for metric in (("bal", "auroc") if n == 2 else ("bal",)):
                panel = []
                for key in sorted(k for k in every if k[2] == task):
                    a, b = e51.pick(every[key], "ens"), e51.pick(four[key], "ens")
                    if a is None or b is None:
                        continue
                    for f in ("patient_key", "y", "fold"):
                        for s in every[key]:
                            assert np.array_equal(every[key][s][f], four[key][s][f]), (key, s, f)
                    eus = np.array([k in has_eus for k in a["patient_key"]])
                    msk = exp49.population_mask(pop, a["patient_key"], eus, meta)
                    y = a["y"][msk]
                    idx = exp44.boot_indices(y, np.random.default_rng(0))
                    pa, pb = a["probs_fused"][msk], b["probs_fused"][msk]
                    if metric == "bal":
                        ba, bb = exp49.boot_bal(y, pa.argmax(1), idx, n), exp49.boot_bal(y, pb.argmax(1), idx, n)
                        sa, sb = exp49.score_row(y, pa, idx, n)["bal"], exp49.score_row(y, pb, idx, n)["bal"]
                    else:
                        ba, bb = exp49.boot_auroc(y, pa[:, 0], idx), exp49.boot_auroc(y, pb[:, 0], idx)
                        sa, sb = exp49.score_row(y, pa, idx, n)["auroc"], exp49.score_row(y, pb, idx, n)["auroc"]
                    d, lo, hi, p = exp49.delta(ba, bb)
                    panel.append({"task": task, "population": pop, "metric": metric, "condition": key[0],
                                  "backbone": key[1], "n": int(msk.sum()), "four_frames": sb, "all_frames": sa,
                                  "delta": d, "lo": lo, "hi": hi, "p": p})
                for r, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                    r["p_holm"] = ph
                rows += panel
    with (OUT_DIR / "versus.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['task']:7s} {r['population']:7s} {r['metric']:5s} {r['condition']:24s} {r['backbone']:14s} "
              f"{r['four_frames']:.3f} -> {r['all_frames']:.3f}  d={r['delta']:+.3f} "
              f"[{r['lo']:+.3f},{r['hi']:+.3f}] holm={r['p_holm']:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs-dir", type=Path, required=True)
    s.add_argument("--names", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--num-workers", type=int, default=4)
    sub.add_parser("report")
    a = p.parse_args()
    if a.step == "score":
        score(a.runs_dir, a.names.read_text().split(), a.out, a.num_workers)
    else:
        report()


if __name__ == "__main__":
    main()
