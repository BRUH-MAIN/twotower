"""WiSE-FT for the fine-tuned GutCore WLE model (round-3 lead G5, 2026-11-29, Claude).

Weight-space ensembling (Wortsman et al., CVPR 2022): for each outer fold, the
fine-tuned towers' weights are interpolated with GutCore's pretrained weights,
theta(a) = theta_pre + a * (theta_ft - theta_pre), keeping the fine-tuned
attention pool, encoder and classifier. Only the tower weights that fine-tuning
changed (the last 4 blocks and the final norm) move. a = 1 is the 34 model
itself, so the scorer must reproduce both the recorded select-split balanced
accuracy and 41's test balanced accuracy exactly at a = 1, or it stops.

a is chosen per fold on that fold's own select split (34's nested split,
rebuilt), with ties going to the larger a; a fixed a = 0.5 is the second arm.
No test patient enters the choice.

    # GPU (where the 34 checkpoints are): every fold of the six WLE-model runs
    python -m experiments.src.72_wise_ft_gutcore --runs-dir RUNS [--only binary__] [--max-folds 1]
    # laptop: paired bootstrap against the fine-tuned model, all / EUS / rectum
    python -m experiments.src.72_wise_ft_gutcore --report
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cadsel.config import PROJECT_ROOT
from cadsel.data import patient_level_folds
from cadsel.joint_fusion_data import JointPatientDataset, joint_collate
from cadsel.joint_fusion_model import JointTwoTowerModel, model_normalizers
from cadsel.offline_augmentation import fit_select_split

e34 = importlib.import_module("experiments.src.34_joint_fusion_train")
e41 = importlib.import_module("experiments.src.41_two_tower_ablation_bargraphs")
OUT = PROJECT_ROOT / "experiments/results/72_wise_ft"
ALPHAS = tuple(round(0.1 * i, 1) for i in range(11))
FIXED = 0.5
RUN_RE = re.compile(r"^joint_gutcore_vitl14__(binary|subtype)__freeze-partial__fusion-gated__loss-weighted_ce__"
                    r"moddrop0\.3__mf4__ep100__es20__lesioncrop__nested0\.2__mod-WLE__s(\d+)$")


@torch.no_grad()
def predict(model, batches, normalizers, device, amp):
    """``amp`` must follow 34: its select-split validation runs under autocast,
    its test pass (and 41's rescoring) in fp32."""
    out = []
    for images, masks in batches:
        x = e41._normalize_frames(images, normalizers, device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x, {m: masks[m].to(device) for m in masks})
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def select_inputs(run, fold, spec, mods, classes, num_workers):
    """34's select split for this outer fold, collated as 34's val loader does."""
    samples = spec.manifest()
    folds = patient_level_folds(samples, n_folds=run["n_splits"], seed=run["seed"], strata_key=spec.strata_key)
    train, test = folds[fold]
    _, select = fit_select_split(train, test, seed=run["seed"], fold=fold,
                                 fraction=run["inner_val_fraction"], strata_key=spec.strata_key)
    select = e34.keep_modalities(select, mods)
    ds = JointPatientDataset(select, run["task"], img_size=run["img_size"], max_frames=run["max_frames"],
                             train=False, seed=run["seed"], lesion_crop=run["lesion_crop"],
                             bg_remove_prob=run.get("bg_remove_prob", 0.0), input_variant=run.get("input_variant"),
                             modalities=mods, classes=classes, label_of=spec.label_of)
    loader = DataLoader(ds, batch_size=run["batch_size"], shuffle=False, collate_fn=joint_collate,
                        num_workers=num_workers)
    batches, y = [], []
    for images, masks, labels in loader:
        batches.append((images, masks))
        y.append(labels.numpy())
    return batches, np.concatenate(y)


def score_run(path: Path, device, num_workers, max_folds):
    run = json.loads(path.read_text())
    spec, mods = e41._run_spec(run)
    classes = spec.classes(run["task"])
    n_classes = len(classes)
    normalizers = model_normalizers(run["tower_backbones"], spec.modality_stats())
    tests = e41.build_fold_inputs(run, num_workers)
    rows = {"patient_key": [], "fold": [], "y": [], "probs": {a: [] for a in ALPHAS}}
    select_bal = np.zeros((len(run["folds"]), len(ALPHAS)))
    for f in sorted(run["folds"], key=lambda f: f["fold"])[:max_folds]:
        k = f["fold"]
        t0 = time.time()
        ck = torch.load(path.parent / run["run_name"] / f"fold{k}_best.pt", map_location="cpu", weights_only=False)
        model = JointTwoTowerModel(n_classes, backbone=ck["backbone"], freeze=ck["freeze"], fusion=ck["fusion"],
                                   modality_dropout=ck["modality_dropout"], unfreeze_last_n=ck["unfreeze_last_n"],
                                   modalities=ck["modalities"], tower_backbones=ck.get("tower_backbones")).to(device)
        pre = {n: p.detach().clone() for n, p in model.backbones.named_parameters()}
        model.load_checkpoint_state(ck["model_state_dict"])
        model.eval()
        ft = {n: p.detach().clone() for n, p in model.backbones.named_parameters()}
        moved = [n for n in ft if not torch.equal(ft[n], pre[n])]
        if not moved:
            raise ValueError(f"{run['run_name']} fold {k}: the checkpoint did not change the tower")
        params = dict(model.backbones.named_parameters())
        sel_batches, ysel = select_inputs(run, k, spec, mods, classes, num_workers)
        test = tests[k]
        ytest = np.array([classes.index(spec.label_of(st, run["task"])) for st in test["subtypes"]])
        for j, a in enumerate(ALPHAS):
            with torch.no_grad():
                for n in moved:
                    params[n].copy_(pre[n] + a * (ft[n] - pre[n]) if a < 1 else ft[n])
            psel = predict(model, sel_batches, normalizers, device, amp=True)
            select_bal[k, j] = e34.balanced_accuracy(ysel, psel.argmax(1), n_classes)
            ptest = predict(model, test["batches"], normalizers, device, amp=False)
            rows["probs"][a].append(ptest)
            if a == 1:
                want_sel, got_test = f["best"]["bal"], e41.recorded_metrics(ptest.argmax(1), ytest, n_classes)["bal"]
                want_test = f["ablations"]["fused"]["unpaired"]["bal"]
                if select_bal[k, j] != want_sel or got_test != want_test:
                    raise ValueError(f"{run['run_name']} fold {k}: a=1 does not reproduce 34 "
                                     f"(select {select_bal[k, j]} vs {want_sel}, test {got_test} vs {want_test})")
        rows["patient_key"] += test["patient_keys"]
        rows["fold"] += [k] * len(ytest)
        rows["y"].append(ytest)
        best = ALPHAS[max(range(len(ALPHAS)), key=lambda j: (select_bal[k, j], j))]
        print(f"  {run['task']} s{run['seed']} fold {k}: {len(moved)} tensors moved; select bal by a "
              f"{np.round(select_bal[k], 3).tolist()}; chosen a={best} ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    done = len(rows["y"])
    chosen = np.array([ALPHAS[max(range(len(ALPHAS)), key=lambda j: (select_bal[k, j], j))] for k in range(done)])
    out = OUT / "oof"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{run['task']}__s{run['seed']}{'' if done == len(run['folds']) else f'__folds{done}'}.npz",
             patient_key=np.array(rows["patient_key"]), fold=np.array(rows["fold"]), y=np.concatenate(rows["y"]),
             alphas=np.array(ALPHAS), select_bal=select_bal[:done], chosen=chosen, run_name=run["run_name"],
             **{f"probs_a{a:.1f}": np.concatenate(rows["probs"][a]) for a in ALPHAS})
    print(f"{run['run_name']}: {done} folds, chosen a per fold {chosen.tolist()}", flush=True)


def report():
    screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("dinov3_vits16", "usfm_vitb16", "gutcore_vitl14"))
    for task in screen.e49.TASKS:
        gated = groups["mixed_usfm_vitb16", "dinov3_vits16", task]
        ft = groups["wle_model", "gutcore_vitl14", task]

        def arm(name, seed):
            with np.load(OUT / "oof" / f"{task}__s{seed}.npz", allow_pickle=False) as d:
                ref = ft[seed]
                if not np.array_equal(gated[seed]["patient_key"], ref["patient_key"]):
                    raise ValueError(f"Paired-population index changes for {task}, s{seed}")
                order = {k: i for i, k in enumerate(d["patient_key"].tolist())}
                idx = np.array([order[k] for k in ref["patient_key"].tolist()])
                for col in ("y", "fold"):
                    if not np.array_equal(d[col][idx], ref[col]):
                        raise ValueError(f"WiSE-FT OOF disagrees with the 34 run on {col}, {task} s{seed}")
                if not np.allclose(d["probs_a1.0"][idx], ref["probs_fused"], atol=1e-5):
                    raise ValueError(f"a=1 probabilities differ from 41's OOF, {task} s{seed}")
                if name == "chosen":
                    a = dict(enumerate(d["chosen"].tolist()))
                    probs = np.stack([d[f"probs_a{a[f]:.1f}"][i] for i, f in zip(idx, ref["fold"])])
                else:
                    probs = d[f"probs_a{name:.1f}"][idx]
            return {"patient_key": ref["patient_key"], "fold": ref["fold"], "y": ref["y"],
                    "paired": gated[seed]["paired"], "probs": probs}

        sources = {"finetuned": lambda s: arm(1.0, s), "wiseft_select": lambda s: arm("chosen", s),
                   f"wiseft_a{FIXED}": lambda s: arm(FIXED, s), "pretrained_tower_a0": lambda s: arm(0.0, s)}
        screen.compare(OUT / task, task, sources,
                       [("wiseft_select", "finetuned"), (f"wiseft_a{FIXED}", "finetuned")])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "experiments/results/joint_fusion_runs")
    p.add_argument("--only", default="")
    p.add_argument("--max-folds", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        return report()
    e41.RESULTS_DIR = args.runs_dir
    paths = sorted(p for p in args.runs_dir.glob("*.json") if RUN_RE.match(p.stem) and args.only in p.stem)
    if len(paths) != (6 if not args.only else len(paths)) or not paths:
        raise SystemExit(f"expected the six GutCore WLE-model runs in {args.runs_dir}, found {len(paths)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in paths:
        score_run(path, device, args.num_workers, args.max_folds)


if __name__ == "__main__":
    main()
