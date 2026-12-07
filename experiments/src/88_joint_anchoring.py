"""Joint-to-unimodal anchoring of the warm-started two-tower (weight-editing lead 2, 2026-12-07, Claude).

User: "start a new research on our project, mainly with the field of model weight editing";
lead 2 of the weight-editing scan (HANDOFF, logs/weight-editing-2026-12-06/).

62's GutCore WLE + USFM EUS two-tower is warm-started: 34 --warm-start copies each tower
(backbone, attention pool, encoder) from the single-modality run of the same task, seed and fold,
and only the fusion classifier starts fresh; then everything trains jointly. Late fusion of the
two single-modality models beats the jointly trained two-tower on subtype, which suggests joint
training pulls a tower away from what it learned alone. This walks a tower back along the
straight line to its warm start, keeping the jointly trained fusion head:

    theta(a) = theta_joint + a * (theta_unimodal - theta_joint),   a = 0, 0.1, ..., 1

for that tower's tensors only (``JointTwoTowerModel.tower_parameters``). Branches: the WLE tower,
the EUS tower, or both with one a. a = 0 is the 34 model itself, so the scorer must reproduce the
recorded select-split balanced accuracy and the recorded test balanced accuracy exactly at a = 0,
or it stops. A frozen parameter that differs between the two endpoints also stops it (they must
share the pretrained weights). The branch and a are chosen per fold on that fold's own select
split (34's nested split, rebuilt), ties going to the smaller a (the trained model), then to the
branch order WLE, EUS, both; no test patient enters the choice. Both endpoints come from the same
seed and fold, so the same outer and inner splits: nothing crosses folds.

    # GPU, where the checkpoints are; warm-start sources come from each run's warm_start_from
    python -m experiments.src.88_joint_anchoring --mixed-dir DIR --wle-dir DIR --eus-dir DIR \\
        [--only binary__] [--max-folds 1] [--num-workers 1] [--device cuda]
    # laptop: paired bootstrap vs the joint model and vs late fusion; all / EUS / rectum
    python -m experiments.src.88_joint_anchoring --report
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

from cadsel.config import PROJECT_ROOT
from cadsel.joint_fusion_model import JointTwoTowerModel, model_normalizers

e34 = importlib.import_module("experiments.src.34_joint_fusion_train")
e41 = importlib.import_module("experiments.src.41_two_tower_ablation_bargraphs")
e72 = importlib.import_module("experiments.src.72_wise_ft_gutcore")
OUT = PROJECT_ROOT / "experiments/results/88_joint_anchoring"
ALPHAS = tuple(round(0.1 * i, 1) for i in range(11))
BRANCHES = ("WLE", "EUS", "both")
SEEDS = (42, 123, 7)
RUN_RE = (r"^joint_gutcore_vitl14__(binary|subtype)__freeze-partial__fusion-gated__loss-weighted_ce__"
          r"moddrop0\.3__mf4__ep100__es20__lesioncrop__nested0\.2__eus-usfm_vitb16__warmstart__keep1__s(\d+)$")


def build_model(ck: dict, n_classes: int, device) -> JointTwoTowerModel:
    """As 41 builds it for rescoring."""
    return JointTwoTowerModel(n_classes, backbone=ck.get("backbone", "efficientnet_b0"), freeze=ck["freeze"],
                              fusion=ck["fusion"], modality_dropout=ck["modality_dropout"],
                              unfreeze_last_n=ck.get("unfreeze_last_n", 4), modalities=ck.get("modalities"),
                              aux_heads=ck.get("aux_heads", False), aux_detach=ck.get("aux_detach", False),
                              tower_backbones=ck.get("tower_backbones"), align_dim=ck.get("align_dim", 0),
                              film=ck.get("film", False), hierarchical=ck.get("hierarchical", False),
                              pool=ck.get("pool", "attention")).to(device)


def tower_endpoints(model: JointTwoTowerModel, source_state: dict, m: str) -> dict:
    """{name: (joint, unimodal)} for tower ``m``'s tensors that differ. The tower is what 34's
    warm_start copies: backbone, attention pool, encoder. Frozen parameters must be identical;
    float buffers (BatchNorm running stats in CNN towers) are interpolated with the weights;
    integer buffers keep the joint value."""
    prefixes = (f"backbones.{m}.", f"head.pools.{m}.", f"head.encoders.{m}.")
    params = dict(model.named_parameters())
    if {id(p) for n, p in params.items() if n.startswith(prefixes)} != {id(p) for p in model.tower_parameters(m)}:
        raise ValueError(f"tower {m}: the warm-start prefixes do not match tower_parameters")
    # persistent tensors only, as checkpoints hold them (USFM's k_bias and relative_position_index
    # are non-persistent buffers, rebuilt identically at construction)
    tensors = model.state_dict(keep_vars=True)
    names = sorted(n for n in tensors if n.startswith(prefixes))
    src = {k: v for k, v in source_state.items() if k.startswith(prefixes)}
    if set(src) != set(names):
        raise ValueError(f"tower {m}: warm-start checkpoint keys differ (missing {sorted(set(names) - set(src))[:3]}, "
                         f"unexpected {sorted(set(src) - set(names))[:3]})")
    moved = {}
    for n in names:
        joint = tensors[n].detach()
        uni = src[n].to(joint.device)
        if uni.dtype != joint.dtype or uni.shape != joint.shape:
            raise ValueError(f"tower {m}: {n} has dtype/shape {uni.dtype}/{tuple(uni.shape)} in the warm start, "
                             f"{joint.dtype}/{tuple(joint.shape)} in the joint run")
        if torch.equal(joint, uni):
            continue
        if n in params and not params[n].requires_grad:
            raise ValueError(f"tower {m}: frozen parameter {n} differs between the joint run and its warm start")
        if not joint.is_floating_point():
            continue
        moved[n] = (joint.clone(), uni.clone())
    if not any(n in params for n in moved):
        raise ValueError(f"tower {m}: joint training changed none of its parameters")
    return moved


def set_towers(tensors: dict, endpoints: dict, branch: str, a: float) -> None:
    with torch.no_grad():
        for m, moved in endpoints.items():
            w = a if branch in (m, "both") else 0.0
            for n, (joint, uni) in moved.items():
                tensors[n].copy_(joint if w == 0 else uni if w == 1 else joint + w * (uni - joint))


def choose(sel: np.ndarray) -> tuple[int, int]:
    """(branch, alpha) indices with the best select balanced accuracy; ties to the smaller a, then
    to the earlier branch."""
    return max(((b, j) for b in range(sel.shape[0]) for j in range(sel.shape[1])),
               key=lambda bj: (sel[bj], -bj[1], -bj[0]))


def choose_alpha(row: np.ndarray) -> int:
    return max(range(len(row)), key=lambda j: (row[j], -j))


def score_run(path: Path, dirs: dict, device, num_workers: int, max_folds: int, out: Path) -> None:
    run = json.loads(path.read_text())
    spec, mods = e41._run_spec(run)
    if sorted(mods) != sorted(BRANCHES[:2]) or set(run.get("warm_start_from") or {}) != set(mods):
        raise ValueError(f"{run['run_name']}: not a warm-started WLE + EUS two-tower")
    for m in mods:
        src = json.loads((dirs[m] / f"{run['warm_start_from'][m]}.json").read_text())
        for key in ("task", "seed", "n_splits", "inner_val_fraction", "img_size", "max_frames", "lesion_crop"):
            if src.get(key) != run.get(key):
                raise ValueError(f"{run['run_name']}: warm start {src['run_name']} differs in {key}")
    classes = spec.classes(run["task"])
    n_classes = len(classes)
    normalizers = model_normalizers(run["tower_backbones"], spec.modality_stats())
    tests = e41.build_fold_inputs(run, num_workers)
    folds = sorted(run["folds"], key=lambda f: f["fold"])[:max_folds]
    select_bal = np.full((len(folds), len(BRANCHES), len(ALPHAS)), np.nan)
    rows = {"patient_key": [], "fold": [], "y": [], "paired": [], "joint": []}
    probs = {(b, a): [] for b in BRANCHES for a in ALPHAS[1:]}
    for i, f in enumerate(folds):
        k = f["fold"]
        t0 = time.time()
        ck = torch.load(dirs["mixed"] / run["run_name"] / f"fold{k}_best.pt", map_location="cpu", weights_only=False)
        model = build_model(ck, n_classes, device)
        model.load_checkpoint_state(ck["model_state_dict"])
        model.eval()
        del ck
        endpoints = {}
        for m in mods:
            src = torch.load(dirs[m] / run["warm_start_from"][m] / f"fold{k}_best.pt", map_location="cpu",
                             weights_only=False)
            endpoints[m] = tower_endpoints(model, src["model_state_dict"], m)
            del src
        tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
        sel_batches, ysel = e72.select_inputs(run, k, spec, mods, classes, num_workers)
        test = tests[k]
        ytest = np.array([classes.index(spec.label_of(st, run["task"])) for st in test["subtypes"]])

        def evaluate():
            psel = e72.predict(model, sel_batches, normalizers, device, amp=True)
            return e34.balanced_accuracy(ysel, psel.argmax(1), n_classes), \
                e72.predict(model, test["batches"], normalizers, device, amp=False)

        bal0, ptest = evaluate()
        want_sel, want_test = f["best"]["bal"], f["ablations"]["fused"]["unpaired"]["bal"]
        got_test = e41.recorded_metrics(ptest.argmax(1), ytest, n_classes)["bal"]
        if bal0 != want_sel or got_test != want_test:
            raise ValueError(f"{run['run_name']} fold {k}: a=0 does not reproduce 34 "
                             f"(select {bal0} vs {want_sel}, test {got_test} vs {want_test})")
        select_bal[i, :, 0] = bal0
        rows["joint"].append(ptest)
        for bi, b in enumerate(BRANCHES):
            for j, a in enumerate(ALPHAS[1:], 1):
                set_towers(tensors, endpoints, b, a)
                select_bal[i, bi, j], ptest = evaluate()
                probs[(b, a)].append(ptest)
            set_towers(tensors, endpoints, "both", 0.0)
        rows["patient_key"] += test["patient_keys"]
        rows["fold"] += [k] * len(ytest)
        rows["y"].append(ytest)
        rows["paired"].append(np.concatenate([torch.stack([masks[m].sum(dim=1) > 0.5 for m in mods]).all(dim=0).numpy()
                                              for _, masks in test["batches"]]))
        cb, ca = choose(select_bal[i])
        n_moved = {m: f"{sum(n.startswith('backbones.') for n in e)} backbone + "
                      f"{sum(not n.startswith('backbones.') for n in e)} head tensors" for m, e in endpoints.items()}
        print(f"  {run['task']} s{run['seed']} fold {k}: moved {n_moved}; select bal at a=0 {bal0:.4f}, "
              f"best {select_bal[i].max():.4f}; chosen {BRANCHES[cb]} a={ALPHAS[ca]} ({time.time() - t0:.0f}s)",
              flush=True)
        del model, tensors, endpoints
        if device.type == "cuda":
            torch.cuda.empty_cache()
    done = len(rows["y"])
    chosen = np.array([choose(select_bal[i]) for i in range(done)])
    per_branch = {f"chosen_alpha_{b}": np.array([ALPHAS[choose_alpha(select_bal[i, bi])] for i in range(done)])
                  for bi, b in enumerate(BRANCHES)}
    (out / "oof").mkdir(parents=True, exist_ok=True)
    name = f"{run['task']}__s{run['seed']}{'' if done == len(run['folds']) else f'__folds{done}'}.npz"
    np.savez(out / "oof" / name, patient_key=np.array(rows["patient_key"]), fold=np.array(rows["fold"]),
             y=np.concatenate(rows["y"]), paired=np.concatenate(rows["paired"]), alphas=np.array(ALPHAS),
             branches=np.array(BRANCHES), select_bal=select_bal[:done],
             chosen_branch=np.array([BRANCHES[b] for b, _ in chosen]),
             chosen_alpha=np.array([ALPHAS[j] for _, j in chosen]), **per_branch,
             run_name=np.array(run["run_name"]), warm_start_from=np.array(json.dumps(run["warm_start_from"])),
             probs_joint=np.concatenate(rows["joint"]),
             **{f"probs_{b}_a{a:.1f}": np.concatenate(p) for (b, a), p in probs.items()})
    print(f"{run['run_name']}: {done} folds -> {out / 'oof' / name}; chosen "
          f"{[(BRANCHES[b], ALPHAS[j]) for b, j in chosen]}", flush=True)


def report(out: Path = OUT) -> None:
    screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    oof41 = e41.OUT_DIR / "oof"
    for task in ("binary", "subtype"):
        cache = {}

        def load(seed):
            if seed not in cache:
                with np.load(out / "oof" / f"{task}__s{seed}.npz", allow_pickle=False) as d:
                    d = {k: d[k] for k in d.files}
                with np.load(oof41 / f"{d['run_name']}.npz", allow_pickle=False) as r:
                    ref = {k: r[k] for k in r.files}
                order = np.argsort(ref["patient_key"])
                ref = {k: v[order] for k, v in ref.items()}
                pos = {key: i for i, key in enumerate(d["patient_key"].tolist())}
                idx = np.array([pos[key] for key in ref["patient_key"].tolist()])
                for col in ("y", "fold", "paired"):
                    if not np.array_equal(d[col][idx], ref[col]):
                        raise ValueError(f"88 OOF disagrees with 41's OOF of the joint run on {col}, {task} s{seed}")
                if not np.allclose(d["probs_joint"][idx], ref["probs_fused"], atol=1e-5):
                    raise ValueError(f"a=0 probabilities differ from 41's OOF, {task} s{seed}")
                cache[seed] = (d, idx, ref)
            return cache[seed]

        def base(ref, probs):
            return {"patient_key": ref["patient_key"], "fold": ref["fold"], "y": ref["y"],
                    "paired": ref["paired"], "probs": probs}

        def arm(kind, seed):
            d, idx, ref = load(seed)
            if kind == "joint":
                return base(ref, ref["probs_fused"])
            if kind == "late_avg":
                wsf = json.loads(str(d["warm_start_from"]))
                with np.load(oof41 / f"{wsf['WLE']}.npz") as w, np.load(oof41 / f"{wsf['EUS']}.npz") as e:
                    wpos = {key: i for i, key in enumerate(w["patient_key"].tolist())}
                    epos = {key: i for i, key in enumerate(e["patient_key"].tolist())}
                    if set(epos) != set(ref["patient_key"][ref["paired"]].tolist()):
                        raise ValueError(f"the EUS model's patients are not the two-tower's EUS patients, {task} s{seed}")
                    pw = w["probs_fused"][[wpos[key] for key in ref["patient_key"].tolist()]]
                    pe = np.stack([e["probs_fused"][epos[key]] if key in epos else pw[i]
                                   for i, key in enumerate(ref["patient_key"].tolist())])
                # late fusion on patients with EUS; the WLE model alone on the rest
                return base(ref, np.where(ref["paired"][:, None], (pw + pe) / 2, pw))
            fold_of = {int(f): i for i, f in enumerate(np.unique(d["fold"]))}
            if kind == "select":
                pick = {f: (str(d["chosen_branch"][i]), float(d["chosen_alpha"][i])) for f, i in fold_of.items()}
            elif kind in BRANCHES:
                pick = {f: (kind, float(d[f"chosen_alpha_{kind}"][i])) for f, i in fold_of.items()}
            else:
                pick = {f: ("both", float(kind)) for f in fold_of}

            def col(b, a):
                return d["probs_joint"] if a == 0 else d[f"probs_{b}_a{a:.1f}"]
            probs = np.stack([col(*pick[int(f)])[i] for i, f in zip(idx, ref["fold"])])
            return base(ref, probs)

        sources = {"joint": lambda s: arm("joint", s), "anchor_select": lambda s: arm("select", s),
                   "anchor_wle_select": lambda s: arm("WLE", s), "anchor_eus_select": lambda s: arm("EUS", s),
                   "anchor_both_select": lambda s: arm("both", s), "towers_reset_a1": lambda s: arm(1.0, s),
                   "late_avg": lambda s: arm("late_avg", s)}
        screen.compare(out / task, task, sources,
                       [("anchor_select", "joint"), ("anchor_wle_select", "joint"), ("anchor_eus_select", "joint"),
                        ("anchor_select", "late_avg")],
                       recall_classes=("NET_G2",) if task == "subtype" else ())
        for seed in SEEDS:
            d, _, _ = load(seed)
            print(f"{task} s{seed}: chosen per fold "
                  f"{list(zip(d['chosen_branch'].tolist(), d['chosen_alpha'].tolist()))}")
        print(f"wrote {out / task}/scores.csv and versus.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runs = PROJECT_ROOT / "experiments/results/joint_fusion_runs"
    p.add_argument("--mixed-dir", type=Path, default=runs, help="the two-tower runs (<run>.json + <run>/)")
    p.add_argument("--wle-dir", type=Path, default=runs, help="their WLE warm-start runs")
    p.add_argument("--eus-dir", type=Path, default=runs, help="their EUS warm-start runs")
    p.add_argument("--only", default="", help="substring filter on the run name")
    p.add_argument("--pattern", default=RUN_RE, help="run-name regex (smoke tests only)")
    p.add_argument("--max-folds", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        return report(args.out)
    rx = re.compile(args.pattern)
    paths = sorted(q for q in args.mixed_dir.glob("*.json") if rx.match(q.stem) and args.only in q.stem)
    if not paths or (args.pattern == RUN_RE and not args.only and len(paths) != 6):
        raise SystemExit(f"expected the six warm-started GutCore + USFM two-tower runs in {args.mixed_dir}, "
                         f"found {len(paths)}")
    e41.RESULTS_DIR = args.mixed_dir
    dirs = {"mixed": args.mixed_dir, "WLE": args.wle_dir, "EUS": args.eus_dir}
    device = torch.device(args.device)
    print(f"88: {len(paths)} runs on {device}; {len(BRANCHES)} branches x {len(ALPHAS) - 1} a + a=0 per fold", flush=True)
    for path in paths:
        score_run(path, dirs, device, args.num_workers, args.max_folds, args.out)
    print(f"88: done, {len(paths)} runs", flush=True)


if __name__ == "__main__":
    main()
