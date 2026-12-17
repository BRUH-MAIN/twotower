"""Frame-pair views and per-epoch frame redraws for the two-tower (experiment 114, Claude, 2026-12-17).

Question (user): does training the two-tower on every WLE x EUS frame pair of a patient (4 x 4 = 16 views), with
stronger separate augmentation per modality, beat the current recipe? The current recipe trains each patient on
the same 4 WLE and 4 EUS frames every epoch (34's fixed per-patient draw), attention-pools each modality's frames
to one vector and fuses once.

1. ``frozen``: frozen GutCore WLE + USFM EUS features (59's cache), heads trained exactly as 55's ``train_head``
   (which redraws frames every batch, with replacement, from 4 augmented views), both tasks, seeds 42/123/7:
     * ``gated``: the current head; must reproduce 59's stored gated heads (as 87 checks): per fold within 1e-4,
       or, where float noise between 59's Linux run and this machine grew over training, exactly what 55's
       unchanged ``train_head`` gives here (``frozen/reproduce_59.csv``). 59's heads are scored as ``gated_59``.
     * ``pairs4``: no pooling; each step, WLE frames are matched one to one with EUS frames at random and only the
       matched pairs enter the loss.
     * ``pairs16``: no pooling; all valid pairs enter the loss (``cadsel.fusion.FusionHead(pair_views=True)``).
   Both pair arms average the softmax over ALL valid pairs of a patient at test time, so only their training
   differs: pairs16 vs pairs4 says whether a gain needs all the combinations or only dropping the pooling.
   Loss: the CE averaged over a patient's pairs, then the class-weighted mean over patients
   (``cadsel.fusion.pair_views_loss``), so every patient keeps total weight w_y / sum(w): EUS availability is
   linked to the label (71% of NETs, 52% of non-NETs), and counting pairs as examples would strengthen that
   shortcut. Contrasts: pairs16 vs gated, pairs16 vs pairs4.
2. ``finetuned``: 34 fine-tuned, binary task, GutCore WLE + USFM EUS two-tower warm-started from the plain
   single-modality runs: base (51 ``mixed_usfm_vitb16``), rsf (``--resample-frames``), rsf_geo (+ ``--geo-aug``),
   rsf_p16 (+ ``--pair-views``). Contrasts rsf vs base, rsf_geo vs rsf, rsf_p16 vs rsf. The warm-started towers
   were trained with the old fixed frames, so this tests the two-tower stage only. Trained on the cluster (user,
   after Phase A: "conduct the experiments there"; Jupyter job on the master node's RTX 6000 Ada, where the base
   was trained), warm-started from the base's own single-modality runs (runs_gc), plus the base at seed 42 rerun
   with this code as a run-to-run yardstick (``logs/round114/run_round114.py``).

Both: nested patient-level 5-fold CV, 20% inner select split, 3-seed ensembles, paired patient bootstrap, Holm
over the contrasts per task x population x metric (63's ``compare``); all patients, patients with EUS, rectal
patients.

    python -m experiments.src.114_pair_views frozen [--device cuda]
    python -m experiments.src.114_pair_views report-frozen     # the reproduction check + tables only
    python -m experiments.src.114_pair_views finetuned
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from cadsel.data import patient_level_folds, patient_level_split
from cadsel.external_datasets import get_spec
from cadsel.fusion import FusionHead, pair_views_loss

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54 = importlib.import_module("experiments.src.54_fusion_operator_screen")
e55 = importlib.import_module("experiments.src.55_leads_screen")
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
compute_classification_class_weights = e55.compute_classification_class_weights
OUT = screen.PROJECT_ROOT / "experiments/results/114_pair_views"
BOTH = ["WLE", "EUS"]
ARMS = ("gated", "pairs4", "pairs16")


def splits(seed):
    spec = get_spec("cadsel")
    folds = patient_level_folds(spec.manifest(), n_folds=e54.N_FOLDS, seed=seed, strata_key=spec.strata_key)
    for k, (outer, test) in enumerate(folds):
        fit, sel = patient_level_split(outer, val_fraction=e54.INNER, seed=seed + 1000 + k, strata_key=spec.strata_key)
        yield k, *(sorted({s.patient_key for s in part}) for part in (fit, sel, test))


def one_to_one(out, rng: np.random.Generator) -> torch.Tensor:
    """pairs4: for each patient that still has both streams, a random one-to-one matching of its WLE slots to its
    EUS slots; a patient with one stream keeps its (frame, null slot) pairs."""
    B, Ta, Tb = out.valid.shape
    assert Ta == Tb == e54.TRAIN_FRAMES
    keep = torch.ones_like(out.valid)
    for b in torch.nonzero((out.avail > 0.5).all(1)).flatten().tolist():
        match = torch.zeros(Ta, Tb, dtype=torch.bool, device=keep.device)
        match[torch.arange(Ta), torch.from_numpy(rng.permutation(Tb))] = True
        keep[b] = match
    return keep


def train_head(feats, arm: str, fit, sel, test, labels, n_classes, seed, fold):
    """55's ``train_head`` (class-weighted CE, no constant flags, no teacher) with the pair heads. For ``gated``
    it is 55's call for call (same random numbers), so it must reproduce 59's stored heads."""
    torch.manual_seed(seed * 100 + fold)
    rng = np.random.default_rng(seed * 100 + fold)
    head = FusionHead({m: feats.dims[m] for m in BOTH}, n_classes, fusion="gated", film=False, modalities=BOTH,
                      **({"pair_views": True} if arm != "gated" else {})).to(feats.device)
    ytr = np.array([labels[k] for k in fit])
    weight = torch.tensor(compute_classification_class_weights(ytr, n_classes), dtype=torch.float32,
                          device=feats.device)
    opt = torch.optim.AdamW(head.parameters(), lr=e54.LR, weight_decay=e54.WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    ysel = np.array([labels[k] for k in sel])
    sel_batch = feats.batch(sel, BOTH, False, rng)
    best, best_state = {"bal": -1.0, "epoch": 0}, None
    history = []
    fit = np.array(fit)
    for epoch in range(e54.EPOCHS):
        head.train()
        keys = fit[rng.permutation(len(fit))]
        loss_sum = 0.0
        for start in range(0, len(fit), e54.BATCH):
            chunk = keys[start:start + e54.BATCH]
            y = torch.tensor([labels[k] for k in chunk], device=feats.device)
            out = head(feats.batch(chunk, BOTH, True, rng))
            if arm == "gated":
                loss = F.cross_entropy(out, y, weight=weight)
            else:
                loss = pair_views_loss(out, y, weight, keep=one_to_one(out, rng) if arm == "pairs4" else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss) * len(chunk)
        head.eval()
        with torch.no_grad():
            logp = head(sel_batch)
            pred = logp.argmax(1).cpu().numpy()
            sel_loss = float(F.cross_entropy(logp.float(), torch.as_tensor(ysel, device=feats.device)))
        bal = e54.bal_acc(ysel, pred, n_classes)
        sched.step(bal)
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / len(fit), "select_loss": sel_loss, "bal": bal})
        if bal > best["bal"]:
            best = {"bal": bal, "epoch": epoch + 1}
            best_state = copy.deepcopy(head.state_dict())
        if (epoch + 1) - best["epoch"] >= e54.PATIENCE:
            break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        probs = torch.softmax(head(feats.batch(test, BOTH, False, rng)).float(), 1).cpu().numpy()
    return probs, {**best, "epochs_run": epoch + 1, "history": history}


def frozen(device) -> None:
    spec = get_spec("cadsel")
    subtype = {s.patient_key: s.subtype for s in spec.manifest()}
    feats = e54.Features(e59.cache_path("gutcore"), device)
    out = OUT / "frozen"
    (out / "oof").mkdir(parents=True, exist_ok=True)
    for task in e54.exp49.TASKS:
        classes = spec.classes(task)
        labels = {k: classes.index(spec.label_of(st, task)) for k, st in subtype.items()}
        for seed in e54.SEEDS:
            split = list(splits(seed))
            for arm in ARMS:
                path = out / "oof" / f"{arm}__{task}__s{seed}.npz"
                if path.exists():
                    continue
                has = lambda p: any(p in feats.frames[m] for m in BOTH)  # noqa: E731
                t0, rows, info = time.time(), [], []
                for k, fit, sel, test in split:
                    fit, sel, test = ([p for p in part if has(p)] for part in (fit, sel, test))
                    probs, best = train_head(feats, arm, fit, sel, test, labels, len(classes), seed, k)
                    paired = [all(p in feats.frames[m] for m in BOTH) for p in test]
                    rows += list(zip(test, [k] * len(test), [labels[p] for p in test], paired, probs))
                    info.append({"fold": k, **best})
                screen.save_oof(out, arm, task, seed, rows)
                path.with_suffix(".json").write_text(json.dumps(info, default=float))
                run = screen.read_oof(path)
                bal = e54.bal_acc(run["y"], run["probs"].argmax(1), len(classes))
                print(f"[{task} s{seed}] {arm:8s} bal={bal:.4f} epochs={[i['epochs_run'] for i in info]} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    check_reproduces_59(device)
    report_frozen()


def gated_59(task: str, seed: int) -> dict:
    return screen.read_oof(e59.RESULTS / "gutcore" / "oof" / f"gated__{task}__s{seed}.npz")


def check_reproduces_59(device) -> None:
    """The gated arm is 59's GutCore + USFM gated head retrained (55's ``train_head``, same random numbers).

    59's heads were trained under Linux; here (Windows, same GPU model family) the float results differ at ~1e-7,
    and in a few folds that noise grows over training until a different select epoch wins. So per fold: either
    the probabilities match 59's to 1e-4, or 55's unchanged ``train_head`` rerun here for that fold gives exactly
    the gated arm's probabilities (code identical, platform noise only). Anything else fails."""
    spec = get_spec("cadsel")
    subtype = {s.patient_key: s.subtype for s in spec.manifest()}
    feats = None
    rows = []
    for task in e54.exp49.TASKS:
        classes = spec.classes(task)
        labels = {k: classes.index(spec.label_of(st, task)) for k, st in subtype.items()}
        for seed in e54.SEEDS:
            a, ref = screen.read_oof(OUT / "frozen" / "oof" / f"gated__{task}__s{seed}.npz"), gated_59(task, seed)
            for name in ("patient_key", "fold", "y", "paired"):
                if not np.array_equal(a[name], ref[name]):
                    raise ValueError(f"114 gated {task} s{seed}: {name} differs from 59")
            mine = json.loads((OUT / "frozen" / "oof" / f"gated__{task}__s{seed}.json").read_text())
            theirs = json.loads((e59.RESULTS / "gutcore" / "oof" / f"gated__{task}__s{seed}.json").read_text())
            split = {k: (fit, sel, test) for k, fit, sel, test in splits(seed)}
            for k in range(e54.N_FOLDS):
                f = a["fold"] == k
                dp = float(np.abs(a["probs"][f] - ref["probs"][f]).max())
                row = {"task": task, "seed": seed, "fold": k, "max_abs_dp_vs_59": dp,
                       "best_epoch": mine[k]["epoch"], "best_epoch_59": theirs[k]["epoch"],
                       "epochs_run": mine[k]["epochs_run"], "epochs_run_59": theirs[k]["epochs_run"],
                       "rerun_55_max_abs_dp": None}
                if dp > 1e-4:
                    if feats is None:
                        feats = e54.Features(e59.cache_path("gutcore"), device)
                    has = lambda p: any(p in feats.frames[m] for m in BOTH)  # noqa: E731
                    fit, sel, test = ([p for p in part if has(p)] for part in split[k])
                    probs, _, _ = e55.train_head(feats, BOTH, "gated", "wce", False, fit, sel, test, labels,
                                                 len(classes), seed, k)
                    order = np.argsort(np.array(test))
                    row["rerun_55_max_abs_dp"] = float(np.abs(probs[order] - a["probs"][f]).max())
                rows.append(row)
    screen.write_csv(OUT / "frozen" / "reproduce_59.csv", rows)
    near = sum(r["max_abs_dp_vs_59"] <= 1e-4 for r in rows)
    redo = [r for r in rows if r["rerun_55_max_abs_dp"] is not None]
    print(f"gated arm vs 59's stored heads: {near}/{len(rows)} folds within 1e-4 "
          f"(max {max(r['max_abs_dp_vs_59'] for r in rows if r['max_abs_dp_vs_59'] <= 1e-4):.1e}); "
          f"{len(redo)} diverge (platform noise), 55 rerun here vs the gated arm on those: "
          f"max |dp| = {max((r['rerun_55_max_abs_dp'] for r in redo), default=0.0):.1e}", flush=True)
    for r in redo:
        print(f"    {r['task']} s{r['seed']} fold {r['fold']}: vs 59 {r['max_abs_dp_vs_59']:.1e}, best epoch "
              f"{r['best_epoch']} (59: {r['best_epoch_59']}), 55 rerun {r['rerun_55_max_abs_dp']:.1e}", flush=True)
    if len(rows) != 2 * len(e54.SEEDS) * e54.N_FOLDS or any(r["rerun_55_max_abs_dp"] > 1e-6 for r in redo):
        raise SystemExit("114's gated arm does not reproduce 59")


def epochs_table(out_dir, arms, task) -> list[dict]:
    rows = []
    for arm in arms:
        for seed in e54.SEEDS:
            info = json.loads((out_dir / "oof" / f"{arm}__{task}__s{seed}.json").read_text())
            for f in info:
                h = {e["epoch"]: e for e in f["history"]}[f["epoch"]]
                rows.append({"task": task, "arm": arm, "seed": seed, "fold": f["fold"], "best_epoch": f["epoch"],
                             "epochs_run": f["epochs_run"], "select_bal": f["bal"],
                             "train_loss_at_best": h["train_loss"], "select_loss_at_best": h["select_loss"]})
    return rows


def report_frozen() -> None:
    out = OUT / "frozen"
    epochs = []
    for task in e54.exp49.TASKS:
        src = lambda arm: lambda s: screen.read_oof(out / "oof" / f"{arm}__{task}__s{s}.npz")  # noqa: E731
        # gated_59: 59's stored heads (trained under Linux), scored for reference only, not a contrast
        screen.compare(out / task, task,
                       {**{arm: src(arm) for arm in ARMS}, "gated_59": lambda s, t=task: gated_59(t, s)},
                       [("pairs16", "gated"), ("pairs16", "pairs4")],
                       recall_classes=("NET_G2",) if task == "subtype" else ())
        epochs += epochs_table(out, ARMS, task)
    screen.write_csv(out / "epochs.csv", epochs)
    print(f"114 frozen: wrote {out}/<task>/scores.csv, versus.csv and epochs.csv", flush=True)


# ---------------------------------------------------------------------------
# Phase B: fine-tuned arms (34), rescored by 41
# ---------------------------------------------------------------------------
FT_ARMS = {"base": "mixed_usfm_vitb16", "rsf": "mixed_usfm_vitb16_rsf", "rsf_geo": "mixed_usfm_vitb16_rsf_geo",
           "rsf_p16": "mixed_usfm_vitb16_rsf_p16"}
FT_CONTRASTS = [("rsf", "base"), ("rsf_geo", "rsf"), ("rsf_p16", "rsf")]
RUN_DIRS = (screen.PROJECT_ROOT / "experiments/results/joint_fusion_runs",
            screen.PROJECT_ROOT / "experiments/results/cluster_runs")          # base: trained on the cluster
# base seed 42 retrained with the 114 code on the same cluster node type (round 114, runs_114_base): its run JSON
# and 41 predictions share the original base run name, so they live in their own folders, never next to it
RERUN_BASE_RUNS = screen.PROJECT_ROOT / "experiments/results/cluster_runs_114_base"
RERUN_BASE_41 = OUT / "finetuned" / "base_rerun_41"                          # its 41 predictions (oof/)
VIEW_POPS = {"fused": ("all", "eus", "rectum"), "wle_only": ("all", "eus", "rectum"), "eus_only": ("eus", "rectum")}


def run_json(name: str, dirs=RUN_DIRS) -> dict:
    for d in dirs:
        if (d / f"{name}.json").exists():
            return json.loads((d / f"{name}.json").read_text())
    raise SystemExit(f"run JSON {name} not found in {[str(d) for d in dirs]}")


def recorded_check(name: str, oof: dict, dirs=RUN_DIRS) -> float:
    """max |fold balanced accuracy from 41's rescored probabilities - what 34 recorded| over the folds."""
    from cadsel.train_fusion import score
    worst = 0.0
    for f in run_json(name, dirs)["folds"]:
        sel = oof["fold"] == f["fold"]
        probs = oof["probs_fused"][sel]
        worst = max(worst, abs(score(probs.argmax(1), oof["y"][sel], 2)["bal"] - f["ablations"]["fused"]["unpaired"]["bal"]))
    return worst


def finetuned() -> None:
    e44, e49 = screen.e44, screen.e49
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("gutcore_vitl14",), tuple(FT_ARMS.values()))
    runs = {arm: groups.get((cond, "gutcore_vitl14", "binary"), {}) for arm, cond in FT_ARMS.items()}
    short = {arm: sorted(set(e54.SEEDS) - set(r)) for arm, r in runs.items() if set(r) != set(e54.SEEDS)}
    if short:
        raise SystemExit(f"missing seeds: {short}")
    out = OUT / "finetuned"
    out.mkdir(parents=True, exist_ok=True)
    names = {}
    for path in sorted(e51.exp42.OOF_DIR.glob("joint_gutcore_vitl14__binary__*.npz")):
        m = e51.exp42.RUN_RE.match(path.stem)
        for arm, cond in FT_ARMS.items():
            if m and re.search(e51.CONDITIONS[cond], m["config"]):
                names[(arm, int(m["seed"]))] = path.stem
    base = runs["base"]

    # 41 must reproduce every fold score 34 recorded (exactly, for runs trained and rescored here)
    repro = []
    for (arm, seed), name in sorted(names.items()):
        worst = recorded_check(name, runs[arm][seed])
        repro.append({"arm": arm, "seed": seed, "run_name": name, "max_abs_bal_minus_recorded": worst})
        print(f"41 vs recorded fold scores: {arm:8s} s{seed:<4d} max |bal - recorded| = {worst:.6f}", flush=True)
    screen.write_csv(out / "rescore_check.csv", repro)

    def source(arm, view):
        def get(seed):
            run, ref = runs[arm][seed], base[seed]
            for k in ("patient_key", "fold", "y", "paired"):
                if not np.array_equal(run[k], ref[k]):
                    raise ValueError(f"{arm} s{seed}: {k} differs from the base run")
            sel = run["paired"] if view == "eus_only" else np.ones(len(run["y"]), bool)
            return {"patient_key": run["patient_key"][sel], "fold": run["fold"][sel], "y": run["y"][sel],
                    "paired": run["paired"][sel], "probs": run[f"probs_{view}"][sel]}
        return get

    for view, pops in VIEW_POPS.items():
        screen.compare(out / view, "binary", {arm: source(arm, view) for arm in FT_ARMS}, FT_CONTRASTS,
                       populations=pops)

    # per-seed scores, epochs run, train vs select loss
    meta = e49.load_metadata()
    per_seed, epochs = [], []
    for arm in FT_ARMS:
        for seed in e54.SEEDS:
            run = runs[arm][seed]
            for view, pops in VIEW_POPS.items():
                for pop in pops:
                    m = e49.population_mask(pop, run["patient_key"], run["paired"], meta)
                    if view == "eus_only":
                        m &= run["paired"]
                    y, p = run["y"][m], run[f"probs_{view}"][m]
                    per_seed.append({"arm": arm, "seed": seed, "view": view, "population": pop, "n": int(m.sum()),
                                     "auroc": e44.auroc(y, p), "bal": e44.bal_acc(y, p.argmax(1), 2)})
            info = run_json(names[(arm, seed)])
            for f in info["folds"]:
                best = next(h for h in f["history"] if h["epoch"] == f["best"]["epoch"])
                epochs.append({"arm": arm, "seed": seed, "fold": f["fold"], "best_epoch": f["best"]["epoch"],
                               "epochs_run": len(f["history"]), "select_bal": f["best"]["bal"],
                               "train_loss_at_best": best["train_loss"], "select_loss_at_best": best["val_loss"],
                               "train_loss_last": f["history"][-1]["train_loss"],
                               "select_loss_last": f["history"][-1]["val_loss"],
                               "min_select_loss": min(h["val_loss"] for h in f["history"]),
                               "peak_mem_gb": f.get("peak_mem_gb"), "elapsed_sec": f.get("elapsed_sec")})
    screen.write_csv(out / "per_seed.csv", per_seed)
    screen.write_csv(out / "epochs.csv", epochs)

    # base seed 42 rerun (114 code, same node type) vs the original base s42: run-to-run variation, if it exists
    name42 = names[("base", 42)]
    lap = RERUN_BASE_41 / "oof" / f"{name42}.npz"
    if lap.exists():
        with np.load(lap) as d:
            order = np.argsort(d["patient_key"])
            rerun = {k: d[k][order] for k in d.files}
        print(f"41 vs recorded, base s42 rerun: max |bal - recorded| = "
              f"{recorded_check(name42, rerun, (RERUN_BASE_RUNS,)):.6f}", flush=True)
        cluster = base[42]
        assert np.array_equal(rerun["patient_key"], cluster["patient_key"])
        rows = []
        for view, pops in VIEW_POPS.items():
            for pop in pops:
                m = e49.population_mask(pop, cluster["patient_key"], cluster["paired"], meta)
                if view == "eus_only":
                    m &= cluster["paired"]
                y = cluster["y"][m]
                a, b = rerun[f"probs_{view}"][m], cluster[f"probs_{view}"][m]
                idx = e44.boot_indices(y, np.random.default_rng(0))
                da, alo, ahi, pa = e49.delta(e49.boot_auroc(y, a[:, 0], idx), e49.boot_auroc(y, b[:, 0], idx))
                db, blo, bhi, pb = e49.delta(e49.boot_bal(y, a.argmax(1), idx, 2), e49.boot_bal(y, b.argmax(1), idx, 2))
                rows.append({"view": view, "population": pop, "n": int(m.sum()),
                             "auroc_rerun": e44.auroc(y, a), "auroc_original": e44.auroc(y, b), "delta_auroc": da,
                             "auroc_lo": alo, "auroc_hi": ahi, "p_auroc": pa,
                             "bal_rerun": e44.bal_acc(y, a.argmax(1), 2), "bal_original": e44.bal_acc(y, b.argmax(1), 2),
                             "delta_bal": db, "bal_lo": blo, "bal_hi": bhi, "p_bal": pb,
                             "max_abs_dprob": float(np.abs(a - b).max())})
        screen.write_csv(out / "base_rerun_vs_original_s42.csv", rows)
        lj, cj = run_json(name42, (RERUN_BASE_RUNS,)), run_json(name42)
        print("base s42 rerun vs original epochs (best/run): "
              f"{[(f['best']['epoch'], len(f['history'])) for f in lj['folds']]} vs "
              f"{[(f['best']['epoch'], len(f['history'])) for f in cj['folds']]}", flush=True)
    print(f"114 finetuned: wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("frozen", "report-frozen", "finetuned"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.step == "frozen":
        frozen(torch.device(args.device))
    elif args.step == "report-frozen":
        check_reproduces_59(torch.device(args.device))
        report_frozen()
    else:
        finetuned()


if __name__ == "__main__":
    main()
