"""Trained lesion detectors for a box-free pipeline (round-6 lead 3, Claude, 2026-12-03).

Every lesion-crop result in this project crops at the annotators' boxes. Experiment 78's ridge
localizer was too crude to say what a deployed system would score (its EUS crops were worse than
no crop). Here a real detector replaces the annotated box:

1. ``detect`` (GPU): per modality, seed and outer fold, a torchvision Faster R-CNN ResNet-50 FPN v2
   (COCO weights) is fine-tuned on the fit patients' frames and boxes. Its epoch is picked on the
   select patients' mean top-1 IoU, and it predicts every frame of the outer-test patients, who
   take no part in training or selection. So each frame gets a box from a detector that never saw
   its patient, the same nesting as the classifiers. Localisation is reported as patient-level
   mean IoU, hit rate (IoU >= 0.5) and AP@0.5 per fold.
2. ``rescore`` (GPU): the finished fine-tuned 34 runs (trained on annotated crops) are rescored by
   41's code with the dataset's box lookup swapped. ``gt`` must reproduce each recorded fold
   balanced accuracy exactly (a check on the swap); ``predicted`` crops at the detector's top box;
   ``whole`` uses the whole frame.
3. ``echo`` (CPU): 74's echogenicity features on the predicted EUS boxes. The echo model is still
   fitted on annotated-box features, as a deployed one would be.
4. ``report`` (CPU): predicted vs annotated boxes (and whole frame) for each component and for the
   best late fusions, all / EUS / rectal patients, paired bootstrap with Holm.

    python -m experiments.src.82_lesion_detector detect --modality EUS --seeds 42
    python -m experiments.src.82_lesion_detector rescore --runs-dir DIR --runs NAME [NAME ...]
    python -m experiments.src.82_lesion_detector echo
    python -m experiments.src.82_lesion_detector report
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import cadsel.joint_fusion_data as jfd

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49 = screen.e54, screen.e49
OUT = screen.PROJECT_ROOT / "experiments/results/82_lesion_detector"
CACHE = screen.PROJECT_ROOT / "external_data/82_lesion_detector"
SHORT, LONG = 512, 1024           # detector input: short side 512, long side at most 1024
_ORIG_BOXES_FOR = jfd._boxes_for


def frame_key(modality, patient_key, image):
    """(modality, patient, file name): unique for all 4,912 frames and the same on every machine. Paths are not: the
    dataset's folders are Center-*/WLE-Set/... on the laptop and Full/NET-WL/... on the cluster."""
    return f"{modality}|{patient_key}|{str(image).replace(chr(92), '/').rsplit('/', 1)[-1]}"


# ----------------------------------------------------------------------------------------- data

def frames_of(modality):
    samples = screen.get_spec("cadsel").manifest()
    return sorted((s for s in samples if s.modality == modality), key=lambda s: str(s.image))


def load_frame(sample):
    """uint8 CHW tensor resized to SHORT/LONG, all annotated boxes in resized pixels, original size."""
    with Image.open(sample.image) as raw:
        im = raw.convert("RGB")
    W, H = im.size
    scale = min(SHORT / min(W, H), LONG / max(W, H))
    w, h = max(1, round(W * scale)), max(1, round(H * scale))
    im = im.resize((w, h), Image.BILINEAR)
    boxes = np.array(_ORIG_BOXES_FOR(sample, W, H), dtype=np.float32).reshape(-1, 4) * scale
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous()
    return x, boxes, (W, H)


def largest(boxes):
    if not len(boxes):
        return np.full(4, np.nan, np.float32)
    return boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]


def iou_one(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def average_precision(dets, gts, thr=0.5):
    """VOC all-point AP. dets: list of (frame, score, box); gts: {frame: (n, 4) boxes}."""
    n_gt = sum(len(g) for g in gts.values())
    used = {f: np.zeros(len(g), bool) for f, g in gts.items()}
    tp = []
    for f, _, box in sorted(dets, key=lambda d: -d[1]):
        g = gts.get(f, np.zeros((0, 4)))
        ious = [iou_one(box, gb) for gb in g]
        j = int(np.argmax(ious)) if ious else -1
        hit = j >= 0 and ious[j] >= thr and not used[f][j]
        if hit:
            used[f][j] = True
        tp.append(hit)
    if not n_gt:
        return float("nan")
    tp = np.array(tp, dtype=np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


# ------------------------------------------------------------------------------------- detector

def build_detector():
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                       min_size=SHORT, max_size=LONG, box_score_thresh=0.0,
                                       box_detections_per_img=20)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


def augment(x, boxes, rng):
    """Horizontal flip and mild brightness/contrast jitter (uint8 in, float 0-1 out)."""
    x = x.float() / 255
    b = boxes.copy()
    if rng.random() < 0.5:
        x = x.flip(-1)
        w = x.shape[-1]
        b[:, [0, 2]] = w - b[:, [2, 0]]
    c, br = rng.uniform(0.85, 1.15), rng.uniform(-0.08, 0.08)
    x = ((x - x.mean()) * c + x.mean() + br).clamp(0, 1)
    return x, b


@torch.no_grad()
def predict(model, cache, idx, device, batch=8):
    model.eval()
    out = {}
    for i in range(0, len(idx), batch):
        chunk = idx[i:i + batch]
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            res = model([cache[j][0].to(device).float() / 255 for j in chunk])
        for j, r in zip(chunk, res):
            out[j] = (r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy())
    return out


def top_box(pred, shape):
    boxes, scores = pred
    if not len(boxes):
        h, w = shape
        return np.array([0, 0, w, h], np.float32), 0.0
    return boxes[0], float(scores[0])          # torchvision returns detections sorted by score


def train_fold(cache, fit_idx, sel_idx, device, seed, epochs, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_detector().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    bs = 4
    steps_per_epoch = math.ceil(len(fit_idx) / bs)
    total, warm = epochs * steps_per_epoch, min(200, steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best = (-1.0, 0, None)
    for epoch in range(epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        order = rng.permutation(fit_idx)
        for i in range(0, len(order), bs):
            images, targets = [], []
            for j in order[i:i + bs]:
                x, b = augment(cache[j][0], cache[j][1], rng)
                images.append(x.to(device))
                targets.append({"boxes": torch.from_numpy(b).to(device),
                                "labels": torch.ones(len(b), dtype=torch.int64, device=device)})
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = sum(model(images, targets).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item()
        msg = f"      epoch {epoch + 1}/{epochs} loss {loss_sum / steps_per_epoch:.4f} ({time.time() - t0:.0f}s)"
        if epoch + 1 >= epochs // 3 and ((epoch + 1) % 2 == 0 or epoch + 1 == epochs):
            pred = predict(model, cache, sel_idx, device)
            sel_iou = float(np.mean([iou_one(top_box(pred[j], cache[j][0].shape[1:])[0], largest(cache[j][1]))
                                     for j in sel_idx]))
            msg += f" select IoU {sel_iou:.4f}"
            if sel_iou > best[0]:
                best = (sel_iou, epoch + 1, copy.deepcopy(model.state_dict()))
                msg += " *"
        log(msg)
    model.load_state_dict(best[2])
    return model, best[0], best[1]


def detect(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CACHE.mkdir(parents=True, exist_ok=True)
    m = args.modality
    frames = frames_of(m)
    patients = np.array([f.patient_key for f in frames])
    t0 = time.time()
    cache = [load_frame(f) for f in frames]
    print(f"{m}: {len(frames)} frames cached in {time.time() - t0:.0f}s", flush=True)
    for seed in args.seeds:
        for fold, fit, select, test, _, _ in screen.splits("subtype", seed):
            part = CACHE / f"{m}_s{seed}_f{fold}.npz"
            if part.exists() or (args.max_folds is not None and fold >= args.max_folds):
                continue
            has_box = np.array([len(c[1]) > 0 for c in cache])
            fit_idx = np.where(np.isin(patients, fit) & has_box)[0]
            sel_idx = np.where(np.isin(patients, select) & has_box)[0]
            test_idx = np.where(np.isin(patients, test))[0]
            print(f"{m} seed {seed} fold {fold}: fit {len(fit_idx)} / select {len(sel_idx)} / test {len(test_idx)} "
                  f"frames", flush=True)
            t1 = time.time()
            model, sel_iou, best_epoch = train_fold(cache, fit_idx, sel_idx, device, seed * 10 + fold, args.epochs,
                                                    lambda s: print(s, flush=True))
            pred = predict(model, cache, test_idx, device)
            boxes, scores, gts, ious = [], [], [], []
            dets, gt_all = [], {}
            for j in test_idx:
                h, w = cache[j][0].shape[1:]
                b, s = top_box(pred[j], (h, w))
                g = largest(cache[j][1])
                boxes.append(b / [w, h, w, h])
                scores.append(s)
                gts.append(g / [w, h, w, h])
                ious.append(iou_one(b, g) if np.isfinite(g).all() else np.nan)
                dets.extend((j, float(sc), bb) for bb, sc in zip(*pred[j]))
                gt_all[j] = cache[j][1]
            ap50 = average_precision(dets, gt_all)
            np.savez(part, image=np.array([str(frames[j].image) for j in test_idx]), patient_key=patients[test_idx],
                     box=np.array(boxes, np.float32), score=np.array(scores, np.float32),
                     gt=np.array(gts, np.float32), iou=np.array(ious, np.float32),
                     meta=json.dumps(dict(modality=m, seed=seed, fold=fold, ap50=ap50, select_iou=sel_iou,
                                          best_epoch=best_epoch, epochs=args.epochs, n_fit=len(fit_idx),
                                          n_select=len(sel_idx), n_test=len(test_idx),
                                          seconds=round(time.time() - t1))))
            print(f"{m} seed {seed} fold {fold}: AP50 {ap50:.4f}, mean top-1 IoU {np.nanmean(ious):.4f}, "
                  f"hit@0.5 {np.nanmean(np.array(ious) >= 0.5):.4f}, best epoch {best_epoch} "
                  f"({time.time() - t1:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
    for seed in args.seeds:
        parts = [CACHE / f"{m}_s{seed}_f{k}.npz" for k in range(e54.N_FOLDS)]
        if all(p.exists() for p in parts):
            combine(m, seed, parts, frames)


def combine(m, seed, parts, frames):
    data = [np.load(p, allow_pickle=False) for p in parts]
    out = {k: np.concatenate([d[k] for d in data]) for k in ("image", "patient_key", "box", "score", "gt", "iou")}
    out["fold"] = np.concatenate([np.full(len(d["image"]), k) for k, d in enumerate(data)])
    out["meta"] = np.array([str(d["meta"]) for d in data])
    if sorted(out["image"].tolist()) != sorted(str(f.image) for f in frames):
        raise ValueError(f"{m} seed {seed}: the folds do not cover every frame exactly once")
    np.savez(CACHE / f"{m}_predicted_s{seed}.npz", **out)
    print(f"{m} seed {seed}: combined {len(out['image'])} frames", flush=True)


def predicted_boxes(seed, modalities=("WLE", "EUS")):
    table = {}
    for m in modalities:
        with np.load(CACHE / f"{m}_predicted_s{seed}.npz", allow_pickle=False) as d:
            table.update({frame_key(m, k, i): b for i, k, b in zip(d["image"], d["patient_key"], d["box"])})
    return table


# -------------------------------------------------------------------------------------- rescore

def use_boxes(view, table=None):
    """Swap the box lookup every lesion crop uses (cadsel.joint_fusion_data._boxes_for)."""
    def lookup(sample, W, H):
        if view == "whole":
            return [(0, 0, W, H)]
        b = table[frame_key(sample.modality, sample.patient_key, sample.image)] * [W, H, W, H]
        x1, y1, x2, y2 = (int(max(0, b[0])), int(max(0, b[1])), int(min(W, b[2])), int(min(H, b[3])))
        return [(x1, y1, max(x2, x1 + 5), max(y2, y1 + 5))]
    jfd._boxes_for = _ORIG_BOXES_FOR if view == "gt" else lookup


def rescore(args):
    e41 = importlib.import_module("experiments.src.41_two_tower_ablation_bargraphs")
    from cadsel.train_fusion import score as recorded_metrics
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e41.RESULTS_DIR = Path(args.runs_dir)
    for name in args.runs:
        run = json.loads((Path(args.runs_dir) / f"{name}.json").read_text())
        if run["folds_done"] != run["n_splits"] or run.get("external_test_centres"):
            raise SystemExit(f"{name}: not a finished cross-validated run")
        for view in args.views:
            path = OUT / "oof" / view / f"{name}.npz"
            if path.exists():
                continue
            use_boxes(view, predicted_boxes(run["seed"]) if view == "predicted" else None)
            pred = e41.score_run(run, e41.build_fold_inputs(run, args.num_workers), device)
            use_boxes("gt")
            for fold in run["folds"]:
                m = pred["fold"] == fold["fold"]
                bal = recorded_metrics(pred["probs_fused"][m].argmax(1), pred["y"][m],
                                       pred["probs_fused"].shape[1])["bal"]
                rec = fold["ablations"]["fused"]["unpaired"]["bal"]
                print(f"{view:9s} {name[:80]} fold {fold['fold']}: bal {bal:.4f} (recorded with annotated boxes "
                      f"{rec:.4f})", flush=True)
                if view == "gt" and (bal != rec or m.sum() != fold["n_test"]):
                    raise SystemExit("annotated-box rescoring does not reproduce the recorded score")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **pred)


# ----------------------------------------------------------------------------------------- echo

def echo(args):
    e74 = importlib.import_module("experiments.src.74_eus_echo_features")
    frames = frames_of("EUS")
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in e54.SEEDS:
        path = OUT / f"echo_predicted_s{seed}.npz"
        if path.exists():
            continue
        use_boxes("predicted", predicted_boxes(seed, ("EUS",)))
        e74._boxes_for = jfd._boxes_for
        per = {}
        for s in frames:
            f = e74.frame_features(s)
            if f is not None:
                per.setdefault(s.patient_key, []).append(f)
        e74._boxes_for = _ORIG_BOXES_FOR
        use_boxes("gt")
        keys = sorted(per)
        np.savez(path, patient_key=np.array(keys), features=np.stack([np.mean(per[k], 0) for k in keys]))
        print(f"echo features on predicted EUS boxes, seed {seed}: {len(keys)} patients", flush=True)


# --------------------------------------------------------------------------------------- report

def localisation():
    rows = []
    meta = e49.load_metadata()
    for m in ("WLE", "EUS"):
        per_patient, per_fold = {}, []
        for seed in e54.SEEDS:
            with np.load(CACHE / f"{m}_predicted_s{seed}.npz", allow_pickle=False) as d:
                for k, v in zip(d["patient_key"], d["iou"]):
                    if np.isfinite(v):
                        per_patient.setdefault(str(k), []).append(v)
                per_fold += [json.loads(x) for x in d["meta"]]
        for pop in ("all", "rectum"):
            keys = [k for k in per_patient if pop == "all" or meta[k]["location"] == "rectum"]
            iou = np.array([np.mean(per_patient[k]) for k in keys])
            hit = np.array([np.mean(np.array(per_patient[k]) >= 0.5) for k in keys])
            boot = np.random.default_rng(0).choice(len(keys), size=(2000, len(keys)))
            rows.append(dict(modality=m, population=pop, n_patients=len(keys), mean_iou=iou.mean(),
                             iou_lo=np.percentile(iou[boot].mean(1), 2.5), iou_hi=np.percentile(iou[boot].mean(1), 97.5),
                             hit50=hit.mean(), ap50_fold_mean=np.mean([f["ap50"] for f in per_fold]),
                             ap50_fold_min=np.min([f["ap50"] for f in per_fold]),
                             ap50_fold_max=np.max([f["ap50"] for f in per_fold])))
    OUT.mkdir(parents=True, exist_ok=True)
    screen.write_csv(OUT / "localisation.csv", rows)
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


def report(args):
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    e74 = importlib.import_module("experiments.src.74_eus_echo_features")
    localisation()
    gt_echo = e74.patient_features()
    for task in e49.TASKS:
        n_classes = len(screen.patient_classes(task))
        names = {
            "gutcore": f"joint_gutcore_vitl14__{task}__freeze-partial__fusion-gated__loss-weighted_ce__moddrop0.3__mf4"
                       f"__ep100__es20__lesioncrop__nested0.2__mod-WLE__s{{s}}",
            "usfm": f"joint_usfm_vitb16__{task}__freeze-partial__fusion-gated__loss-weighted_ce__moddrop0.3__mf4"
                    f"__ep100__es20__lesioncrop__nested0.2__mod-EUS__s{{s}}",
            "mixed": f"joint_gutcore_vitl14__{task}__freeze-partial__fusion-gated__loss-weighted_ce__moddrop0.3__mf4"
                     f"__ep100__es20__lesioncrop__nested0.2__eus-usfm_vitb16__warmstart__keep1__s{{s}}",
        }
        echo_ref = {}

        def eus_patients(s):
            if s not in echo_ref:
                run = load(names["usfm"].format(s=s), "gt")
                echo_ref[s] = sorted(run["patient_key"].tolist())
            return echo_ref[s]

        def load(name, view):
            with np.load(OUT / "oof" / view / f"{name}.npz", allow_pickle=False) as d:
                return {k: d[k] for k in d.files}

        def restrict(run, keys, probs_key="probs_fused"):
            order = {k: i for i, k in enumerate(run["patient_key"].tolist())}
            idx = np.array([order[k] for k in keys])
            return {"patient_key": np.array(keys), "fold": run["fold"][idx], "y": run["y"][idx],
                    "paired": np.ones(len(keys), bool), "probs": run[probs_key][idx]}

        def component(kind, view):
            return lambda s: restrict(load(names[kind].format(s=s), view), eus_patients(s))

        def echo_src(view):
            def f(s):
                feats = gt_echo
                if view == "predicted":
                    with np.load(OUT / f"echo_predicted_s{s}.npz", allow_pickle=False) as d:
                        feats = dict(zip(d["patient_key"].tolist(), d["features"]))
                keys = eus_patients(s)
                ref = component("usfm", "gt")(s)
                probs = np.zeros((len(keys), n_classes))
                for fold, fit, select, test, labels, _ in screen.splits(task, s):
                    fit_e, sel_e = [k for k in fit if k in gt_echo], [k for k in select if k in gt_echo]
                    model = e74.echo_model(np.stack([gt_echo[k] for k in fit_e]), np.array([labels[k] for k in fit_e]),
                                           np.stack([gt_echo[k] for k in sel_e]), np.array([labels[k] for k in sel_e]),
                                           n_classes, s)
                    rows = [i for i, k in enumerate(keys) if k in set(test)]
                    probs[np.ix_(rows, model.classes_)] = model.predict_proba(np.stack([feats[keys[i]] for i in rows]))
                return dict(ref, probs=probs)
            return f

        def late(*parts):
            return lambda s: dict(parts[0](s), probs=np.mean([p(s)["probs"] for p in parts], axis=0))

        sources = {}
        for view in args.views:
            sources[f"gutcore_ft_{view}"] = component("gutcore", view)
            sources[f"usfm_ft_{view}"] = component("usfm", view)
            sources[f"mixed_ft_{view}"] = component("mixed", view)
            if view != "whole":
                sources[f"echo_{view}"] = echo_src(view)
                sources[f"late_gutcore_usfm_echo_{view}"] = late(component("gutcore", view), component("usfm", view),
                                                                 echo_src(view))
            sources[f"late_gutcore_usfm_{view}"] = late(component("gutcore", view), component("usfm", view))
        contrasts = [(f"{c}_{v}", f"{c}_gt") for v in args.views if v != "gt"
                     for c in ("gutcore_ft", "usfm_ft", "mixed_ft", "echo", "late_gutcore_usfm",
                               "late_gutcore_usfm_echo") if f"{c}_{v}" in sources]
        screen.compare(OUT / task, task, sources, contrasts, populations=("eus", "rectum"))
        # the WLE model on all 641 patients (no EUS needed)
        everyone = lambda s: sorted(load(names["gutcore"].format(s=s), "gt")["patient_key"].tolist())  # noqa: E731
        wle = {f"gutcore_ft_{v}": (lambda v: lambda s: dict(
            restrict(load(names["gutcore"].format(s=s), v), everyone(s)),
            paired=np.isin(everyone(s), eus_patients(s))))(v) for v in args.views}
        screen.compare(OUT / task / "wle_all", task, wle,
                       [(f"gutcore_ft_{v}", "gutcore_ft_gt") for v in args.views if v != "gt"],
                       populations=("all", "rectum"))
        _ = e51  # 51's OOFs are the gt reference; the gt rescoring already reproduced each recorded fold


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--modality", choices=("WLE", "EUS"), required=True)
    d.add_argument("--seeds", type=int, nargs="+", default=list(e54.SEEDS))
    d.add_argument("--epochs", type=int, default=24)
    d.add_argument("--max-folds", type=int, default=None, help="smoke tests")
    r = sub.add_parser("rescore")
    r.add_argument("--runs-dir", required=True)
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--views", nargs="+", default=["gt", "predicted", "whole"])
    r.add_argument("--num-workers", type=int, default=4)
    sub.add_parser("echo")
    rep = sub.add_parser("report")
    rep.add_argument("--views", nargs="+", default=["gt", "predicted", "whole"])
    args = p.parse_args()
    {"detect": detect, "rescore": rescore, "echo": echo, "report": report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
