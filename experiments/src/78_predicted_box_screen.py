"""Compare frozen heads under annotated boxes, predicted boxes and whole frames.

Each modality has a class-agnostic single-box ridge head. It uses 4×4 grids of
frozen whole-frame patch features, with a fixed 64-channel random projection.
Box weights fit inner-fit patients and regularization uses inner-select IoU.
The classification head is selected on annotated crops, then reused for all
three evaluation views. This screen assumes lesion-containing exam frames.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from cadsel.joint_fusion_data import _boxes_for
from cadsel.joint_fusion_model import build_tower, tower_normalizers

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60 = screen.e54, screen.e60
OUT = screen.PROJECT_ROOT / "experiments/results/78_predicted_box_screen"
CACHE = screen.PROJECT_ROOT / "external_data/78_predicted_box_screen"
ENCODERS = {"WLE": ("gutcore_vitl14", 336), "EUS": ("usfm_vitb16", 224)}
ARMS = ("wle_only", "eus_only", "gated", "late_avg")
VIEWS = ("tight", "predicted", "whole")


class Frames(Dataset):
    def __init__(self, samples, size, boxes=None):
        self.samples = samples
        self.resize = T.Compose([T.Resize((size, size)), T.PILToTensor()])
        self.boxes = boxes

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        sample = self.samples[i]
        with Image.open(sample.image) as source:
            im = source.convert("RGB")
        if self.boxes is not None:
            w, h = im.size
            x1, y1, x2, y2 = (self.boxes[i] * [w, h, w, h]).astype(int)
            dx, dy = int(.1 * (x2 - x1)), int(.1 * (y2 - y1))
            im = im.crop((max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy)))
        return self.resize(im)


def boxes_for(samples):
    boxes = []
    for sample in samples:
        with Image.open(sample.image) as im:
            w, h = im.size
        available = _boxes_for(sample, w, h)
        box = max(available, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if available else [np.nan] * 4
        boxes.append(np.asarray(box) / [w, h, w, h])
    return np.stack(boxes)


def encode_boxes(b):
    return np.c_[(b[:, :2] + b[:, 2:]) / 2, np.log(b[:, 2:] - b[:, :2])]


def decode_boxes(z):
    centre = np.clip(z[:, :2], .015, .985)
    radius = np.exp(np.clip(z[:, 2:], np.log(.03), 0)) / 2
    return np.clip(np.c_[centre - radius, centre + radius], 0, 1)


def iou(a, b):
    intersection = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None).prod(1)
    return intersection / ((a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - intersection)


@torch.no_grad()
def encode(net, norm, samples, size, modality, device, boxes=None, spatial=False, smoke=False):
    loader = DataLoader(Frames(samples, size, boxes), batch_size=20, num_workers=2)
    projection = None
    feats, grid = [], []
    for batch in loader:
        x = norm(batch.to(device).float())
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            if not spatial:
                z = net(x)
            elif modality == "WLE":
                f = net.forward_features(x)
                z, patches = f["x_norm_clstoken"], f["x_norm_patchtokens"]
            else:
                f = net.forward_features(x)
                z, patches = net.forward_head(f), f[:, net.num_prefix_tokens:]
        feats.append(z.float().cpu().numpy().astype(np.float16))
        if spatial:
            patch = ENCODERS[modality][1] // (14 if modality == "WLE" else 16)
            spatial_grid = patches.transpose(1, 2).reshape(len(batch), -1, patch, patch)
            pooled = F.adaptive_avg_pool2d(spatial_grid.float(), (4, 4)).flatten(2).transpose(1, 2)
            if projection is None:
                rng = np.random.default_rng(181)
                projection = torch.from_numpy(rng.normal(0, 1 / np.sqrt(64), (pooled.shape[-1], 64)).astype(
                    np.float32)).to(device)
            grid.append((pooled @ projection).flatten(1).cpu().numpy())
        if smoke:
            break
    return np.concatenate(feats)[:, None], np.concatenate(grid) if grid else None


def save_feature_file(path, arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def extract(device, smoke):
    CACHE.mkdir(parents=True, exist_ok=True)
    spec = screen.get_spec("cadsel")
    samples = spec.manifest()
    sets = {s: list(screen.splits("subtype", s)) for s in e54.SEEDS}
    localisation = []
    for m, (backbone, size) in ENCODERS.items():
        frames = sorted((f for f in samples if f.modality == m), key=lambda f: f.image)
        patients = np.array([f.patient_key for f in frames])
        expected = CACHE / f"{m}_whole.npz"
        net = build_tower(backbone, "partial").to(device).eval()
        norm = tower_normalizers(backbone, [m], spec.modality_stats())[m]
        if expected.is_file() and not smoke:
            with np.load(expected, allow_pickle=False) as data:
                if not np.array_equal(data[f"{m}_patient"], patients):
                    raise ValueError("Frame cache ordering changed")
                whole, grids = data[f"{m}_feats"], data["grid"]
        else:
            whole, grids = encode(net, norm, frames, size, m, device, spatial=True, smoke=smoke)
            print(m, "spatial features", grids.shape, flush=True)
            if smoke:
                continue
            save_feature_file(expected, {f"{m}_feats": whole, f"{m}_patient": patients, "grid": grids})
        gt = boxes_for(frames)
        usable = np.isfinite(gt).all(1)
        for seed, splits in sets.items():
            candidate = CACHE / f"{m}_predicted_s{seed}.npz"
            predictions = np.full_like(gt, np.nan)
            for fold, fit, select, test, _, _ in splits:
                tr = usable & np.isin(patients, fit)
                sl = usable & np.isin(patients, select)
                te = np.isin(patients, test)
                choices = [make_pipeline(StandardScaler(), Ridge(alpha=a, solver="cholesky")).fit(
                           grids[tr], encode_boxes(gt[tr])) for a in (10, 100, 1000)]
                best = max(choices, key=lambda b: iou(decode_boxes(b.predict(grids[sl])), gt[sl]).mean())
                p = decode_boxes(best.predict(grids[te]))
                predictions[te] = p
                ok = usable[te]
                ious = iou(p[ok], gt[te][ok])
                localisation.extend(dict(modality=m, seed=seed, fold=fold, patient_key=k, iou=value)
                                    for k, value in zip(patients[te][ok], ious))
                print(m, seed, fold, "mean box IoU", round(ious.mean(), 4), flush=True)
            if not np.isfinite(predictions).all():
                raise ValueError("At least one evaluation frame did not get an outer-fold prediction")
            if not candidate.exists():
                cropped, _ = encode(net, norm, frames, size, m, device, boxes=predictions)
                save_feature_file(candidate, {f"{m}_feats": cropped, f"{m}_patient": patients, "boxes": predictions})
        del net
        torch.cuda.empty_cache()
    if not smoke:
        # Average the three predictions for a frame only after computing each
        # seeded IoU, then summarize at the patient level.
        summary = []
        meta = screen.e49.load_metadata()
        for m in ENCODERS:
            for pop in ("all", "rectum"):
                aggregate = {}
                for r in localisation:
                    key = r["patient_key"]
                    if r["modality"] == m and (pop == "all" or meta[key]["location"] == "rectum"):
                        aggregate.setdefault(key, []).append(r["iou"])
                values = np.array([np.mean(x) for x in aggregate.values()])
                boot = np.random.default_rng(0).choice(values, size=(2000, len(values)), replace=True).mean(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                summary.append(dict(modality=m, population=pop, n=len(values), mean_iou=values.mean(), lo=lo, hi=hi))
        OUT.mkdir(parents=True, exist_ok=True)
        screen.write_csv(OUT / "localisation.csv", summary)
        combined_cache("whole")
        for seed in e54.SEEDS:
            combined_cache("predicted", seed)


def combined_cache(view, seed=None):
    name = view if seed is None else f"{view}_s{seed}"
    out = CACHE / f"{name}.npz"
    if out.exists():
        return out
    arrays = {}
    for m in ENCODERS:
        with np.load(CACHE / f"{m}_{name}.npz", allow_pickle=False) as data:
            arrays.update({k: data[k] for k in (f"{m}_feats", f"{m}_patient")})
    save_feature_file(out, arrays)
    return out


def run(seed, device):
    raw = e54.Features(e60.FEATURES["gutcore"](), device)
    views = {v: e54.Features(combined_cache(v, seed if v == "predicted" else None), device) for v in VIEWS[1:]}
    for view in views.values():
        if any(not all(k in view.frames[m] and len(idx) == len(view.frames[m][k])
                       for k, idx in raw.frames[m].items()) for m in ENCODERS):
            raise ValueError("Inference frame sets differ from the annotated reference")
    for task in screen.e49.TASKS:
        n = len(screen.patient_classes(task))
        rows = {(v, a): [] for v in VIEWS for a in ARMS}
        for fold, fit, sel, test, y, paired in screen.splits(task, seed):
            p = {}
            test_eus = [k for k in test if k in paired]
            for arm in ARMS[:-1]:
                parts = (fit, sel, test) if arm != "eus_only" else tuple(
                    [k for k in a if k in paired] for a in (fit, sel, test))
                base, _, info = e60.train(raw, arm, *parts, y, n, seed, fold, test_variants=views)
                p[arm] = {"tight": base, **info["test_variants"]}
            p["late_avg"] = {}
            paired_mask = np.isin(test, test_eus)
            for view in VIEWS:
                late = p["wle_only"][view].copy()
                late[paired_mask] = (late[paired_mask] + p["eus_only"][view]) / 2
                p["late_avg"][view] = late
                for arm in ARMS:
                    keys = test_eus if arm == "eus_only" else test
                    rows[view, arm].extend((k, fold, y[k], k in paired, z) for k, z in zip(keys, p[arm][view]))
            print(task, seed, fold, "all views complete", flush=True)
        for (view, arm), data in rows.items():
            screen.save_oof(OUT / view, arm, task, seed, data)


def run_matched(seed, device):
    """Control (Claude, 2026-11-29): train *and* test the heads on whole frames.

    ``run`` trains on annotated crops and only tests on whole frames, so a drop
    there mixes two effects: losing the box, and a head meeting a view it never
    saw. Here the head never sees a box, which isolates the first. The whole-frame
    cache holds one view per frame, so these heads get no view augmentation.
    """
    raw = e54.Features(e60.FEATURES["gutcore"](), device)
    whole = e54.Features(combined_cache("whole"), device)
    if any(not all(k in whole.frames[m] and len(idx) == len(whole.frames[m][k])
                   for k, idx in raw.frames[m].items()) for m in ENCODERS):
        raise ValueError("Whole-frame sets differ from the annotated reference")
    for task in screen.e49.TASKS:
        n = len(screen.patient_classes(task))
        rows = {a: [] for a in ARMS}
        for fold, fit, sel, test, y, paired in screen.splits(task, seed):
            p = {}
            test_eus = [k for k in test if k in paired]
            for arm in ARMS[:-1]:
                parts = (fit, sel, test) if arm != "eus_only" else tuple(
                    [k for k in a if k in paired] for a in (fit, sel, test))
                p[arm], _, _ = e60.train(whole, arm, *parts, y, n, seed, fold)
            late = p["wle_only"].copy()
            paired_mask = np.isin(test, test_eus)
            late[paired_mask] = (late[paired_mask] + p["eus_only"]) / 2
            p["late_avg"] = late
            for arm in ARMS:
                keys = test_eus if arm == "eus_only" else test
                rows[arm].extend((k, fold, y[k], k in paired, z) for k, z in zip(keys, p[arm]))
            print(task, seed, fold, "whole-matched complete", flush=True)
        for arm, data in rows.items():
            screen.save_oof(OUT / "whole_matched", arm, task, seed, data)


def report_matched():
    for task in screen.e49.TASKS:
        for arms, cohort, pops in ((("eus_only",), "eus_only", ("eus", "rectum")),
                                   (("wle_only", "gated", "late_avg"), "fusion", screen.e49.POPULATIONS)):
            sources = {f"{v}_{a}": (lambda s, v=v, a=a: screen.read_oof(
                OUT / v / "oof" / f"{a}__{task}__s{s}.npz")) for v in ("tight", "whole", "whole_matched")
                for a in arms}
            comps = [(f"whole_matched_{a}", f"{r}_{a}") for r in ("tight", "whole") for a in arms]
            screen.compare(OUT / "matched" / cohort / task, task, sources, comps, populations=pops)


LINEAR_VIEWS = ("tight", "predicted", "whole")


def view_means(view, seed, m):
    """Patient-mean frozen features of modality ``m`` for one view."""
    path = (e60.FEATURES["gutcore"]() if view == "tight" else
            combined_cache(view, seed if view == "predicted" else None))
    with np.load(path, allow_pickle=False) as d:
        f, p = d[f"{m}_feats"].astype(np.float64), d[f"{m}_patient"]
    if f.ndim == 3:
        f = f.mean(1)
    order = np.argsort(p, kind="stable")
    keys, starts = np.unique(p[order], return_index=True)
    return dict(zip(keys, np.add.reduceat(f[order], starts) / np.diff(np.r_[starts, len(p)])[:, None]))


def run_linear(seed):
    """Control (Claude, 2026-11-29): one nested logistic head per view, trained and
    tested on that view. The 34-style MLP head collapses to one class on whole-frame
    EUS features, so this head carries the matched comparison. L2 logistic regression
    on patient-mean features, C chosen on the inner select split by balanced accuracy.
    Predicted-view training boxes are out-of-fold localizer outputs; the localizer is
    class-agnostic, so only box geometry (never labels) can cross folds."""
    for task in screen.e49.TASKS:
        n = len(screen.patient_classes(task))
        for m, arm in (("WLE", "wle_only"), ("EUS", "eus_only")):
            for view in LINEAR_VIEWS:
                feats = view_means(view, seed, m)
                rows = []
                for fold, fit, sel, test, y, paired in screen.splits(task, seed):
                    if m == "EUS":
                        fit, sel, test = ([k for k in a if k in paired] for a in (fit, sel, test))
                    xa, xs, xt = (np.stack([feats[k] for k in a]) for a in (fit, sel, test))
                    ya, ys = (np.array([y[k] for k in a]) for a in (fit, sel))
                    models = [make_pipeline(StandardScaler(), LogisticRegression(
                        C=c, class_weight="balanced", max_iter=5000)).fit(xa, ya) for c in (1e-3, 1e-2, 1e-1, 1.)]
                    best = max(models, key=lambda mdl: e54.bal_acc(ys, mdl.predict(xs), n))
                    rows.extend((k, fold, y[k], k in paired, z) for k, z in zip(test, best.predict_proba(xt)))
                screen.save_oof(OUT / f"linear_{view}", arm, task, seed, rows)
                print(task, seed, m, view, "linear complete", flush=True)


def report_linear():
    for task in screen.e49.TASKS:
        for arm, pops in (("eus_only", ("eus", "rectum")), ("wle_only", screen.e49.POPULATIONS)):
            sources = {f"{v}_{arm}": (lambda s, v=v: screen.read_oof(
                OUT / f"linear_{v}" / "oof" / f"{arm}__{task}__s{s}.npz")) for v in LINEAR_VIEWS}
            comps = [(f"{v}_{arm}", f"{r}_{arm}") for v, r in (("predicted", "tight"), ("whole", "tight"),
                                                               ("predicted", "whole"))]
            screen.compare(OUT / "linear" / arm / task, task, sources, comps, populations=pops)


def report():
    for task in screen.e49.TASKS:
        for arms, cohort, pops in ((("eus_only",), "eus_only", ("eus", "rectum")),
                                   (("wle_only", "gated", "late_avg"), "fusion", screen.e49.POPULATIONS)):
            sources = {f"{v}_{a}": (lambda s, v=v, a=a: screen.read_oof(
                OUT / v / "oof" / f"{a}__{task}__s{s}.npz")) for v in VIEWS for a in arms}
            comps = [(f"{v}_{a}", f"{r}_{a}") for v, r in (("predicted", "tight"), ("whole", "tight"),
                                                           ("predicted", "whole")) for a in arms]
            screen.compare(OUT / cohort / task, task, sources, comps, populations=pops)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "train", "report", "train-matched", "report-matched",
                                         "train-linear", "report-linear"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", choices=e54.SEEDS, type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if args.step == "extract":
        extract(device, args.smoke)
    elif args.step == "train":
        if args.seed is None:
            parser.error("train needs --seed")
        run(args.seed, device)
    elif args.step == "train-matched":
        if args.seed is None:
            parser.error("train-matched needs --seed")
        run_matched(args.seed, device)
    elif args.step == "report-matched":
        report_matched()
    elif args.step == "train-linear":
        for seed in (args.seed,) if args.seed is not None else e54.SEEDS:
            run_linear(seed)
    elif args.step == "report-linear":
        report_linear()
    else:
        report()
