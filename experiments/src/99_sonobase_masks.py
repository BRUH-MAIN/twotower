"""Experiment 99: SonoBase masks from EUS box prompts, then mask-and-ring echo features
(literature round 6, lead 4; Codex D2; Claude, 2026-12-09).

74's hand-crafted echogenicity features are the one positive EUS result here, but
they use the annotators' boxes; with 82's fold-trained detector boxes they lose
part of their value. SonoBase (arXiv 2609.19230; SAM2 with an image-pyramid
hybrid encoder pretrained on 53 public ultrasound datasets; weights CC BY-NC 4.0,
code MIT) turns a box prompt into a lesion mask. Per EUS frame, prompts are
  * the annotated largest box (gt), and
  * 82's detector box for that frame, one per seed (the detector of seed s was
    trained on seed s's fit patients only, so its boxes are out-of-fold);
each gives a mask (best of SonoBase's three candidates by predicted IoU). Echo
features as in 74, but inside the mask, with the ring = the mask dilated by a
quarter of its equivalent diameter, minus the mask, restricted to non-black
pixels (inside the ultrasound fan). A frame whose mask is empty or covers less
than 5% of its box keeps 74's box features (coverage is reported).

Arms on the 421 EUS patients, 63's nested folds, seeds 42/123/7 (echo logistic as
in 74): box_gt (74), mask_gt, box_pred (82's echo_predicted_s{seed}), mask_pred;
each alone and late-fused with the fine-tuned GutCore WLE and USFM EUS models.
Paired bootstrap + Holm (63's compare).

    python -m experiments.src.99_sonobase_masks [--limit N]   (needs the SonoBase weights, laptop GPU)
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
import types

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49 = screen.e54, screen.e49
e74 = importlib.import_module("experiments.src.74_eus_echo_features")
from cadsel.joint_fusion_data import _boxes_for  # noqa: E402

ROOT = screen.PROJECT_ROOT
SRC = ROOT / "external_data/third_party/sonobase/src"
WEIGHTS = ROOT / "external_data/weights/sonobase/sonobase_hiera_b_conv_s_conv_t.pt"
DET = ROOT / "external_data/82_lesion_detector"
OUT = ROOT / "experiments/results/99_sonobase_masks"
CACHE = ROOT / "external_data/99_sonobase"
SOURCES = ("gt", "pred_s42", "pred_s123", "pred_s7")


def build():
    model = build_model()  # puts SonoBase's src on the path first
    from nemo_cv.components.models.sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(sam_model=model)


def build_model():
    """SonoBase (SAM2Train with the TriBranch encoder) with the released weights, eval mode, on the GPU if any."""
    sys.path.insert(0, str(SRC))
    # nemo_cv.components/__init__ imports training metrics (torchmetrics), unused for inference
    sys.modules["nemo_cv.components.metrics"] = types.ModuleType("nemo_cv.components.metrics")
    os.environ.setdefault("DATASET_DIR", "unused")
    os.environ.setdefault("ANNOTATION_DIR", "unused")
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(SRC / "configs/analysis"), version_base=None):
        cfg = compose("save_predictions", overrides=[
            "experiment=sonobase", "ckpt_path=x", "output_dir=x", "run_name=x", "model_label=sonobase",
            "model.image_encoder.trunk.branch1.pretrained=false", "model.image_encoder.trunk.branch2.pretrained=false"])
    model = instantiate(OmegaConf.to_container(cfg.model, resolve=True), _recursive_=True, _convert_="all")
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"SonoBase loaded: {len(sd)} tensors, missing {len(missing)}, unexpected {len(unexpected)}", flush=True)
    if missing:
        print("  first missing:", missing[:5], flush=True)
    return model.cuda().eval() if torch.cuda.is_available() else model.eval()


def mask_features(g: np.ndarray, mask: np.ndarray, box) -> np.ndarray:
    """74's 11 echo features with the lesion = mask and the ring = dilated mask minus mask, inside the fan."""
    inner = g[mask]
    d = max(3, int(round(0.25 * 2 * np.sqrt(mask.sum() / np.pi))))
    ring_mask = ndimage.binary_dilation(mask, iterations=d) & ~mask & (g > 5)
    ring = g[ring_mask]
    hist = np.histogram(inner, bins=32, range=(0, 256))[0].astype(np.float64)
    hist /= hist.sum()
    entropy = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    m_in = float(inner.mean())
    m_ring = float(ring.mean()) if ring.size else m_in
    ys, xs = np.nonzero(mask)
    aspect = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    return np.array([m_in, inner.std(), np.percentile(inner, 10), np.percentile(inner, 90), entropy,
                     m_ring, ring.std() if ring.size else 0., m_in / max(m_ring, 1.), m_in - m_ring,
                     inner.std() / max(m_in, 1.), aspect], dtype=np.float64)


def fkey(patient, image) -> str:
    """(patient, file name): paths differ between the laptop and the cluster (82's frame_key)."""
    return f"{patient}|{str(image).replace(chr(92), '/').rsplit('/', 1)[-1]}"


def predicted_box_tables():
    tables = {}
    for seed in e54.SEEDS:
        with np.load(DET / f"EUS_predicted_s{seed}.npz", allow_pickle=False) as d:
            tables[f"pred_s{seed}"] = {fkey(k, i): b for i, k, b in zip(d["image"], d["patient_key"], d["box"])}
    return tables


@torch.no_grad()
def extract(limit: int | None) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / ("frames.npz" if limit is None else f"frames_limit{limit}.npz")
    if path.exists():
        return
    frames = sorted((s for s in screen.get_spec("cadsel").manifest() if s.modality == "EUS"), key=lambda s: str(s.image))
    if limit:
        frames = frames[::max(1, len(frames) // limit)][:limit]
    pred = predicted_box_tables()
    predictor = build()
    rows = {src: [] for src in SOURCES}
    info = {src: [] for src in SOURCES}
    t0 = time.time()
    for i, s in enumerate(frames):
        with Image.open(s.image) as im:
            rgb = np.asarray(im.convert("RGB"))
        g = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
        H, W = g.shape
        gt = _boxes_for(s, W, H)
        prompts = {}
        if gt:
            prompts["gt"] = max(gt, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        key = fkey(s.patient_key, s.image)
        for src in SOURCES[1:]:
            b = pred[src][key] * [W, H, W, H]
            x1, y1, x2, y2 = int(max(0, b[0])), int(max(0, b[1])), int(min(W, b[2])), int(min(H, b[3]))
            prompts[src] = (x1, y1, max(x2, x1 + 5), max(y2, y1 + 5))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            predictor.set_image(rgb)
            for src, box in prompts.items():
                masks, scores, _ = predictor.predict(box=np.array(box, dtype=np.float32), multimask_output=True)
                j = int(np.argmax(scores))
                m = masks[j].astype(bool)
                x1, y1, x2, y2 = box
                barea = max(1, (x2 - x1) * (y2 - y1))
                inside = m[y1:y2, x1:x2].sum() / barea
                outside = (m.sum() - m[y1:y2, x1:x2].sum()) / max(1, m.sum())
                ok = m.sum() >= 16 and inside >= 0.05
                f = mask_features(g, m, box) if ok else None
                rows[src].append((s.patient_key, f, str(s.image)))
                info[src].append((float(scores[j]), float(m.sum() / barea), float(inside), float(outside), ok))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(frames)} EUS frames ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for src in SOURCES:
        out[f"{src}_patient"] = np.array([k for k, _, _ in rows[src]])
        out[f"{src}_ok"] = np.array([f is not None for _, f, _ in rows[src]])
        out[f"{src}_feats"] = np.stack([f if f is not None else np.full(11, np.nan) for _, f, _ in rows[src]])
        out[f"{src}_info"] = np.array([x[:4] for x in info[src]], dtype=np.float64)
        out[f"{src}_image"] = np.array([img for _, _, img in rows[src]])
    np.savez(path, **out)
    print(f"wrote {path} ({time.time() - t0:.0f}s)", flush=True)


def patient_mask_features(src: str, box_fallback: dict) -> tuple[dict, float]:
    """Patient means over frames; a frame without a usable mask contributes its box features instead."""
    with np.load(CACHE / "frames.npz", allow_pickle=False) as d:
        keys, ok, feats = d[f"{src}_patient"], d[f"{src}_ok"], d[f"{src}_feats"]
        images = d[f"{src}_image"]
    per = {}
    for k, o, f, img in zip(keys, ok, feats, images):
        if o:
            per.setdefault(str(k), []).append(f)
        elif (str(k), str(img)) in box_fallback:
            per.setdefault(str(k), []).append(box_fallback[(str(k), str(img))])
    return {k: np.mean(v, 0) for k, v in per.items()}, float(ok.mean())


def frame_box_features(source: str) -> dict:
    """(patient, image) -> 74's box features for the gt box or a seed's predicted box (mask fallback)."""
    frames = [s for s in screen.get_spec("cadsel").manifest() if s.modality == "EUS"]
    pred = predicted_box_tables().get(source)
    out = {}
    for s in frames:
        if pred is None:
            f = e74.frame_features(s)
        else:
            with Image.open(s.image) as im:
                W, H = im.size
            b = pred[fkey(s.patient_key, s.image)] * [W, H, W, H]
            box = (int(max(0, b[0])), int(max(0, b[1])), int(min(W, b[2])), int(min(H, b[3])))
            orig = e74._boxes_for
            e74._boxes_for = lambda sample, W, H, box=box: [(box[0], box[1], max(box[2], box[0] + 5), max(box[3], box[1] + 5))]
            try:
                f = e74.frame_features(s)
            finally:
                e74._boxes_for = orig
        if f is not None:
            out[(s.patient_key, str(s.image))] = f
    return out


def evaluate() -> None:
    import csv
    feats = {"box_gt": e74.patient_features()}
    fallback = frame_box_features("gt")
    feats["mask_gt"], cov_gt = patient_mask_features("gt", fallback)
    coverage = [dict(source="gt", mask_ok_share=cov_gt)]
    per_seed = {}
    for seed in e54.SEEDS:
        with np.load(ROOT / "experiments/results/82_lesion_detector" / f"echo_predicted_s{seed}.npz") as d:
            box_pred = {str(k): v for k, v in zip(d["patient_key"], d["features"])}
        fb = frame_box_features(f"pred_s{seed}")
        mask_pred, cov = patient_mask_features(f"pred_s{seed}", fb)
        coverage.append(dict(source=f"pred_s{seed}", mask_ok_share=cov))
        per_seed[seed] = {"box_pred": box_pred, "mask_pred": mask_pred}
    e92 = importlib.import_module("experiments.src.92_size_grading")
    e92.write(OUT / "mask_coverage.csv", coverage)
    with np.load(CACHE / "frames.npz", allow_pickle=False) as d:
        geo = [dict(source=src, mean_score=float(d[f"{src}_info"][:, 0].mean()),
                    median_mask_over_box=float(np.median(d[f"{src}_info"][:, 1])),
                    median_share_of_box_covered=float(np.median(d[f"{src}_info"][:, 2])),
                    median_share_of_mask_outside_box=float(np.median(d[f"{src}_info"][:, 3]))) for src in SOURCES]
    e92.write(OUT / "mask_geometry.csv", geo)
    for task in ("binary", "subtype"):
        n = len(screen.patient_classes(task))
        for arm in ("box_gt", "mask_gt", "box_pred", "mask_pred"):
            for seed in e54.SEEDS:
                path = OUT / "oof" / f"{arm}__{task}__s{seed}.npz"
                if path.exists():
                    continue
                f = feats[arm] if arm in feats else per_seed[seed][arm]
                rows = []
                for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                    fit_e, sel_e, test_e = ([k for k in part if k in f] for part in (fit, select, test))
                    m = e74.echo_model(np.stack([f[k] for k in fit_e]), np.array([labels[k] for k in fit_e]),
                                       np.stack([f[k] for k in sel_e]), np.array([labels[k] for k in sel_e]), n, seed)
                    p = np.zeros((len(test_e), n))
                    p[:, m.classes_] = m.predict_proba(np.stack([f[k] for k in test_e]))
                    rows.extend((k, fold, labels[k], True, q) for k, q in zip(test_e, p))
                screen.save_oof(OUT, arm, task, seed, rows)
        e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
        groups = e51.load_conditions(("usfm_vitb16", "gutcore_vitl14"), ("wle_model", "eus_model"))
        wle, eus = groups["wle_model", "gutcore_vitl14", task], groups["eus_model", "usfm_vitb16", task]

        def arm_src(arm):
            return lambda s, a=arm: screen.read_oof(OUT / "oof" / f"{a}__{task}__s{s}.npz")

        def aligned(run, ref):
            pos = {k: i for i, k in enumerate(run["patient_key"].tolist())}
            idx = np.array([pos[k] for k in ref["patient_key"].tolist()])
            if not np.array_equal(run["y"][idx], ref["y"]) or not np.array_equal(run["fold"][idx], ref["fold"]):
                raise ValueError("fine-tuned run disagrees with the echo OOF")
            return dict(ref, probs=run["probs_fused"][idx].astype(np.float64))

        def late(arm):
            def f(s):
                ref = arm_src("box_gt")(s)
                e = arm_src(arm)(s)
                if not np.array_equal(e["patient_key"], ref["patient_key"]):
                    raise ValueError(f"{arm} covers different EUS patients")
                parts = [aligned(wle[s], ref), aligned(eus[s], ref), e]
                return dict(ref, probs=np.mean([p["probs"] for p in parts], axis=0))
            return f

        sources = {a: arm_src(a) for a in ("box_gt", "mask_gt", "box_pred", "mask_pred")}
        sources.update({f"late_{a}": late(a) for a in ("box_gt", "mask_gt", "box_pred", "mask_pred")})
        sources["late_wle_usfm"] = lambda s: dict(arm_src("box_gt")(s), probs=np.mean(
            [aligned(wle[s], arm_src("box_gt")(s))["probs"], aligned(eus[s], arm_src("box_gt")(s))["probs"]], axis=0))
        contrasts = [("mask_pred", "box_pred"), ("mask_gt", "box_gt"), ("box_pred", "box_gt"), ("mask_pred", "box_gt"),
                     ("late_mask_pred", "late_box_pred"), ("late_mask_gt", "late_box_gt"),
                     ("late_box_pred", "late_box_gt"), ("late_mask_pred", "late_box_gt"),
                     ("late_mask_pred", "late_wle_usfm")]
        screen.compare(OUT / task, task, sources, contrasts, populations=("eus", "rectum"),
                       recall_classes=screen.patient_classes(task))
        with (OUT / task / "scores.csv").open() as fh:
            for r in csv.DictReader(fh):
                print(f"{task:8s} {r['population']:7s} {r['condition']:15s} bal {float(r['bal']):.3f} "
                      f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}] auroc {float(r['auroc']):.3f}")
        with (OUT / task / "versus.csv").open() as fh:
            for r in csv.DictReader(fh):
                if r["metric"] in ("bal", "auroc"):
                    print(f"  {r['population']:7s} {r['metric']:6s} {r['method']:15s} - {r['reference']:14s} "
                          f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")
    print("mask coverage:", coverage)
    print("mask geometry:", geo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="smoke test on N frames (no evaluation)")
    a = p.parse_args()
    extract(a.limit)
    if a.limit is None:
        evaluate()


if __name__ == "__main__":
    main()
