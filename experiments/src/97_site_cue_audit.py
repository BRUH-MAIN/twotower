"""Experiment 97: does the centre signature change WLE predictions? (literature round 6, lead 6; Codex E1;
Claude, 2026-12-09)

70 showed that frozen GutCore lesion-crop features identify Center-1 vs Centres
2-6 among NET G1 patients (AUROC 0.987). A probe shows what a representation
contains; this asks whether those cues drive diagnosis, with paired input
interventions on the same frames (frozen GutCore ViT-L/14 at 336 px, the eval
view of 59's cache):

  * crop: the lesion crop as cached (largest box + 10% padding), re-extracted
    as a check against 59's cache;
  * crop_greyworld: the same crop after grey-world colour normalisation of the
    whole frame (each channel scaled to the frame's mean grey), removing the
    processor's global colour cast;
  * background: the full frame with the padded lesion box filled with the
    frame's mean colour (lesion removed, context, borders and overlays kept);
  * full: the full frame.

Analyses on patient means (63's nested folds, seeds 42/123/7):
  * site probe per input, as in 70 (NET G1 patients, 5-fold CV x 3 seeds,
    standardised logistic C 0.1);
  * diagnosis from each input (standardised logistic, C on select): how much
    of the label is reachable from the background alone;
  * paired shift: the head trained on crop features scored on the same test
    patients' greyworld features (crop->greyworld) vs on their crop features.

    python -m experiments.src.97_site_cue_audit [--batch 8]
"""
from __future__ import annotations

import argparse
import importlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from scipy.stats import rankdata

from cadsel.joint_fusion_data import _boxes_for, _lesion_crop

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e59 = importlib.import_module("experiments.src.59_endoscopy_tower_screen")
e94 = importlib.import_module("experiments.src.94_eus_correction")
e92 = importlib.import_module("experiments.src.92_size_grading")
OUT = screen.PROJECT_ROOT / "experiments/results/97_site_cue_audit"
CACHE = screen.PROJECT_ROOT / "external_data/97_site_cue"
VARIANTS = ("crop", "crop_greyworld", "background", "full")


def greyworld(im: Image.Image) -> Image.Image:
    a = np.asarray(im, dtype=np.float32)
    means = a.reshape(-1, 3).mean(0)
    a = np.clip(a * (means.mean() / np.maximum(means, 1e-3)), 0, 255).astype(np.uint8)
    return Image.fromarray(a)


class Variant(Dataset):
    def __init__(self, samples, variant: str, img: int):
        self.samples, self.variant = samples, variant
        self.tf = T.Resize((img, img))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        with Image.open(s.image) as im0:
            im = im0.convert("RGB")
        if self.variant == "crop":
            im = _lesion_crop(im, s, 0.1)
        elif self.variant == "crop_greyworld":
            im = _lesion_crop(greyworld(im), s, 0.1)
        elif self.variant == "background":
            W, H = im.size
            boxes = _boxes_for(s, W, H)
            a = np.asarray(im).copy()
            if boxes:
                x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                px, py = int(0.1 * (x2 - x1)), int(0.1 * (y2 - y1))
                a[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)] = a.reshape(-1, 3).mean(0)
            im = Image.fromarray(a)
        arr = np.asarray(self.tf(im), dtype=np.uint8)
        return torch.from_numpy(arr.transpose(2, 0, 1).copy())


@torch.no_grad()
def extract(batch: int) -> dict:
    t = e59.TOWERS["gutcore"]
    base = np.load(e59.cache_path("gutcore"))
    samples = screen.get_spec("cadsel").manifest()
    by_key = {(s.patient_key, str(s.image).replace(chr(92), "/").rsplit("/", 1)[-1]): s
              for s in samples if s.modality == "WLE"}
    keys = list(zip(base["WLE_patient"].tolist(), base["WLE_image"].tolist()))
    frames = [by_key[k] for k in keys]
    out = {"patient": base["WLE_patient"], "cached_crop": base["WLE_feats"][:, 0].astype(np.float32)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    CACHE.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        path = CACHE / f"gutcore_{v}.npy"
        if path.exists():
            out[v] = np.load(path)
            continue
        if model is None:
            model = t["build"](Path(os.environ[t["env"]])).to(device).eval()
            mean, std = (torch.tensor(x, device=device).view(1, 3, 1, 1) for x in t["norm"])
        loader = DataLoader(Variant(frames, v, t["img"]), batch_size=batch, num_workers=0)
        feats, t0 = [], time.time()
        for x in loader:
            x = (x.to(device).float() / 255 - mean) / std
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feats.append(model(x).float().cpu().numpy())
        out[v] = np.concatenate(feats)
        np.save(path, out[v])
        print(f"{v}: {out[v].shape} in {time.time() - t0:.0f}s", flush=True)
    return out


def patient_means(feats, patients):
    by = {}
    for f, p in zip(feats, patients):
        by.setdefault(str(p), []).append(f)
    return {k: np.mean(v, 0).astype(np.float64) for k, v in by.items()}


def auc(pos, score):
    r = rankdata(score)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def site_probe(feats: dict, centre: dict, subtype: dict) -> float:
    keys = sorted(k for k in feats if subtype[k] == "NET_G1")
    y = np.array([centre[k] == "Center-1" for k in keys], dtype=int)
    X = np.stack([feats[k] for k in keys])
    p = np.zeros(len(keys))
    for s in e54.SEEDS:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
            p[te] += m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / len(e54.SEEDS)
    return auc(y == 1, p)


def heads(per: dict) -> None:
    """OOF per input variant, plus crop-trained heads scored on greyworld test features."""
    for task in ("binary", "subtype"):
        n = len(screen.patient_classes(task))
        for seed in e54.SEEDS:
            names = [*VARIANTS, "crop_to_greyworld"]
            if all((OUT / "oof" / f"{c}__{task}__s{seed}.npz").exists() for c in names):
                continue
            rows = {c: [] for c in names}
            for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                yf, ys = np.array([labels[k] for k in fit]), np.array([labels[k] for k in select])
                for v in VARIANTS:
                    Xf, Xs, Xt = (np.stack([per[v][k] for k in part]) for part in (fit, select, test))
                    sc = StandardScaler().fit(Xf)
                    C = e94.choose_C(sc.transform(Xf), yf, sc.transform(Xs), ys, n, seed, (0.001, 0.01, 0.1, 1.0))
                    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                           random_state=seed).fit(sc.transform(Xf), yf)
                    targets = [(v, Xt)]
                    if v == "crop":
                        targets.append(("crop_to_greyworld", np.stack([per["crop_greyworld"][k] for k in test])))
                    for name, X in targets:
                        p = np.zeros((len(test), n))
                        p[:, m.classes_] = m.predict_proba(sc.transform(X))
                        rows[name].extend(zip(test, [fold] * len(test), [labels[k] for k in test],
                                              [k in paired for k in test], p))
            for c, data in rows.items():
                screen.save_oof(OUT, c, task, seed, data)
            print(f"{task} s{seed}: heads fitted", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    raw = extract(a.batch)
    d = np.abs(raw["crop"] - raw["cached_crop"]).max() / np.abs(raw["cached_crop"]).max()
    cos = np.mean(np.sum(raw["crop"] * raw["cached_crop"], 1) /
                  (np.linalg.norm(raw["crop"], axis=1) * np.linalg.norm(raw["cached_crop"], axis=1)))
    print(f"re-extracted crop vs 59's cache: max rel diff {d:.4f}, mean cosine {cos:.5f}", flush=True)
    samples = screen.get_spec("cadsel").manifest()
    centre = {s.patient_key: s.center for s in samples}
    subtype = {s.patient_key: s.subtype for s in samples}
    per = {v: patient_means(raw[v], raw["patient"]) for v in VARIANTS}
    probe = [dict(input=v, site_auroc=site_probe(per[v], centre, subtype)) for v in VARIANTS]
    e92.write(OUT / "site_probe.csv", probe)
    print("site probe, Center-1 vs Centres 2-6 among NET G1:", *(f"{r['input']} {r['site_auroc']:.3f}" for r in probe))
    heads(per)
    for task in ("binary", "subtype"):
        sources = {c: (lambda s, c=c, t=task: screen.read_oof(OUT / "oof" / f"{c}__{t}__s{s}.npz"))
                   for c in (*VARIANTS, "crop_to_greyworld")}
        screen.compare(OUT / task, task, sources,
                       [("background", "crop"), ("full", "crop"), ("crop_greyworld", "crop"),
                        ("crop_to_greyworld", "crop")],
                       recall_classes=screen.patient_classes(task))
        import csv
        with (OUT / task / "scores.csv").open() as fh:
            for r in csv.DictReader(fh):
                print(f"{task:8s} {r['population']:7s} {r['condition']:18s} bal {float(r['bal']):.3f} "
                      f"[{float(r['bal_lo']):.3f}, {float(r['bal_hi']):.3f}] auroc {float(r['auroc']):.3f}")
        with (OUT / task / "versus.csv").open() as fh:
            for r in csv.DictReader(fh):
                if r["metric"] in ("bal", "auroc"):
                    print(f"  {r['population']:7s} {r['metric']:6s} {r['method']:18s} - {r['reference']:5s} "
                          f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")


if __name__ == "__main__":
    main()
