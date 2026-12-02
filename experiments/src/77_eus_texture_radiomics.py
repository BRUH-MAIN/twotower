"""Fixed-bin texture radiomics for EUS lesions and their 50% surrounding ring."""
from __future__ import annotations

import importlib
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cadsel.joint_fusion_data import _boxes_for

e74 = importlib.import_module("experiments.src.74_eus_echo_features")
screen, e54, e49 = e74.screen, e74.e54, e74.e49
OUT = screen.PROJECT_ROOT / "experiments/results/77_eus_texture_radiomics"
CACHE = screen.PROJECT_ROOT / "external_data/77_eus_texture_radiomics"
BINS = 16
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
FEATURE_NAMES = ("glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy",
                 "short_runs", "long_runs", "run_entropy", "small_zones", "large_zones", "zone_entropy",
                 *(f"haar_{band}_{stat}" for band in ("ll", "lh", "hl", "hh")
                   for stat in ("mean_abs", "sd", "energy")))


def entropy(p):
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def glcm(q, mask):
    matrix = np.zeros((BINS, BINS))
    for dy, dx in DIRECTIONS:
        first = (slice(0, -dy or None), slice(max(0, -dx), min(q.shape[1], q.shape[1]-dx)))
        other = (slice(dy, None), slice(max(0, dx), min(q.shape[1], q.shape[1]+dx)))
        keep = mask[first] & mask[other]
        pair = q[first][keep] * BINS + q[other][keep]
        counts = np.bincount(pair, minlength=BINS**2).reshape(BINS, BINS)
        matrix += counts + counts.T
    p = matrix / max(matrix.sum(), 1)
    distance = np.subtract.outer(np.arange(BINS), np.arange(BINS)) ** 2
    return [(p * distance).sum(), (p / (1 + distance)).sum(), (p ** 2).sum(), entropy(p)]


def runs(q, mask):
    lengths = np.zeros(max(q.shape) + 1)
    for direction in (q, q.T):
        valid = mask if direction is q else mask.T
        rows = np.pad(np.where(valid, direction, -1), ((0, 0), (0, 1)), constant_values=-1).ravel()
        bounds = np.r_[0, np.flatnonzero(rows[1:] != rows[:-1]) + 1, len(rows)]
        real = rows[bounds[:-1]] >= 0
        lengths += np.bincount(np.diff(bounds)[real], minlength=len(lengths))
    return size_features(lengths)


def zones(q, mask):
    sizes = np.zeros(mask.size + 1)
    for level in np.unique(q[mask]):
        connected, n = ndimage.label((q == level) & mask, structure=np.ones((3, 3), int))
        if n:
            sizes += np.bincount(np.bincount(connected.ravel())[1:], minlength=len(sizes))
    return size_features(sizes)


def size_features(counts):
    length = np.arange(1, len(counts), dtype=float)
    p = counts[1:] / max(counts[1:].sum(), 1)
    return [(p / length**2).sum(), (p * length**2).sum(), entropy(p)]


def haar(image, mask):
    a, b, c, d = (image[i: image.shape[0] // 2 * 2:2, j: image.shape[1] // 2 * 2:2]
                   for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    keep = np.logical_and.reduce([mask[i: mask.shape[0] // 2 * 2:2, j: mask.shape[1] // 2 * 2:2]
                                 for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))])
    if not keep.any():
        return [0.] * 12
    out = []
    for band in (a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d):
        z = band[keep] / 2
        out += [np.abs(z).mean(), z.std(), (z ** 2).mean()]
    return out


def frame(sample):
    with Image.open(sample.image) as raw:
        image = np.asarray(raw.convert("L"))
    h, w = image.shape
    boxes = _boxes_for(sample, w, h)
    if not boxes:
        return None
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    dx, dy = (x2 - x1) // 2, (y2 - y1) // 2
    left, top = max(0, x1 - dx), max(0, y1 - dy)
    crop = image[top:min(h, y2 + dy), left:min(w, x2 + dx)]
    inside = np.zeros(crop.shape, bool)
    inside[y1 - top:y2 - top, x1 - left:x2 - left] = True
    q = crop.astype(np.int32) // 16
    g = crop.astype(np.float32) / 255
    values = []
    for region in (inside, ~inside):
        values.extend(glcm(q, region) + runs(q, region) + zones(q, region) + haar(g, region))
    return sample.patient_key, np.array(values)


def extract():
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "features.npz"
    if path.exists():
        return
    samples = [s for s in screen.get_spec("cadsel").manifest() if s.modality == "EUS"]
    result = {}
    for i, s in enumerate(samples, 1):
        row = frame(s)
        if row is not None:
            key, z = row
            result.setdefault(key, []).append(z)
        if i % 250 == 0:
            print(i, "frames", flush=True)
    keys = sorted(result)
    groups = [np.mean(result[k], axis=0) for k in keys]
    if not np.isfinite(groups).all():
        raise ValueError("Nonfinite radiomics feature")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, patient_key=keys, features=np.stack(groups),
             names=[f"{region}_{name}" for region in ("lesion", "ring") for name in FEATURE_NAMES])
    tmp.replace(path)
    print(len(keys), "EUS patients in radiomics cache", flush=True)


def train():
    with np.load(CACHE / "features.npz", allow_pickle=False) as cache:
        texture = dict(zip(cache["patient_key"], cache["features"]))
    echo = e74.patient_features()
    if set(texture) != set(echo):
        raise ValueError("Radiomics and reference echo features cover different patients")
    combined = {k: np.r_[echo[k], texture[k]] for k in echo}
    for task in e49.TASKS:
        n = len(screen.patient_classes(task))
        for seed in e54.SEEDS:
            rows = {"echo_l1": [], "echo_texture_l1": []}
            for fold, fit, select, test, y, paired in screen.splits(task, seed):
                a, v, b = [[k for k in group if k in paired] for group in (fit, select, test)]
                for name, features in (("echo_l1", echo), ("echo_texture_l1", combined)):
                    xa, xv, xb = [np.stack([features[k] for k in group]) for group in (a, v, b)]
                    ya, yv = [[y[k] for k in group] for group in (a, v)]
                    fitted = [make_pipeline(StandardScaler(), LogisticRegression(
                        C=c, l1_ratio=1.0, solver="saga", class_weight="balanced", max_iter=12000,
                        random_state=seed)).fit(xa, ya) for c in (.01, .1, 1., 10.)]
                    model = max(fitted, key=lambda m: e54.bal_acc(np.array(yv), m.predict(xv), n))
                    rows[name].extend((k, fold, y[k], True, p) for k, p in zip(b, model.predict_proba(xb)))
            for name, out in rows.items():
                screen.save_oof(OUT, name, task, seed, out)
            print(task, seed, "complete", flush=True)


def report():
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    groups = e51.load_conditions(("gutcore_vitl14", "usfm_vitb16"))
    for task in e49.TASKS:
        def read(folder, arm, seed):
            return screen.read_oof(folder / "oof" / f"{arm}__{task}__s{seed}.npz")

        def late(arm, seed):
            r = read(OUT if arm != "echo_only" else e74.OUT, arm, seed)
            parts = [r["probs"]]
            for cond, tower in (("wle_model", "gutcore_vitl14"), ("eus_model", "usfm_vitb16")):
                a = groups[cond, tower, task][seed]
                i = np.searchsorted(a["patient_key"], r["patient_key"])
                if not all(np.array_equal(a[k][i], r[k]) for k in ("patient_key", "y", "fold")):
                    raise ValueError("Fine-tuned reference does not share the radiomics fold")
                parts.append(a["probs_fused"][i])
            return dict(r, probs=np.mean(parts, axis=0))

        sources = {
            "echo_l2": lambda s: read(e74.OUT, "echo_only", s),
            "echo_l1": lambda s: read(OUT, "echo_l1", s),
            "echo_texture_l1": lambda s: read(OUT, "echo_texture_l1", s),
            "late_ft_echo": lambda s: late("echo_only", s),
            "late_ft_echo_texture": lambda s: late("echo_texture_l1", s),
        }
        screen.compare(OUT / task, task, sources,
                       [("echo_texture_l1", "echo_l1"), ("echo_texture_l1", "echo_l2"),
                        ("late_ft_echo_texture", "late_ft_echo")], populations=("eus", "rectum"))


if __name__ == "__main__":
    if sys.argv[1:] != ["report"]:
        extract()
        train()
    report()
