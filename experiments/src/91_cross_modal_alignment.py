"""Experiment 91 -- do the frozen WLE and EUS towers share a lesion representation? (2026-12-09, Claude)

User: "go ahead with the first lead then . try it on the laptop." The lead came from Balestriero & LeCun,
"Proving and Improving the Platonic Representation Hypothesis with JEPAs" (arXiv 2610.39302): encoders
trained separately, one per modality, learn the same embedding up to one rotation when their positive
pairs are two observations of one world state ("good views"); with crops or masks ("bad views") the
alignment is only bounded. A patient's WLE and EUS frames are two observations of one lesion, but none of
our towers was trained on such pairs (GutCore, DINOv2, DINOv3: crops; USFM, I-JEPA, V-JEPA 2: masking),
so the theorem guarantees nothing for them. This measures how far a WLE tower's patient embedding is a
rotation of the USFM EUS tower's, i.e. how much lesion-specific structure the two towers share.

Protocol: the paper's ``prh.metrics.alignment`` (github.com/galilai-group/prh-proof, MIT), reimplemented
in NumPy. Patient embedding = mean over the patient's frames of the frozen eval-view features in 54's and
59's caches (lesion crops). Pairs = the patients with both modalities. For each seed (42, 123, 7) and
outer fold of the project's patient-level 5-fold CV, everything (means, rotation, whitening) is fit on the
fold's outer-train pairs (nothing is selected, so no inner select split is needed) and scored on its
test pairs:

  * ``rotation``: one orthogonal map (Procrustes; orthonormal columns when the widths differ) from the
    centred WLE embedding to the centred EUS embedding; each test WLE patient ranks the test EUS patients
    by cosine. ``whitened``: the same after shrunk whitening of each side (equality up to an invertible
    linear map, the paper's ``wR@k``).
  * Per query: rank of its own EUS embedding among the candidates (ties count against), R@1, R@5, and a
    rank AUC ``1 - rank / (candidates - 1)`` (chance 0.5); each patient is a test query once per seed and
    its metrics are averaged over the seeds.
  * Candidate pools (strata): ``any`` test patient; ``subtype``: test patients of the query's subtype;
    ``subtype_centre``: same subtype and centre; ``subtype_size``: same subtype and the same recorded
    lesion size (metadata, 0.1 cm steps; the 2 patients without a size are not queries there). Retrieval
    above chance under ``any`` can come from shared class or centre signal; under ``subtype_centre`` it
    needs lesion-specific signal, and under ``subtype_size`` signal beyond the lesion's size.
  * Populations: ``all`` paired patients; ``rectum``: rectal queries among rectal candidates.
  * Fit-free, per fold (``fold_metrics.csv``): mutual 10-NN of the test rows (chance from 20 shuffles of
    the test pairing) and unbiased linear CKA; plus the mean cosine of a rotated row and its pair.

Controls on the same patients show what an aligned pair looks like here: ``gutcore->dinov2_l (WLE)``
(two encoders of the same frames), and split halves of one encoder (even vs odd frames of the patient in
file-name order, same modality: two observations of one lesion).

Statistics: patient-level bootstrap (44's resampling stratified by subtype, 2,000 resamples) of the metric
minus its chance, Holm per panel (map x population x stratum x metric, across rows) in ``alignment.csv``;
each WLE tower vs GutCore on rank AUC in ``versus_gutcore.csv`` (Holm per panel). Per-patient ranks in
``per_patient.npz`` (git-ignored).

    python -m experiments.src.91_cross_modal_alignment
"""
from __future__ import annotations

import csv
import importlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.data import patient_level_folds
from cadsel.external_datasets import get_spec

e54 = importlib.import_module("experiments.src.54_fusion_operator_screen")
exp44, exp49 = e54.exp44, e54.exp49

OUT = PROJECT_ROOT / "experiments" / "results" / "91_cross_modal_alignment"
# WLE tower -> its feature cache (54's for DINOv3-S, 59's for the rest); every cache holds 54's USFM EUS features
WLE_TOWERS = {"gutcore": "gutcore_vitl14", "gutcore_224": "gutcore_vitl14_224", "dinov2_l": "dinov2_vitl14",
              "dinov3_s": "dinov3_vits16", "ijepa_h": "ijepa_vith14", "vjepa2_l": "vjepa2_vitl16"}
MAPS = ("rotation", "whitened")
POPULATIONS = ("all", "rectum")
STRATA = ("any", "subtype", "subtype_centre", "subtype_size")
METRICS = ("rank_auc", "R@1", "R@5")
SHRINK, K_NN, N_SHUFFLE = 0.1, 10, 20


def cache_file(name: str) -> Path:
    return e54.CACHE_DIR / f"features__{name}__{e54.TOWERS['EUS']}__lesioncrop__v4.npz"


def load_frames() -> tuple[dict, tuple]:
    """WLE tower -> (eval-view features, patients, file names); EUS likewise, checked identical in every cache."""
    wle, eus = {}, None
    for tower, name in WLE_TOWERS.items():
        with np.load(cache_file(name)) as d:
            wle[tower] = (d["WLE_feats"][:, 0].astype(np.float64), d["WLE_patient"], d["WLE_image"])
            e = (d["EUS_feats"][:, 0].astype(np.float64), d["EUS_patient"], d["EUS_image"])
        assert np.isfinite(wle[tower][0]).all(), tower
        if eus is None:
            eus = e
        else:
            assert all(np.array_equal(a, b) for a, b in zip(eus, e)), f"{tower}: EUS features differ from 54's"
    return wle, eus


def patient_means(feats: np.ndarray, patients: np.ndarray, images: np.ndarray, part: str = "all") -> dict:
    """patient -> mean frame feature; ``part`` 'even' / 'odd' keeps alternate frames in file-name order."""
    by = defaultdict(list)
    for i, p in enumerate(patients):
        by[str(p)].append(i)
    out = {}
    for p, idx in by.items():
        idx = sorted(idx, key=lambda i: str(images[i]))
        if part != "all":
            if len(idx) < 2:
                continue
            idx = idx[0::2] if part == "even" else idx[1::2]
        out[p] = feats[idx].mean(0)
    return out


def build_rows(wle: dict, eus: tuple) -> dict:
    """row -> (side A, side B), each patient -> embedding; retrieval goes from A to B."""
    eus_m = patient_means(*eus)
    rows = {f"{t}->usfm": (patient_means(*wle[t]), eus_m) for t in WLE_TOWERS}
    rows["control: gutcore->dinov2_l (WLE)"] = (patient_means(*wle["gutcore"]), patient_means(*wle["dinov2_l"]))
    rows["control: gutcore halves (WLE)"] = (patient_means(*wle["gutcore"], "even"),
                                             patient_means(*wle["gutcore"], "odd"))
    rows["control: usfm halves (EUS)"] = (patient_means(*eus, "even"), patient_means(*eus, "odd"))
    return rows


# --- the paper's maps and scores (prh/align.py, prh/metrics.py), in NumPy -------------------------------------
def procrustes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Orthogonal R (orthonormal rows or columns) maximising tr(R^T a^T b)."""
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    return u @ vt


def whitener(x: np.ndarray) -> np.ndarray:
    """Inverse square root of the covariance of x, shrunk toward isotropy."""
    c = np.cov(x.T)
    c = (1 - SHRINK) * c + SHRINK * np.diag(c).mean() * np.eye(len(c))
    w, v = np.linalg.eigh(c)
    return (v * w ** -0.5) @ v.T


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def mutual_knn(a: np.ndarray, b: np.ndarray, k: int = K_NN) -> float:
    """Mean fraction of shared cosine k-nearest neighbours between paired rows (Huh et al., 2024)."""
    k = min(k, len(a) - 1)

    def knn(x):
        s = normalize(x) @ normalize(x).T
        np.fill_diagonal(s, -np.inf)
        m = np.zeros(s.shape, bool)
        np.put_along_axis(m, np.argsort(-s, axis=1, kind="stable")[:, :k], True, axis=1)
        return m

    return float((knn(a) & knn(b)).sum(1).mean() / k)


def unbiased_cka(a: np.ndarray, b: np.ndarray) -> float:
    """Linear CKA with the unbiased HSIC estimator (Song et al., 2012)."""
    def hsic(K, L):
        m = len(K)
        K, L = K.copy(), L.copy()
        np.fill_diagonal(K, 0)
        np.fill_diagonal(L, 0)
        return ((K * L).sum() + K.sum() * L.sum() / ((m - 1) * (m - 2))
                - 2 * K.sum(0) @ L.sum(1) / (m - 2)) / (m * (m - 3))

    K, L = a @ a.T, b @ b.T
    return float(hsic(K, L) / np.sqrt(hsic(K, K) * hsic(L, L)))


def fit_and_score(a_tr, b_tr, a_te, b_te) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Cosine similarity of every test A row (mapped) to every test B row, per map; all fitting on train rows."""
    mu_a, mu_b = a_tr.mean(0), b_tr.mean(0)
    va, vb, ta, tb = a_tr - mu_a, b_tr - mu_b, a_te - mu_a, b_te - mu_b
    rot = procrustes(va, vb)
    wa, wb = whitener(va), whitener(vb)
    wrot = procrustes(va @ wa, vb @ wb)
    sims = {"rotation": normalize(ta @ rot) @ normalize(tb).T,
            "whitened": normalize(ta @ wa @ wrot) @ normalize(tb @ wb).T}
    return sims, ta, tb, ta @ rot


def ranks(sim: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per query: candidates other than its own pair scoring >= the pair (ties against), and pool size."""
    beat = (sim >= np.diag(sim)[:, None]) & cand
    np.fill_diagonal(beat, False)
    return beat.sum(1), cand.sum(1)


# --- run ------------------------------------------------------------------------------------------------------
def run() -> tuple[dict, list, dict, dict]:
    spec = get_spec("cadsel")
    samples = spec.manifest()
    meta = exp49.load_metadata()
    info = {s.patient_key: (s.subtype, s.center) for s in samples}
    rectal = {k: meta[k]["location"] == "rectum" for k in info}
    size = {k: meta[k]["size"] for k in info}
    wle, eus = load_frames()
    rows = build_rows(wle, eus)
    paired = set(rows["gutcore->usfm"][0]) & set(rows["gutcore->usfm"][1])
    print(f"{len(paired)} patients with both modalities ({sum(rectal[p] for p in paired)} rectal)", flush=True)
    records: dict = defaultdict(lambda: defaultdict(list))   # (row, map, pop, stratum) -> patient -> [(rank, n)]
    fold_rows = []
    for seed in e54.SEEDS:
        folds = patient_level_folds(samples, n_folds=e54.N_FOLDS, seed=seed, strata_key=spec.strata_key)
        for k, (outer_train, test) in enumerate(folds):
            tr_keys, te_keys = {s.patient_key for s in outer_train}, {s.patient_key for s in test}
            assert not tr_keys & te_keys
            for name, (A, B) in rows.items():
                keys = paired & set(A) & set(B)
                tr, te = sorted(keys & tr_keys), sorted(keys & te_keys)
                stack = lambda side, ks: np.stack([side[p] for p in ks])   # noqa: E731
                sims, ta, tb, rot_a = fit_and_score(stack(A, tr), stack(B, tr), stack(A, te), stack(B, te))
                sub = np.array([info[p][0] for p in te])
                cen = np.array([info[p][1] for p in te])
                cm = np.array([size[p] for p in te])
                same_sub = sub[:, None] == sub[None, :]
                same_size = np.abs(cm[:, None] - cm[None, :]) < 0.05   # NaN compares False, so no pool
                for pop in POPULATIONS:
                    pm = np.ones(len(te), bool) if pop == "all" else np.array([rectal[p] for p in te])
                    base = pm[:, None] & pm[None, :]
                    cands = {"any": base, "subtype": base & same_sub,
                             "subtype_centre": base & same_sub & (cen[:, None] == cen[None, :]),
                             "subtype_size": base & same_sub & same_size}
                    for stratum, cand in cands.items():
                        for m, sim in sims.items():
                            rank, n = ranks(sim, cand)
                            for i in np.flatnonzero(pm & (n >= 2)):
                                records[(name, m, pop, stratum)][te[i]].append((int(rank[i]), int(n[i])))
                rng = np.random.default_rng(seed * 100 + k)
                fold_rows.append({
                    "row": name, "seed": seed, "fold": k, "n_train": len(tr), "n_test": len(te),
                    "mknn": mutual_knn(ta, tb),
                    "mknn_chance": float(np.mean([mutual_knn(ta, tb[rng.permutation(len(te))])
                                                  for _ in range(N_SHUFFLE)])),
                    "cka": unbiased_cka(ta, tb),
                    "cos_rotation": float(np.mean(np.sum(normalize(rot_a) * normalize(tb), 1)))})
    return records, fold_rows, info, rectal


def per_patient(rec: dict, keys: list) -> dict:
    """metric -> (value, chance) per patient, each averaged over the seeds in which the patient was a query."""
    r = [np.array(rec[k], float) for k in keys]
    return {"rank_auc": (np.array([(1 - x[:, 0] / (x[:, 1] - 1)).mean() for x in r]), np.full(len(r), 0.5)),
            "R@1": (np.array([(x[:, 0] == 0).mean() for x in r]), np.array([(1 / x[:, 1]).mean() for x in r])),
            "R@5": (np.array([(x[:, 0] < 5).mean() for x in r]),
                    np.array([(np.minimum(5, x[:, 1]) / x[:, 1]).mean() for x in r]))}


def boot(keys: list, info: dict) -> np.ndarray:
    y = np.unique([info[k][0] for k in keys], return_inverse=True)[1]
    return exp44.boot_indices(y, np.random.default_rng(0))


def write_csv(path: Path, rows: list) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(records: dict, fold_rows: list, info: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(k[0] for k in records))
    rows = []
    for m in MAPS:
        for pop in POPULATIONS:
            for stratum in STRATA:
                for metric in METRICS:
                    panel = []
                    for name in names:
                        rec = records[(name, m, pop, stratum)]
                        keys = sorted(rec)
                        v, c = per_patient(rec, keys)[metric]
                        idx = boot(keys, info)
                        d, lo, hi, p = exp49.delta(v[idx].mean(1), c[idx].mean(1))
                        panel.append({"row": name, "map": m, "population": pop, "stratum": stratum,
                                      "metric": metric, "n": len(keys), "value": float(v.mean()),
                                      "chance": float(c.mean()), "delta": d, "lo": lo, "hi": hi, "p": p})
                    for r, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                        r["p_holm"] = ph
                    rows += panel
    write_csv(OUT / "alignment.csv", rows)

    versus = []
    for m in MAPS:
        for pop in POPULATIONS:
            for stratum in STRATA:
                base = records[("gutcore->usfm", m, pop, stratum)]
                panel = []
                for t in WLE_TOWERS:
                    if t == "gutcore":
                        continue
                    rec = records[(f"{t}->usfm", m, pop, stratum)]
                    keys = sorted(set(base) & set(rec))
                    a, g = per_patient(rec, keys)["rank_auc"][0], per_patient(base, keys)["rank_auc"][0]
                    idx = boot(keys, info)
                    d, lo, hi, p = exp49.delta(a[idx].mean(1), g[idx].mean(1))
                    panel.append({"tower": t, "map": m, "population": pop, "stratum": stratum, "metric": "rank_auc",
                                  "n": len(keys), "gutcore": float(g.mean()), "value": float(a.mean()),
                                  "delta": d, "lo": lo, "hi": hi, "p": p})
                for r, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                    r["p_holm"] = ph
                versus += panel
    write_csv(OUT / "versus_gutcore.csv", versus)
    write_csv(OUT / "fold_metrics.csv", fold_rows)

    flat = {f"{'|'.join(k)}": np.array([(p, *r) for p, rs in v.items() for r in rs], dtype=object)
            for k, v in records.items()}
    np.savez(OUT / "per_patient.npz", **{k: v.astype(str) for k, v in flat.items()})

    print("\nrank AUC (chance 0.5) and R@1 [chance], 3 seeds averaged per patient; Holm per panel")
    for m in MAPS:
        for pop in POPULATIONS:
            print(f"\n== {m}, {pop} ==")
            print(f"{'row':38s}" + "".join(f"{s:>31s}" for s in STRATA))
            for name in names:
                cells = []
                for stratum in STRATA:
                    get = {r["metric"]: r for r in rows if (r["row"], r["map"], r["population"], r["stratum"])
                           == (name, m, pop, stratum)}
                    a, r1 = get["rank_auc"], get["R@1"]
                    cells.append(f"{a['value']:.3f} (h{a['p_holm']:.3f}) R1 {r1['value']:.3f}[{r1['chance']:.3f}]")
                print(f"{name:38s}" + "".join(f"{c:>31s}" for c in cells))
    print("\nfit-free, mean over 15 folds: mutual 10-NN [shuffled-pair chance], unbiased CKA, cos after rotation")
    for name in names:
        fr = [r for r in fold_rows if r["row"] == name]
        mean = lambda key: np.mean([r[key] for r in fr])   # noqa: E731
        print(f"{name:38s} mknn {mean('mknn'):.3f} [{mean('mknn_chance'):.3f}]  cka {mean('cka'):.3f}  "
              f"cos {mean('cos_rotation'):.3f}  n_test ~{mean('n_test'):.0f}")
    print(f"\nwrote {OUT}")


def main() -> None:
    records, fold_rows, info, _ = run()
    report(records, fold_rows, info)


if __name__ == "__main__":
    main()
