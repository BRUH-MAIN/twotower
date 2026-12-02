"""Collapse the two NET grades for a four-class CAD-SEL accuracy readout."""
from __future__ import annotations

import importlib

import numpy as np

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
e70 = importlib.import_module("experiments.src.70_centre_transfer")
ensemble = importlib.import_module("experiments.src.69_wle_first_cascade").ensemble
OUT = screen.PROJECT_ROOT / "experiments/results/75_four_class"
COLLAPSE = np.array([0, 0, 1, 2, 3])


def merge(p):
    return np.column_stack((p[:, :2].sum(1), p[:, 2:]))


def fine_tuned_sources():
    groups = e51.load_conditions(("gutcore_vitl14", "dinov3_vits16", "usfm_vitb16"))
    task = "subtype"
    wle_runs = groups["wle_model", "gutcore_vitl14", task]
    eus_runs = groups["eus_model", "usfm_vitb16", task]
    wle, eus = ensemble(wle_runs), ensemble(eus_runs)
    pos = np.searchsorted(wle["patient_key"], eus["patient_key"])
    echo_probs = []
    for seed in screen.e54.SEEDS:
        echo = screen.read_oof(screen.PROJECT_ROOT / "experiments/results/74_eus_echo_features/oof" /
                               f"echo_only__subtype__s{seed}.npz")
        for key in ("patient_key", "y", "fold", "paired"):
            if not (np.array_equal(wle_runs[seed][key][pos], echo[key])
                    and np.array_equal(eus_runs[seed][key], echo[key])):
                raise ValueError(f"Seed {seed}: WLE, EUS and echo disagree on {key}")
        echo_probs.append(echo["probs"])
    echo = np.mean(echo_probs, axis=0)
    return groups, wle, eus, pos, echo


def main():
    groups, wle, eus, pos, echo = fine_tuned_sources()
    keys, y, probs = wle["patient_key"], wle["y"], wle["probs"]
    paired = np.isin(keys, eus["patient_key"])
    meta = screen.e49.load_metadata()
    late, late_echo = probs.copy(), probs.copy()
    late[pos] = (probs[pos] + eus["probs"]) / 2
    late_echo[pos] = (probs[pos] + eus["probs"] + echo) / 3
    rows, versus = [], []
    cv = {"gutcore_wle": (keys, y, probs), "gutcore_usfm_late": (keys, y, late),
          "gutcore_usfm_echo_late": (keys, y, late_echo),
          "usfm_eus_only": (keys[pos], y[pos], eus["probs"])}
    ext = {}
    for enc in ("gutcore_vitl14", "dinov3_vits16"):
        runs = groups.get(("ext_C2-6_wle_model", enc, "subtype"), {})
        if set(runs) == set(screen.e54.SEEDS):
            r = ensemble(runs)
            ext[f"{enc}_fine_tuned"] = tuple(r[k] for k in ("patient_key", "y", "probs"))
    for enc in ("gutcore", "dinov3"):
        runs = [screen.read_oof(e70.OUT / "frozen" / enc / "oof" / f"wle_only__subtype__s{s}.npz")
                for s in screen.e54.SEEDS]
        ref = runs[0]
        for r in runs[1:]:
            for field in ("patient_key", "y"):
                if not np.array_equal(r[field], ref[field]):
                    raise ValueError(f"{enc} external sets disagree on {field}")
        ext[f"{enc}_frozen"] = ref["patient_key"], ref["y"], np.mean([r["probs"] for r in runs], axis=0)
    for design, panel in (("cv", cv), ("centre1_to_2_6", ext)):
        for pop in ("all", "eus", "rectum", "rectum_eus"):
            results = {}
            for model, (k, labels, p) in panel.items():
                if pop in ("all", "rectum") and model == "usfm_eus_only":
                    continue
                keep = np.ones(len(k), bool)
                if pop in ("eus", "rectum_eus"):
                    keep &= np.isin(k, keys[paired])
                if pop in ("rectum", "rectum_eus"):
                    keep &= np.array([meta[x]["location"] == "rectum" for x in k])
                if not keep.any():
                    continue
                yy, pp = COLLAPSE[labels[keep]], merge(p[keep]).argmax(1)
                hits = yy == pp
                idx = screen.e44.boot_indices(yy, np.random.default_rng(0))
                lo, hi = np.percentile(hits[idx].mean(1), [2.5, 97.5])
                rows.append(dict(design=design, population=pop, model=model, n=int(keep.sum()),
                                 accuracy=hits.mean(), lo=lo, hi=hi,
                                 bal=screen.e54.bal_acc(yy, pp, 4)))
                results[model] = k[keep], yy, hits
            reference = "gutcore_wle" if design == "cv" else "dinov3_frozen"
            if reference not in results:
                continue
            comparisons = []
            pairs = [(model, reference) for model in results if model != reference]
            for enc, frozen in (("gutcore_vitl14", "gutcore_frozen"),
                                ("dinov3_vits16", "dinov3_frozen")):
                model = f"{enc}_fine_tuned"
                if model in results and frozen in results and frozen != reference:
                    pairs.append((model, frozen))
            for model, ref in pairs:
                k, yy, h = results[model]
                rk, ry, rh = results[ref]
                idx = np.searchsorted(rk, k)
                if not np.array_equal(rk[idx], k) or not np.array_equal(ry[idx], yy):
                    raise ValueError("Unaligned paired accuracy comparison")
                delta = h.astype(float) - rh[idx]
                draws = screen.e44.boot_indices(yy, np.random.default_rng(0))
                d = delta[draws].mean(1)
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                comparisons.append(dict(design=design, population=pop, model=model, reference=ref,
                                        n=len(k), delta=delta.mean(), lo=lo, hi=hi, p=p))
            versus.extend(dict(r, p_holm=p) for r, p in zip(
                comparisons, screen.e44.holm([r["p"] for r in comparisons])))
    OUT.mkdir(parents=True, exist_ok=True)
    screen.write_csv(OUT / "scores.csv", rows)
    screen.write_csv(OUT / "versus.csv", versus)


if __name__ == "__main__":
    main()
