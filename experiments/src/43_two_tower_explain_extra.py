"""Experiment 43 (extra) -- quantitative checks behind the reading of the 43 plots.

Everything here is computed from files 43 and 41 already wrote (seed-42 nested
runs, one fold model per patient), so it needs no GPU and no dataset images:

  1. Does saliency location relate to correctness? Per run and modality, the
     patient-level pool-weighted mean of (box_share - box_area) -- how much more
     Grad-CAM mass sits in the lesion box than a uniform map would put there --
     and of peak_in_box, ranked against correct vs wrong patients (AUROC; 0.5 =
     no relation) with a patient bootstrap CI.
  2. How consistent are errors across the 7 towers, against a crude
     independence expectation from the mean error rate?
  3. Which class do errors land in, per tower?
  4. Who are the patients all 7 towers get wrong (or right)?
  5. What does adding EUS do: mean change in the true class's probability
     (fused - WLE-only) by class, and net prediction flips on paired patients.

    python -m experiments.src.43_two_tower_explain_extra
"""

from __future__ import annotations

import csv
import glob
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "43_two_tower_explain"
OOF = ROOT / "results" / "41_two_tower_ablation" / "oof"
BACKBONES = ["efficientnet_b0", "resnet50", "convnext_tiny", "mobilenet_v3_large", "mobilevit_s", "deit_s",
             "dinov3_vits16"]
CLASSES = {"binary": ["NET", "non-NET"], "subtype": ["NET_G1", "NET_G2", "Leiomyoma", "Lipoma", "NonNeoplasm"]}
SEED = 42
rng = np.random.default_rng(0)


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def run_files(bb: str, task: str):
    p = glob.glob(f"{D}/joint_{bb}__{task}__*__s{SEED}__patients.csv")
    f = glob.glob(f"{D}/joint_{bb}__{task}__*__s{SEED}__frames.csv")
    assert len(p) == 1 and len(f) == 1, (bb, task)
    return p[0], f[0]


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, weights=ranks) / cnt)[inv]        # average tied ranks
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot_ci(score, correct, n: int = 1000):
    score, correct = np.asarray(score), np.asarray(correct, bool)
    idx, vals = np.arange(len(score)), []
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        a = auroc(score[b][correct[b]], score[b][~correct[b]])
        if a == a:
            vals.append(a)
    return np.percentile(vals, [2.5, 97.5])


def saliency_vs_correctness() -> None:
    print("=" * 100)
    print("1. saliency location vs correctness (AUROC of score for ranking correct above wrong; 0.5 = no relation)")
    for task in ("binary", "subtype"):
        print(f"\n--- {task}")
        print(f"{'backbone':22}{'mod':5}{'n_ok':>6}{'n_wrong':>8}{'lift ok':>9}{'lift wrong':>11}"
              f"{'AUROC lift':>11}{'95% CI':>16}{'AUROC peak':>11}")
        summary = defaultdict(list)
        for bb in BACKBONES:
            pf, ff = run_files(bb, task)
            pts = {r["patient_key"]: r for r in read(pf)}
            agg = defaultdict(lambda: defaultdict(list))
            for r in read(ff):
                try:
                    bs, ba = float(r["box_share"]), float(r["box_area"])
                except ValueError:
                    continue
                if bs != bs or ba != ba:
                    continue
                a = agg[(r["patient_key"], r["modality"])]
                a["w"].append(float(r["pool_weight"]))
                a["lift"].append(bs - ba)
                a["peak"].append(int(r["peak_in_box"]))
            for mod in ("WLE", "EUS"):
                lift, peak, correct = [], [], []
                for k in (k for k in agg if k[1] == mod):
                    a = agg[k]
                    w = np.array(a["w"])
                    w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
                    lift.append(float((w * np.array(a["lift"])).sum()))
                    peak.append(float((w * np.array(a["peak"])).sum()))
                    correct.append(pts[k[0]]["pred"] == pts[k[0]]["y"])
                correct, lift, peak = np.array(correct), np.array(lift), np.array(peak)
                a_l, a_p = auroc(lift[correct], lift[~correct]), auroc(peak[correct], peak[~correct])
                lo, hi = boot_ci(lift, correct)
                summary[mod].append((a_l, lo, hi, a_p))
                print(f"{bb:22}{mod:5}{correct.sum():6d}{(~correct).sum():8d}{lift[correct].mean():+9.3f}"
                      f"{lift[~correct].mean():+11.3f}{a_l:11.3f}{f'[{lo:.2f},{hi:.2f}]':>16}{a_p:11.3f}")
        for mod in ("WLE", "EUS"):
            s = np.array(summary[mod])
            sig = int(((s[:, 1] > 0.5) | (s[:, 2] < 0.5)).sum())
            print(f"  >> {task} {mod}: mean AUROC(lift) {s[:, 0].mean():.3f} (range {s[:, 0].min():.3f}-"
                  f"{s[:, 0].max():.3f}); runs whose 95% CI excludes 0.5: {sig}/7; "
                  f"mean AUROC(peak) {s[:, 3].mean():.3f}")


def error_consistency() -> None:
    print("\n" + "=" * 100)
    print("2. error consistency across towers (patient-level; independence expectation uses the mean error rate)")
    for task in ("binary", "subtype"):
        wrong, per_err = defaultdict(int), []
        for bb in BACKBONES:
            rows = read(run_files(bb, task)[0])
            for r in rows:
                wrong[r["patient_key"]] += int(r["pred"] != r["y"])
            per_err.append(sum(r["pred"] != r["y"] for r in rows) / len(rows))
        cnt, n, pbar = Counter(wrong.values()), len(wrong), float(np.mean(per_err))
        exp = [comb(7, k) * pbar**k * (1 - pbar) ** (7 - k) * n for k in range(8)]
        print(f"\n--- {task}: N={n}, per-tower error rate mean {pbar:.3f} (range {min(per_err):.3f}-{max(per_err):.3f})")
        print("  towers wrong:  " + " ".join(f"{k:>5d}" for k in range(8)))
        print("  observed n:    " + " ".join(f"{cnt.get(k, 0):>5d}" for k in range(8)))
        print("  indep. expect: " + " ".join(f"{x:>5.1f}" for x in exp))
        print(f"  wrong in all 7: {cnt.get(7, 0)}; wrong in >=6: {cnt.get(6, 0) + cnt.get(7, 0)}; "
              f"right in all 7: {cnt.get(0, 0)}")


def error_destinations() -> None:
    print("\n" + "=" * 100)
    print("3. predicted class among wrong predictions (share of errors), per tower")
    for task in ("binary", "subtype"):
        cl = CLASSES[task]
        print(f"\n--- {task}   (errors -> predicted class)")
        print(f"{'backbone':22}" + "".join(f"{c:>12}" for c in cl) + f"{'n_err':>8}")
        for bb in BACKBONES:
            rows = read(run_files(bb, task)[0])
            c = Counter(int(r["pred"]) for r in rows if r["pred"] != r["y"])
            tot = sum(c.values())
            print(f"{bb:22}" + "".join(f"{c.get(i, 0) / tot:12.2f}" for i in range(len(cl))) + f"{tot:8d}")
        ytrue = Counter(int(r["y"]) for r in rows)
        print(f"  true class counts (n={len(rows)}): " + ", ".join(f"{cl[i]}={ytrue[i]}" for i in range(len(cl))))


def consistently_wrong() -> None:
    print("\n" + "=" * 100)
    print("4. patients all 7 towers get wrong / right")
    for task in ("binary", "subtype"):
        cl, wrong, meta = CLASSES[task], defaultdict(int), {}
        for bb in BACKBONES:
            for r in read(run_files(bb, task)[0]):
                wrong[r["patient_key"]] += int(r["pred"] != r["y"])
                meta[r["patient_key"]] = (int(r["y"]), r["centre"], r["paired"])
        allp = list(wrong)
        print(f"\n=== {task}")
        for label, sel in (("wrong in all 7", [p for p in allp if wrong[p] == 7]),
                           ("right in all 7", [p for p in allp if wrong[p] == 0])):
            cc = Counter(cl[meta[p][0]] for p in sel)
            tot = Counter(cl[meta[p][0]] for p in allp)
            ct = Counter(meta[p][1] for p in sel)
            allc = Counter(m[1] for m in meta.values())
            paired = sum(meta[p][2] == "1" for p in sel)
            print(f"  {label}: n={len(sel)}")
            print("    class : " + ", ".join(f"{k}={cc[k]}/{tot[k]} ({cc[k] / tot[k]:.0%})" for k in cl))
            print("    centre: " + ", ".join(f"{k}={ct[k]}/{allc[k]}" for k in sorted(allc)))
            print(f"    has EUS: {paired}/{len(sel)} (cohort {sum(m[2] == '1' for m in meta.values())}/{len(allp)})")
        if task == "binary":
            print("  all-7-wrong binary patients:", ", ".join(sorted(p for p in allp if wrong[p] == 7)))


def eus_effect() -> None:
    print("\n" + "=" * 100)
    print("5. what adding EUS does on paired patients (n=421): mean change in P(true class) and prediction flips")
    for task in ("binary", "subtype"):
        cl = CLASSES[task]
        print(f"\n--- {task}")
        print(f"{'backbone':22}" + "".join(f"{c[:10]:>11}" for c in cl) + f"{'flips':>7}{'w->r':>6}{'r->w':>6}{'net':>5}")
        for bb in BACKBONES:
            f = sorted(glob.glob(str(OOF / f"joint_{bb}__{task}__*fusion-gated*lesioncrop__nested0.2__s{SEED}.npz")))
            d = np.load(f[0])
            sel, y = d["paired"], d["y"][d["paired"]]
            pf, pw = d["probs_fused"][sel], d["probs_wle_only"][sel]
            idx = np.arange(sel.sum())
            dp = pf[idx, y] - pw[idx, y]
            pred_f, pred_w = pf.argmax(1), pw.argmax(1)
            flip = pred_f != pred_w
            w2r = int(((pred_w != y) & (pred_f == y)).sum())
            r2w = int(((pred_w == y) & (pred_f != y)).sum())
            print(f"{bb:22}" + "".join(f"{dp[y == c].mean():+11.3f}" for c in range(len(cl)))
                  + f"{int(flip.sum()):7d}{w2r:6d}{r2w:6d}{w2r - r2w:+5d}")
        print("  (counts per class on paired patients: "
              + ", ".join(f"{cl[c]}={int((y == c).sum())}" for c in range(len(cl))) + ")")
        net = np.zeros(len(cl), int)
        for bb in BACKBONES:
            f = sorted(glob.glob(str(OOF / f"joint_{bb}__{task}__*fusion-gated*lesioncrop__nested0.2__s{SEED}.npz")))
            d = np.load(f[0])
            sel, y = d["paired"], d["y"][d["paired"]]
            pred_f, pred_w = d["probs_fused"][sel].argmax(1), d["probs_wle_only"][sel].argmax(1)
            for c in range(len(cl)):
                m = y == c
                net[c] += int(((pred_w != y) & (pred_f == y) & m).sum()) - int(((pred_w == y) & (pred_f != y) & m).sum())
        print("  net flips (wrong->right minus right->wrong) by TRUE class, summed over the 7 towers: "
              + ", ".join(f"{cl[c]}={net[c]:+d}" for c in range(len(cl))))


if __name__ == "__main__":
    saliency_vs_correctness()
    error_consistency()
    error_destinations()
    consistently_wrong()
    eus_effect()
