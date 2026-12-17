"""Experiment 103: patient-balanced multi-positive and set-level same-patient projectors (extends 98)
(literature round 7, lead 3; Codex B1; Claude session executor, 2026-12-10).

98's residual projector (1024 -> 256 -> 1024, zero-initialised output, frozen GutCore frame features of 59's
cache, eval view + 4 augmented views), InfoNCE temperature 0.1, AdamW lr 1e-3, 1000 steps with snapshots at
100/300/1000, fit patients only. Arms:
  identity      no training (reference)
  same_patient  98's pair objective exactly (two different frames of one patient, uniform patient batches of 128);
                retrained here as the MATCHED control so its select-split G2 thresholds exist
  multipos      patient-balanced multi-positive InfoNCE: 128 patients per batch (>= 2 frames), 2-4 distinct frames
                each (random view each), every other item of the same patient is a positive; per item the loss
                averages the positive log-probabilities, then items are averaged within patient and patients
                averaged (each patient weighs the same). Same-centre negatives mixed in: each batch draws up to 32
                patients from one random centre (among centres with >= 4 eligible fit patients), the rest uniformly.
  set           set-level positives: patients with >= 4 frames are split into two disjoint frame subsets (at most 4
                frames each), each pooled (mean of projected views, then normalised); patients with 2-3 frames use
                two single frames; symmetric pair InfoNCE; same batch sampler as multipos.
  supcon        multipos + w * SupCon on the batch's different-patient means with the EXACT subtype as label (fit
                labels only), anchors weighted 1 / (class count in batch); w in {0.1, 0.25} chosen on select.
  descriptive   98's locked same_image OOFs (98's augmentation control), read from 98's results.
Readout: 98's standardised logistic head on patient-mean projected eval-view features, C on select; snapshot (and
w) chosen on select by the head's balanced accuracy, per task. 63's nested folds, seeds 42/123/7.

PRIMARY contrasts (Holm per task x population x metric, populations all and rectum): multipos - same_patient,
set - same_patient, supcon - same_patient. Secondary family (own Holm): multipos - identity, same_patient - identity
(98 reproduced?), supcon - multipos, same_patient - same_image98.
Grading panel (subtype heads, NETs only; populations net, net_rectal): G2 AP of q = p(G2)/(p(G1)+p(G2)) (3-seed
ensemble), and G2 recall at the threshold giving G1 specificity 0.90 on that seed-fold's SELECT NETs (calls
averaged over seeds), test G1 specificity reported beside it; same three primary contrasts, Holm per metric.
GATE (fixed before scoring): a new arm wins if it beats same_patient on subtype balanced accuracy with Holm p < 0.05
on all patients and a positive delta on rectal patients, OR on G2 recall at the select-fixed G1 specificity with
Holm p < 0.05 while test G1 specificity is not lower by more than 0.02. More G2 calls with only lower G1
specificity are not a win.

Laptop GPU (or CPU), ~1 h.
    python -m experiments.src.103_multipositive_projector
Outputs: experiments/results/103_multipositive_projector/{binary,subtype}/{scores,versus}.csv,
{binary,subtype}/secondary/, grading_{scores,versus}.csv, choices.csv, oof/
"""
from __future__ import annotations

import csv
import importlib
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e98 = importlib.import_module("experiments.src.98_same_lesion_projector")
e94 = importlib.import_module("experiments.src.94_eus_correction")
e92 = importlib.import_module("experiments.src.92_size_grading")
OUT = screen.PROJECT_ROOT / "experiments/results/103_multipositive_projector"
ARMS = ("identity", "same_patient", "multipos", "set", "supcon")
NEW = ("multipos", "set", "supcon")
SUP_W = (0.1, 0.25)
CHECKPOINTS, BATCH, TAU, LR = e98.CHECKPOINTS, e98.BATCH, e98.TAU, e98.LR
CENTRE_K, SPEC = 32, 0.90


def sample_batch(rng, pool, centre_of, by_centre):
    """128 patients: up to CENTRE_K from one random eligible centre, the rest uniformly from the pool."""
    eligible = [c for c, ks in by_centre.items() if len(ks) >= 4]
    c = eligible[rng.integers(len(eligible))]
    first = list(rng.choice(by_centre[c], size=min(CENTRE_K, len(by_centre[c])), replace=False))
    taken = set(first)
    rest = [k for k in pool if k not in taken]
    more = list(rng.choice(rest, size=min(BATCH - len(first), len(rest)), replace=False))
    return first + more


def multipos_loss(z, owner):
    """Patient-balanced multi-positive InfoNCE over normalised items z with patient ids owner (tensor)."""
    s = z @ z.T / TAU
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    s = s.masked_fill(eye, -1e9)
    logp = s - torch.logsumexp(s, dim=1, keepdim=True)
    pos = (owner[:, None] == owner[None, :]) & ~eye
    item = -(logp * pos).sum(1) / pos.sum(1).clamp(min=1)
    # average items within patient, then patients
    uniq, inv = torch.unique(owner, return_inverse=True)
    per_patient = torch.zeros(len(uniq), device=z.device).index_add_(0, inv, item)
    counts = torch.zeros(len(uniq), device=z.device).index_add_(0, inv, torch.ones_like(item))
    return (per_patient / counts).mean()


def supcon_loss(m, labels):
    """SupCon on patient means m (normalised) with subtype labels; anchors weighted 1 / class count."""
    s = m @ m.T / TAU
    eye = torch.eye(len(m), dtype=torch.bool, device=m.device)
    s = s.masked_fill(eye, -1e9)
    logp = s - torch.logsumexp(s, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    has = pos.sum(1) > 0
    if not has.any():
        return torch.zeros((), device=m.device)
    anchor = -(logp * pos).sum(1)[has] / pos.sum(1)[has]
    cnt = torch.bincount(labels, minlength=int(labels.max()) + 1).float()
    w = 1.0 / cnt[labels[has]]
    return (anchor * w).sum() / w.sum()


def train(feats, frames, fit, arm, seed, device, centre_of, sub_labels=None, w_sup=0.0):
    if arm == "same_patient":
        return e98.train(feats, frames, fit, arm, seed, device)
    rng = np.random.default_rng(seed)
    idx_fit = [i for k in fit for i in frames[k]]
    mu, sd = feats[idx_fit, 0].mean(0), feats[idx_fit, 0].std(0) + 1e-6
    X = torch.tensor((feats - mu) / sd, device=device)
    pool = [k for k in fit if len(frames[k]) >= 2]
    by_centre = defaultdict(list)
    for k in pool:
        by_centre[centre_of[k]].append(k)
    torch.manual_seed(seed)
    proj = e98.Projector().to(device)
    opt = torch.optim.AdamW(proj.parameters(), lr=LR, weight_decay=1e-4)
    snaps = {}
    for step in range(1, max(CHECKPOINTS) + 1):
        batch = sample_batch(rng, pool, centre_of, by_centre)
        if arm in ("multipos", "supcon"):
            rows, views, owner = [], [], []
            for j, k in enumerate(batch):
                fr = frames[k]
                m = min(len(fr), int(rng.integers(2, 5)))
                chosen = rng.choice(fr, size=m, replace=False)
                rows += list(chosen)
                views += list(rng.integers(1, 5, size=m))
                owner += [j] * m
            z = nn.functional.normalize(proj(X[rows, views]), dim=1)
            own = torch.tensor(owner, device=device)
            loss = multipos_loss(z, own)
            if arm == "supcon":
                nb = len(batch)
                means = torch.zeros(nb, z.shape[1], device=device).index_add_(0, own, z)
                means = nn.functional.normalize(means, dim=1)
                lab = torch.tensor([sub_labels[k] for k in batch], device=device)
                loss = loss + w_sup * supcon_loss(means, lab)
        else:   # set
            rows, views, owner = [], [], []          # owner = 2 j (subset a) or 2 j + 1 (subset b)
            for j, k in enumerate(batch):
                fr = list(rng.permutation(frames[k]))
                if len(fr) >= 4:
                    h = len(fr) // 2
                    sa, sb = fr[:h][:4], fr[h:][:4]
                else:
                    sa, sb = fr[:1], fr[1:2]
                for side, subset in enumerate((sa, sb)):
                    rows += list(subset)
                    views += list(rng.integers(1, 5, size=len(subset)))
                    owner += [2 * j + side] * len(subset)
            z = nn.functional.normalize(proj(X[rows, views]), dim=1)
            own = torch.tensor(owner, device=device)
            pooled = torch.zeros(2 * len(batch), z.shape[1], device=device).index_add_(0, own, z)
            pooled = nn.functional.normalize(pooled, dim=1)      # mean then normalise = sum then normalise
            za, zb = pooled[0::2], pooled[1::2]
            logits = za @ zb.T / TAU
            target = torch.arange(len(za), device=device)
            loss = (nn.functional.cross_entropy(logits, target) + nn.functional.cross_entropy(logits.T, target)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in CHECKPOINTS:
            snaps[step] = {k: v.detach().clone() for k, v in proj.state_dict().items()}
    return snaps, (mu, sd)


def head(P, fit, select, test, labels, n, seed):
    Xf, Xs, Xt = (np.stack([P[k] for k in part]) for part in (fit, select, test))
    yf, ys = np.array([labels[k] for k in fit]), np.array([labels[k] for k in select])
    sc = StandardScaler().fit(Xf)
    C = e94.choose_C(sc.transform(Xf), yf, sc.transform(Xs), ys, n, seed, (0.001, 0.01, 0.1, 1.0))
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed).fit(sc.transform(Xf), yf)
    out = []
    for X in (Xs, Xt):
        p = np.zeros((len(X), n))
        p[:, m.classes_] = m.predict_proba(sc.transform(X))
        out.append(p)
    return e54.bal_acc(ys, out[0].argmax(1), n), out[1], out[0]


def g2_q(p):
    return p[:, 1] / np.maximum(p[:, 0] + p[:, 1], 1e-12)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats, frames = e98.load()
    centre_of = {s.patient_key: s.center for s in screen.get_spec("cadsel").manifest()}
    tasks = ("binary", "subtype")
    choices = []
    for seed in e54.SEEDS:
        if all((OUT / "oof" / f"{a}__{t}__s{seed}.npz").exists() for a in ARMS for t in tasks):
            continue
        rows = {(a, t): [] for a in ARMS for t in tasks}
        g2 = {a: [] for a in ARMS}
        splits = {t: list(screen.splits(t, seed)) for t in tasks}
        for fold in range(len(splits["binary"])):
            _, fit, select, test, _, _ = splits["binary"][fold]
            assert tuple(splits["subtype"][fold][1:4]) == (fit, select, test), "task folds differ"
            sub_labels = splits["subtype"][fold][4]
            keys = fit + select + test
            for arm in ARMS:
                if arm == "identity":
                    idx_fit = [i for k in fit for i in frames[k]]
                    cands = {(0, None): (None, (feats[idx_fit, 0].mean(0), feats[idx_fit, 0].std(0) + 1e-6))}
                elif arm == "supcon":
                    cands = {}
                    for w in SUP_W:
                        snaps, norm = train(feats, frames, fit, arm, seed * 100 + fold, device, centre_of,
                                            {k: sub_labels[k] for k in fit}, w)
                        cands.update({(s, w): (st, norm) for s, st in snaps.items()})
                else:
                    snaps, norm = train(feats, frames, fit, arm, seed * 100 + fold, device, centre_of)
                    cands = {(s, None): (st, norm) for s, st in snaps.items()}
                projected = {c: e98.project(feats, frames, keys, st, nm, device) for c, (st, nm) in cands.items()}
                for t in tasks:
                    _, _, _, _, labels, paired = splits[t][fold]
                    n = len(screen.patient_classes(t))
                    best = None
                    for c, P in projected.items():
                        sel, pt, ps = head(P, fit, select, test, labels, n, seed)
                        if best is None or sel > best[0] + 1e-12:
                            best = (sel, c, pt, ps)
                    sel, c, pt, ps = best
                    rows[(arm, t)].extend(zip(test, [fold] * len(test), [labels[k] for k in test],
                                              [k in paired for k in test], pt))
                    choices.append(dict(seed=seed, fold=fold, arm=arm, task=t, step=c[0], w=c[1], select_bal=sel))
                    if t == "subtype":
                        ys = np.array([labels[k] for k in select])
                        qs = g2_q(ps)
                        thr = np.quantile(qs[ys == 0], SPEC)
                        qt = g2_q(pt)
                        g2[arm] += [(k, labels[k], float(q > thr)) for k, q in zip(test, qt) if labels[k] in (0, 1)]
                    print(f"s{seed} fold {fold} {arm:12s} {t:7s}: step {c[0]} w {c[1]} select bal {sel:.3f}", flush=True)
        for (a, t), data in rows.items():
            screen.save_oof(OUT, a, t, seed, data)
        for a, data in g2.items():
            k, y, call = zip(*sorted(data))
            np.savez(OUT / "oof" / f"{a}__g2calls__s{seed}.npz", patient_key=np.array(k), y=np.array(y), call=np.array(call))
    if choices:
        e92.write(OUT / "choices.csv", choices)
    report()


def report():
    for t in ("binary", "subtype"):
        src = {a: (lambda s, a=a, t=t: screen.read_oof(OUT / "oof" / f"{a}__{t}__s{s}.npz")) for a in ARMS}
        src["same_image98"] = lambda s, t=t: screen.read_oof(e98.OUT / "oof" / f"same_image__{t}__s{s}.npz")
        rc = screen.patient_classes(t) if t == "subtype" else ()
        screen.compare(OUT / t, t, src, [(a, "same_patient") for a in NEW], populations=("all", "rectum"),
                       recall_classes=rc)
        screen.compare(OUT / t / "secondary", t, src,
                       [("multipos", "identity"), ("same_patient", "identity"), ("supcon", "multipos"),
                        ("same_patient", "same_image98")], populations=("all", "rectum"), recall_classes=rc)
    grading()
    summary()


def grading():
    meta = e49.load_metadata()
    q, calls = {}, {}
    for a in ARMS:
        runs = [screen.read_oof(OUT / "oof" / f"{a}__subtype__s{s}.npz") for s in e54.SEEDS]
        keys, y = runs[0]["patient_key"], runs[0]["y"]
        net = y <= 1
        q[a] = (keys[net], y[net], np.mean([g2_q(r["probs"]) for r in runs], 0)[net])
        cs = []
        for s in e54.SEEDS:
            with np.load(OUT / "oof" / f"{a}__g2calls__s{s}.npz") as d:
                assert np.array_equal(d["patient_key"], keys[net])
                cs.append(d["call"])
        calls[a] = np.mean(cs, 0)
    keys, y = q["identity"][0], q["identity"][1]
    pops = {"net": np.ones(len(keys), bool), "net_rectal": np.array([meta[k]["location"] == "rectum" for k in keys])}
    scores, versus = [], []
    for pop, mask in pops.items():
        yy = y[mask]
        idx = e44.boot_indices(yy, np.random.default_rng(0))
        samp, point = defaultdict(dict), defaultdict(dict)
        for a in ARMS:
            s, c = q[a][2][mask], calls[a][mask]
            pos = yy == 1
            samp["g2_ap"][a] = e92.boot_ap(pos, s, idx)
            point["g2_ap"][a] = e92.ap(pos, s)
            samp["g2_recall_at_spec90"][a] = np.array([c[r][pos[r]].mean() for r in idx])
            point["g2_recall_at_spec90"][a] = float(c[pos].mean())
            scores.append(dict(population=pop, arm=a, n=len(yy), n_g2=int(pos.sum()), g2_ap=point["g2_ap"][a],
                               g2_recall_at_spec90=point["g2_recall_at_spec90"][a], g1_specificity=float(1 - c[~pos].mean())))
        for m in samp:
            panel = []
            for a in NEW:
                d = samp[m][a] - samp[m]["same_patient"]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1., 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                panel.append(dict(population=pop, metric=m, arm=a, reference="same_patient", n=len(yy),
                                  score=point[m][a], ref_score=point[m]["same_patient"],
                                  delta=point[m][a] - point[m]["same_patient"], lo=lo, hi=hi, p=p))
            versus += [dict(r, p_holm=ph) for r, ph in zip(panel, e44.holm([r["p"] for r in panel]))]
    e92.write(OUT / "grading_scores.csv", scores)
    e92.write(OUT / "grading_versus.csv", versus)


def summary():
    for t in ("binary", "subtype"):
        for sub in ("", "secondary"):
            d = OUT / t / sub if sub else OUT / t
            with (d / "versus.csv").open() as fh:
                for r in csv.DictReader(fh):
                    if r["metric"] in ("bal", "auroc", "recall_NET_G2", "recall_NET_G1"):
                        print(f"{t:7s} {sub or 'primary':9s} {r['population']:6s} {r['metric']:13s} {r['method']:12s} - "
                              f"{r['reference']:12s} {float(r['score']):.3f} vs {float(r['ref_score']):.3f} "
                              f"{float(r['delta']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] Holm {float(r['p_holm']):.3f}")
    for name in ("grading_scores.csv", "grading_versus.csv"):
        with (OUT / name).open() as fh:
            for r in csv.DictReader(fh):
                print("  " + " ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
