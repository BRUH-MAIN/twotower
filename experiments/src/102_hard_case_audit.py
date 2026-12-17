"""Experiment 102: audit of the recurrent hard cases, from locked OOF predictions
(literature round 7, lead 2; Codex E1, agy 8; Claude session executor, 2026-12-10).

Nothing is refitted and no label is changed or excluded: this ranks patients for a later blinded reader review
and describes who the recurrent errors are.

Sources (3-seed probability ensembles, outer-test OOF predictions, nested folds of 63):
  primary    two_tower_ft  fine-tuned GutCore+USFM two-tower (34/51 condition mixed_usfm_vitb16), all 641
  agreement  wle_ft        fine-tuned GutCore WLE (lesion-local WLE image)
             hc            93's hand-crafted WLE colour/vessel/surface features (logistic)
             clinical      92's clinical logistic (age, sex, size, location)
             eus_ft        fine-tuned USFM EUS model (EUS patients only)
  explanatory background    97's background-only GutCore head (lesion boxes blacked out)

FLAG RULE (fixed before looking at any ranking): a patient is flagged in a task when (1) confident learning
(cleanlab 2.9 find_label_issues, prune_by_noise_rate, on the primary 3-seed ensemble over all 641 patients)
marks its recorded label as an issue, and (2) the error recurs: the primary model's argmax differs from the
recorded label in EACH of the three seeds. Ranking score = self-confidence P(recorded label) of the primary
ensemble (lower = more suspect). Strata:
  * PRIMARY: rectal non-NETs in the binary task (recorded non-NET, predicted NET);
  * secondary: NETs in the subtype task whose suggested class (primary ensemble argmax) is the other grade
    (G1 recorded / G2 suggested, and G2 / G1).
Agreement: for every patient, how many agreement sources (available ones) are also confident-learning
issues under their own ensemble. Stability: per-seed confident-learning flag sets (primary, one seed at a time),
pairwise Jaccard.

Tabulations (counts; sparse cells stay counts, no tests): flag rate by exact non-NET subtype, centre, size band
(< 0.5, 0.5-1, 1-2, >= 2 cm, missing), EUS availability, WLE frame count (1, 2-3, 4-6, >= 7) and background-only
P(recorded label) tercile within the stratum; the same for the G1/G2 stratum without subtype.

READER MONTAGE (prepared here, NOT run: reader time is the user's call). Rectal non-NETs: the flagged cases with
the lowest self-confidence, at most 20; G1/G2: at most 8 flagged (lowest self-confidence first, alternating G2-
and G1-recorded). Each flagged case gets one control drawn (numpy seed 0, without replacement) from the
UNflagged patients of the same stratum and recorded class, matched on centre and size band (fallback: size
band, then any). Cases are shuffled and given random IDs; each montage shows the case's WLE frames (up to 8,
annotated box outlined) and EUS frames (up to 6), no text but the case ID. Readers (blind to flag status, scores
and the recorded label) give: most likely diagnosis (NET G1 / NET G2 / NET grade unclear / leiomyoma / lipoma /
non-neoplastic / cannot tell), confidence 1-5, images adequate to decide (yes/no), notes.
GATE (applies once readers have scored): yield = share of cases whose reader diagnosis disagrees with the
recorded label or whose images are rated inadequate. The ranking is supported if flagged yield > control yield
with one-sided Fisher exact p < 0.05 in the rectal non-NET montage; a similar yield falsifies the ranking even
if readers find isolated mistakes. Without pathology review the wording is "suspected discordance" or "image
ambiguity", never "label error".

Montage images and their key hold patient images and labels: they go to the git-ignored
logs/round7-leads-2026-12-10/102_montage/ only, never into the repo, never to any hosted service.

    python -m experiments.src.102_hard_case_audit                # rank + tabulate + montage
    python -m experiments.src.102_hard_case_audit --no-montage
Outputs: experiments/results/102_hard_case_audit/{flags,tabulation,agreement,stability,montage_design}.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib
import itertools
from collections import Counter, defaultdict

import numpy as np
from cleanlab.filter import find_label_issues
from PIL import Image, ImageDraw

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49 = screen.e54, screen.e49
e92 = importlib.import_module("experiments.src.92_size_grading")
from cadsel.joint_fusion_data import _boxes_for  # noqa: E402

OUT = screen.PROJECT_ROOT / "experiments/results/102_hard_case_audit"
MONTAGE = screen.PROJECT_ROOT / "logs/round7-leads-2026-12-10/102_montage"
R = screen.PROJECT_ROOT / "experiments/results"
N_RECTAL, N_GRADE = 20, 8
SIZE_BANDS = ((0, 0.5, "<0.5"), (0.5, 1.0, "0.5-1"), (1.0, 2.0, "1-2"), (2.0, np.inf, ">=2"))


def sources(task):
    e96 = importlib.import_module("experiments.src.96_reporting")
    oof = lambda d, name: (lambda s: screen.read_oof(R / d / "oof" / f"{name}__{task}__s{s}.npz"))
    return {"two_tower_ft": e92.finetuned("mixed_usfm_vitb16", "gutcore_vitl14", task),
            "wle_ft": e92.finetuned("wle_model", "gutcore_vitl14", task),
            "hc": oof("93_wle_handcrafted", "hc_only"),
            "clinical": e92.clinical("clinical", task),
            "eus_ft": e96.models(task)["eus"]["eus"],
            "background": oof("97_site_cue_audit", "background")}


def load(task):
    """name -> (keys, y, per-seed probs (3, n, K)), every source checked against seed-wise keys and labels."""
    out = {}
    for name, src in sources(task).items():
        runs = [src(s) for s in e54.SEEDS]
        keys, y = runs[0]["patient_key"], runs[0]["y"]
        for r in runs:
            assert np.array_equal(r["patient_key"], keys) and np.array_equal(r["y"], y), name
            assert np.allclose(r["probs"].sum(1), 1, atol=1e-4), name
        out[name] = (keys, y, np.stack([r["probs"] / r["probs"].sum(1, keepdims=True) for r in runs]))
    ref = out["two_tower_ft"][0]
    for name, (keys, y, _) in out.items():
        pos = {k: i for i, k in enumerate(ref.tolist())}
        assert all(k in pos for k in keys), name
        assert np.array_equal(out["two_tower_ft"][1][[pos[k] for k in keys]], y), name
    return out


def cl_issues(y, p):
    return find_label_issues(y, p, filter_by="prune_by_noise_rate")


def size_band(s):
    if np.isnan(s):
        return "missing"
    return next(b for lo, hi, b in SIZE_BANDS if lo <= s < hi)


def frame_band(n):
    return "1" if n == 1 else "2-3" if n <= 3 else "4-6" if n <= 6 else ">=7"


def patient_info():
    samples = screen.get_spec("cadsel").manifest()
    meta = e49.load_metadata()
    info = defaultdict(lambda: dict(wle=[], eus=[]))
    for s in samples:
        d = info[s.patient_key]
        d.update(centre=s.center, subtype=s.subtype)
        d["wle" if s.modality == "WLE" else "eus"].append(s)
    for k, d in info.items():
        d.update(size=meta[k]["size"], rectal=meta[k]["location"] == "rectum", n_wle=len(d["wle"]),
                 has_eus=bool(d["eus"]))
        d["wle"].sort(key=lambda s: s.image)
        d["eus"].sort(key=lambda s: s.image)
    return info


def analyse(task, data, info):
    keys, y, P = data["two_tower_ft"]
    classes = screen.patient_classes(task)
    ens = P.mean(0)
    issue = cl_issues(y, ens)
    recurrent = np.all(P.argmax(2) != y[None], axis=0)
    flag = issue & recurrent
    selfconf = ens[np.arange(len(y)), y]
    suggested = ens.argmax(1)
    # agreement sources, aligned to the primary order
    pos = {k: i for i, k in enumerate(keys.tolist())}
    agree = {}
    for name in ("wle_ft", "hc", "clinical", "eus_ft"):
        k2, y2, P2 = data[name]
        iss = cl_issues(y2, P2.mean(0))
        col = np.full(len(keys), np.nan)
        col[[pos[k] for k in k2]] = iss
        agree[name] = col
    kb, yb, Pb = data["background"]
    bg = np.full(len(keys), np.nan)
    bg[[pos[k] for k in kb]] = Pb.mean(0)[np.arange(len(yb)), yb]
    # per-seed stability of the confident-learning issue set
    per_seed = [cl_issues(y, P[i]) for i in range(len(e54.SEEDS))]
    stability = []
    for (i, a), (j, b) in itertools.combinations(enumerate(per_seed), 2):
        stability.append(dict(task=task, seed_a=e54.SEEDS[i], seed_b=e54.SEEDS[j], n_a=int(a.sum()), n_b=int(b.sum()),
                              jaccard=float((a & b).sum() / max((a | b).sum(), 1))))
    stability.append(dict(task=task, seed_a="all3", seed_b="", n_a=int(np.all(per_seed, 0).sum()),
                          n_b=int((np.sum(per_seed, 0) >= 2).sum()), jaccard=None))
    rows = []
    for i, k in enumerate(keys):
        d = info[k]
        avail = [n for n in agree if not np.isnan(agree[n][i])]
        rows.append(dict(task=task, patient_key=k, recorded=classes[y[i]], subtype=d["subtype"], centre=d["centre"],
                         rectal=d["rectal"], size=d["size"], size_band=size_band(d["size"]), has_eus=d["has_eus"],
                         n_wle=d["n_wle"], frame_band=frame_band(d["n_wle"]), self_confidence=float(selfconf[i]),
                         suggested=classes[suggested[i]], cl_issue=bool(issue[i]), recurrent=bool(recurrent[i]),
                         flag=bool(flag[i]), background_p_recorded=float(bg[i]),
                         **{f"issue_{n}": (None if np.isnan(agree[n][i]) else bool(agree[n][i])) for n in agree},
                         n_sources=len(avail), n_sources_agree=int(sum(agree[n][i] for n in avail))))
    return rows, stability


def strata(rows):
    """(stratum name, rows) for the primary and secondary audits."""
    rect = [r for r in rows if r["task"] == "binary" and r["rectal"] and r["recorded"] == "non-NET"]
    grade = [r for r in rows if r["task"] == "subtype" and r["recorded"] in ("NET_G1", "NET_G2")]
    for r in grade:   # secondary flag: the suggested class must be the other grade
        r["flag"] = r["flag"] and {r["recorded"], r["suggested"]} == {"NET_G1", "NET_G2"}
    return [("rectal_non_net", rect), ("net_grade", grade)]


def tabulate(name, rs):
    out = []
    bg = np.array([r["background_p_recorded"] for r in rs])
    cuts = np.nanquantile(bg, [1 / 3, 2 / 3])
    for r, b in zip(rs, bg):
        r["background_tercile"] = "missing" if np.isnan(b) else ("low" if b <= cuts[0] else "mid" if b <= cuts[1] else "high")
    factors = ["recorded", "centre", "size_band", "has_eus", "frame_band", "background_tercile"]
    if name == "rectal_non_net":
        factors.insert(0, "subtype")
    for f in factors:
        for level in sorted({str(r[f]) for r in rs}):
            members = [r for r in rs if str(r[f]) == level]
            n_flag = sum(r["flag"] for r in members)
            out.append(dict(stratum=name, factor=f, level=level, n=len(members), flagged=n_flag,
                            rate=n_flag / len(members)))
    return out


def agreement_rows(name, rs):
    out = []
    for flagged in (True, False):
        members = [r for r in rs if r["flag"] == flagged]
        for n_src in sorted({r["n_sources"] for r in members}):
            m = [r for r in members if r["n_sources"] == n_src]
            c = Counter(r["n_sources_agree"] for r in m)
            out.append(dict(stratum=name, flagged=flagged, n_sources=n_src, n=len(m),
                            **{f"agree_{j}": c.get(j, 0) for j in range(n_src + 1)}))
        for src in ("wle_ft", "hc", "clinical", "eus_ft"):
            vals = [r[f"issue_{src}"] for r in members if r[f"issue_{src}"] is not None]
            out.append(dict(stratum=name, flagged=flagged, source=src, n=len(vals), issue_share=float(np.mean(vals)) if vals else None))
    return out


def design_montage(stratum_rows):
    rng = np.random.default_rng(0)
    cases = []
    for name, rs in stratum_rows:
        flagged = sorted([r for r in rs if r["flag"]], key=lambda r: r["self_confidence"])
        if name == "net_grade":
            g2 = [r for r in flagged if r["recorded"] == "NET_G2"]
            g1 = [r for r in flagged if r["recorded"] == "NET_G1"]
            flagged = [r for pair in itertools.zip_longest(g2, g1) for r in pair if r is not None]
            flagged = flagged[:N_GRADE]
        else:
            flagged = flagged[:N_RECTAL]
        pool = [r for r in rs if not r["flag"]]
        used = set()
        for r in flagged:
            cands = None
            for keys in (("centre", "size_band"), ("size_band",), ()):
                c = [q for q in pool if q["patient_key"] not in used and q["recorded"] == r["recorded"]
                     and all(q[k] == r[k] for k in keys)]
                if c:
                    cands, match = c, "+".join(keys) or "none"
                    break
            cases.append(dict(stratum=name, role="flagged", match="", **pick(r)))
            if cands is None:
                continue
            q = cands[int(rng.integers(len(cands)))]
            used.add(q["patient_key"])
            cases.append(dict(stratum=name, role="control", match=match, **pick(q)))
    order = rng.permutation(len(cases))
    ids = rng.choice(np.arange(100, 1000), size=len(cases), replace=False)
    for rank, i in enumerate(order):
        cases[i]["case_id"] = f"C{ids[rank]}"
        cases[i]["position"] = rank
    return sorted(cases, key=lambda c: c["position"])


def pick(r):
    return {k: r[k] for k in ("patient_key", "recorded", "subtype", "centre", "size", "size_band", "has_eus",
                              "n_wle", "self_confidence", "suggested", "background_p_recorded", "n_sources_agree")}


def frame_tile(sample, h=320):
    with Image.open(sample.image) as im:
        im = im.convert("RGB")
        W, H = im.size
        draw = ImageDraw.Draw(im)
        for x1, y1, x2, y2 in _boxes_for(sample, W, H) or []:
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 255), width=max(2, W // 300))
        return im.resize((max(1, round(W * h / H)), h))


def build_montage(cases, info):
    MONTAGE.mkdir(parents=True, exist_ok=True)
    made = []
    for c in cases:
        d = info[c["patient_key"]]
        rows = [[frame_tile(s) for s in d["wle"][:8]]]
        if d["eus"]:
            rows.append([frame_tile(s) for s in d["eus"][:6]])
        lines = [r[i:i + 4] for r in rows for i in range(0, len(r), 4)]
        width = max(sum(t.width for t in ln) + 8 * (len(ln) - 1) for ln in lines)
        height = sum(ln[0].height for ln in lines) + 8 * (len(lines) - 1) + 48
        canvas = Image.new("RGB", (width, height), (24, 24, 24))
        ImageDraw.Draw(canvas).text((8, 12), c["case_id"], fill=(255, 255, 255))
        y0 = 48
        for ln in lines:
            x0 = 0
            for t in ln:
                canvas.paste(t, (x0, y0))
                x0 += t.width + 8
            y0 += ln[0].height + 8
        path = MONTAGE / f"{c['case_id']}.jpg"
        canvas.save(path, quality=90)
        made.append(dict(case_id=c["case_id"], file=path.name, width=width, height=height,
                         n_wle_shown=len(rows[0]), n_eus_shown=len(rows[1]) if len(rows) > 1 else 0))
    write(MONTAGE / "KEY_do_not_show_readers.csv", cases)
    write(MONTAGE / "reader_form.csv", [dict(case_id=c["case_id"], reader="", diagnosis="", confidence_1to5="",
                                             images_adequate_yes_no="", notes="") for c in cases])
    write(MONTAGE / "montage_files.csv", made)
    return made


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-montage", action="store_true")
    args = ap.parse_args()
    info = patient_info()
    rows, stab = [], []
    for task in ("binary", "subtype"):
        r, s = analyse(task, load(task), info)
        rows += r
        stab += s
    st = strata(rows)
    tab, agr = [], []
    for name, rs in st:
        tab += tabulate(name, rs)
        agr += agreement_rows(name, rs)
    flags = [dict(stratum=name, **{k: v for k, v in r.items()}) for name, rs in st for r in rs if r["flag"]]
    write(OUT / "flags.csv", sorted(flags, key=lambda r: (r["stratum"], r["self_confidence"])))
    write(OUT / "tabulation.csv", tab)
    write(OUT / "agreement.csv", agr)
    write(OUT / "stability.csv", stab)
    cases = design_montage(st)
    write(OUT / "montage_design.csv", [dict(stratum=c["stratum"], role=c["role"], match=c["match"],
                                            centre=c["centre"], size_band=c["size_band"], recorded=c["recorded"])
                                       for c in sorted(cases, key=lambda c: (c["stratum"], c["role"]))])
    if not args.no_montage:
        made = build_montage(cases, info)
        print(f"montage: {len(made)} cases in {MONTAGE}")
    for name, rs in st:
        n_flag = sum(r["flag"] for r in rs)
        print(f"\n{name}: {n_flag} flagged of {len(rs)} "
              f"(confident-learning issues {sum(r['cl_issue'] for r in rs)}, recurrent errors {sum(r['recurrent'] for r in rs)})")
        for t in tab:
            if t["stratum"] == name:
                print(f"  {t['factor']:18s} {t['level']:16s} n {t['n']:4d} flagged {t['flagged']:3d} ({t['rate']:.2f})")
    print("\nagreement of independent sources (confident-learning issue share)")
    for a in agr:
        if "source" in a:
            print(f"  {a['stratum']:15s} flagged={a['flagged']!s:5s} {a['source']:9s} n {a['n']:4d} share "
                  f"{a['issue_share'] if a['issue_share'] is None else round(a['issue_share'], 3)}")
    print("\nper-seed stability (primary, confident-learning issue sets)")
    for s in stab:
        print(f"  {s}")


if __name__ == "__main__":
    main()
