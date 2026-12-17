"""Experiment 111: do EUS frames carry a picture-in-picture (PIP) WLE inset, and do the lesion crops include it?
(literature round 7, lead 11 check; Claude session executor, 2026-12-10).

The CAD-SEL paper says WLE and EUS were captured on an integrated picture-in-picture display. If an EUS still
shows a colour endoscopy inset, an "EUS" tower could be reading WLE. Checked by pixel statistics only (no image
is viewed or sent anywhere):

  EUS frames: the miniprobe image is greyscale, so a WLE inset is a large connected region of high chroma
  (max - min of RGB > 40). Per frame: largest high-chroma component after a 3x3 opening (2 iterations), its area
  fraction, bounding-box fill ratio and position. Inset candidate = area >= 2% of the frame and fill >= 0.5
  (text, callipers and small colour marks fall below this). Its mean RGB is kept: an endoscopy inset is reddish
  (R > max(G, B) + 20), a colour-Doppler box or a coloured logo usually is not. Overlap: share of the candidate's pixels inside the
  lesion crop the towers see (largest annotated box + 10% padding per side, cadsel _lesion_crop), and the share
  of the crop covered by it.
  WLE frames (reverse check): a greyscale EUS inset in a colour frame = a large connected region of low chroma
  (< 12) at mid brightness (40-230 on the max channel), same size / fill rule.

Outputs: experiments/results/111_pip_inset_check/summary.csv (per modality x centre counts); per-frame table in
the git-ignored logs/round7-leads-2026-12-10/111_frames.csv.
    python -m experiments.src.111_pip_inset_check
"""
from __future__ import annotations

import csv
import importlib
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

# Workers only need numpy / PIL / scipy: torch and the harness are imported inside main(), so the spawned
# processes stay small.
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/results/111_pip_inset_check"
FRAMES = ROOT / "logs/round7-leads-2026-12-10/111_frames.csv"
MIN_AREA, MIN_FILL = 0.02, 0.5


def pixel_boxes(yolo, W, H):
    """cadsel.joint_fusion_data._boxes_for on already-parsed YOLO rows (same rounding, same degenerate filter)."""
    out = []
    for _c, cx, cy, bw, bh in yolo:
        x1, x2 = int(max(0, (cx - bw / 2) * W)), int(min(W, (cx + bw / 2) * W))
        y1, y2 = int(max(0, (cy - bh / 2) * H)), int(min(H, (cy + bh / 2) * H))
        if x2 - x1 > 4 and y2 - y1 > 4:
            out.append((x1, y1, x2, y2))
    return out


def analyse(args):
    path, yolo, modality, centre, patient = args
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.int16)
    H, W = a.shape[:2]
    chroma = a.max(2) - a.min(2)
    if modality == "EUS":
        mask = chroma > 40
    else:
        v = a.max(2)
        mask = (chroma < 12) & (v > 40) & (v < 230)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)), iterations=2)
    lab, n = ndimage.label(mask)
    row = dict(image=os.path.basename(path), modality=modality, centre=centre, patient=patient, width=W, height=H,
               masked_share=float(mask.mean()), area=0.0, fill=0.0, cx=None, cy=None, candidate=False,
               mean_r=None, mean_g=None, mean_b=None, mean_chroma=None,
               inset_in_crop=None, crop_covered=None)
    if n:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        j = int(np.argmax(sizes)) + 1
        comp = lab == j
        ys, xs = np.nonzero(comp)
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        area = comp.sum()
        row.update(area=float(area / (H * W)), fill=float(area / ((x2 - x1) * (y2 - y1))),
                   cx=float((x1 + x2) / 2 / W), cy=float((y1 + y2) / 2 / H))
        row["candidate"] = row["area"] >= MIN_AREA and row["fill"] >= MIN_FILL
        rgb = a[comp].mean(0)
        row.update(mean_r=float(rgb[0]), mean_g=float(rgb[1]), mean_b=float(rgb[2]),
                   mean_chroma=float(chroma[comp].mean()))

        boxes = pixel_boxes(yolo, W, H)
        if boxes and row["candidate"]:
            bx1, by1, bx2, by2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            px, py = int(0.1 * (bx2 - bx1)), int(0.1 * (by2 - by1))
            c1, c2, d1, d2 = max(0, bx1 - px), min(W, bx2 + px), max(0, by1 - py), min(H, by2 + py)
            inside = comp[d1:d2, c1:c2].sum()
            row.update(inset_in_crop=float(inside / area), crop_covered=float(inside / ((c2 - c1) * (d2 - d1))))
    return row


def main():
    screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
    from cadsel.data import read_yolo_label
    samples = sorted(screen.get_spec("cadsel").manifest(), key=lambda s: s.image)
    jobs = [(s.image, list(read_yolo_label(s.label)), s.modality, s.center, s.patient_key) for s in samples]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(analyse, jobs, chunksize=16))
    FRAMES.parent.mkdir(parents=True, exist_ok=True)
    with FRAMES.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["modality"], r["centre"])].append(r)
        groups[(r["modality"], "all")].append(r)
    summary = []
    for (mod, centre), rs in sorted(groups.items()):
        cand = [r for r in rs if r["candidate"]]
        in_crop = [r for r in cand if r["inset_in_crop"] is not None and r["inset_in_crop"] > 0.05]
        summary.append(dict(modality=mod, centre=centre, frames=len(rs), patients=len({r["patient"] for r in rs}),
                            candidates=len(cand), candidate_patients=len({r["patient"] for r in cand}),
                            median_area=float(np.median([r["area"] for r in cand])) if cand else None,
                            median_cx=float(np.median([r["cx"] for r in cand])) if cand else None,
                            median_cy=float(np.median([r["cy"] for r in cand])) if cand else None,
                            median_rgb=" ".join(f"{np.median([r[k] for r in cand]):.0f}" for k in ("mean_r", "mean_g", "mean_b")) if cand else None,
                            reddish=sum(1 for r in cand if r["mean_r"] > max(r["mean_g"], r["mean_b"]) + 20),
                            crops_with_inset_gt5pct=len(in_crop),
                            max_crop_covered=float(max([r["crop_covered"] or 0 for r in cand], default=0)),
                            median_masked_share=float(np.median([r["masked_share"] for r in rs])),
                            image_sizes=" ".join(f"{k}:{v}" for k, v in sorted(
                                {f"{r['width']}x{r['height']}": sum(1 for q in rs if (q['width'], q['height']) == (r['width'], r['height'])) for r in rs}.items()))))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
