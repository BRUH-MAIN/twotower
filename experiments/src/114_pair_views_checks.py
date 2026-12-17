"""Checks for experiment 114's new 34 flags, run before any training (Claude, 2026-12-17).

    python -m experiments.src.114_pair_views_checks reference   # once, on the code BEFORE the change
    python -m experiments.src.114_pair_views_checks flags-off   # after: dataset, logits and loss bit-identical
    python -m experiments.src.114_pair_views_checks all         # every check below, plus the contact sheet

``reference`` saves, for a fixed set of patients and fixed seeds, the training and evaluation dataset outputs and
the GutCore WLE + USFM EUS two-tower's logits and loss (train and eval mode) to ``external_data/114_pair_views/``.
It uses only APIs that exist before the change, so it can be rerun on the old commit.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.external_datasets import get_spec
from cadsel.joint_fusion_data import JointPatientDataset, joint_collate
from cadsel.joint_fusion_model import JointTwoTowerModel, model_normalizers

CACHE = PROJECT_ROOT / "external_data" / "114_pair_views"
LOGS = PROJECT_ROOT / "logs" / "114_pair_views"
TOWERS = {"WLE": "gutcore_vitl14", "EUS": "usfm_vitb16"}
MODS = ["WLE", "EUS"]
SEED = 42


def pick_patients(samples) -> list:
    """A fixed mix: both modalities with more than 4 WLE frames, both with at most 4 frames in a modality,
    WLE only (no EUS). The first patients of each kind in key order."""
    n = defaultdict(lambda: defaultdict(int))
    for s in samples:
        n[s.patient_key][s.modality] += 1
    keys = sorted(n)
    many = [k for k in keys if n[k]["EUS"] and n[k]["WLE"] > 4][:3]
    few = [k for k in keys if n[k]["EUS"] and (n[k]["WLE"] <= 3 or n[k]["EUS"] <= 3) and k not in many][:3]
    wle_only = [k for k in keys if not n[k]["EUS"]][:2]
    chosen = set(many + few + wle_only)
    return [s for s in samples if s.patient_key in chosen], {k: dict(n[k]) for k in sorted(chosen)}


def datasets(samples, **flags):
    kw = dict(img_size=224, max_frames=4, seed=SEED, lesion_crop=True, modalities=MODS)
    return (JointPatientDataset(samples, "binary", train=True, **kw, **flags),
            JointPatientDataset(samples, "binary", train=False, **kw, **flags))


def draw(ds, seed: int) -> list:
    torch.manual_seed(seed)
    return [ds[i] for i in range(len(ds))]


def model_outputs(items, device, **model_kw) -> dict:
    """Logits and loss of a fresh (seeded) two-tower on the given items, as 34 computes them: train mode under
    autocast with the class-weighted CE, eval mode without autocast (34's test pass) and with it (select pass)."""
    spec = get_spec("cadsel")
    torch.manual_seed(1)
    model = JointTwoTowerModel(2, backbone=TOWERS["WLE"], freeze="partial", fusion="gated", modalities=MODS,
                               tower_backbones=TOWERS, **model_kw).to(device)
    norms = model_normalizers(TOWERS, spec.modality_stats())
    images, masks, labels = joint_collate(items)
    x = {m: norms[m](images[m].to(device).flatten(0, 1).float()).reshape(images[m].shape) for m in MODS}
    mk = {m: masks[m].to(device) for m in MODS}
    y = labels.to(device)
    weight = torch.tensor([1.0, 2.5], device=device)
    out = {}
    with torch.no_grad():
        model.train()
        torch.manual_seed(2)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x, mk)
            out["train_out"] = logits
            out["train_loss"] = (F.cross_entropy(logits, y, weight=weight) if torch.is_tensor(logits) else None)
        model.eval()
        out["eval_logits"] = model(x, mk)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out["eval_logits_amp"] = model(x, mk)
    return out


def reference(device) -> None:
    spec = get_spec("cadsel")
    samples, counts = pick_patients(spec.manifest())
    train_ds, eval_ds = datasets(samples)
    train_items, eval_items = draw(train_ds, 0), draw(eval_ds, 0)
    outs = model_outputs(train_items, device)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save({"patients": counts, "keys": train_ds.patient_keys, "train_items": train_items,
                "eval_items": eval_items, **{k: v.cpu() for k, v in outs.items()}},
               CACHE / "flags_off_reference.pt")
    print(f"reference saved: {len(counts)} patients {counts}")
    print(f"  train loss {float(outs['train_loss']):.6f}")


def same_items(a, b) -> bool:
    return all(all(torch.equal(x[0][m], y[0][m]) and torch.equal(x[1][m], y[1][m]) for m in MODS) and x[2] == y[2]
               for x, y in zip(a, b)) and len(a) == len(b)


def flags_off(device) -> bool:
    ref = torch.load(CACHE / "flags_off_reference.pt", weights_only=False)
    spec = get_spec("cadsel")
    samples, counts = pick_patients(spec.manifest())
    assert counts == ref["patients"]
    train_ds, eval_ds = datasets(samples)
    ok_data = same_items(draw(train_ds, 0), ref["train_items"]) and same_items(draw(eval_ds, 0), ref["eval_items"])
    outs = model_outputs(ref["train_items"], device)
    ok_model = all(torch.equal(outs[k].cpu(), ref[k]) for k in ("train_out", "train_loss", "eval_logits",
                                                               "eval_logits_amp"))
    print(f"flags off vs the pre-change reference: dataset {'IDENTICAL' if ok_data else 'DIFFERS'}, "
          f"logits + loss {'IDENTICAL' if ok_model else 'DIFFERS'}")
    return ok_data and ok_model


# ---------------------------------------------------------------------------
# --resample-frames and the evaluation inputs
# ---------------------------------------------------------------------------
def _frame_table(samples) -> dict:
    """(patient, modality) -> [the resized lesion crop of each frame], the image every slot must equal when the
    dataset's transform is a plain resize."""
    import torchvision.transforms as T
    from PIL import Image

    from cadsel.joint_fusion_data import _lesion_crop
    resize, out = T.Resize((224, 224)), defaultdict(list)
    for s in samples:
        with Image.open(s.image) as im0:
            im = im0.convert("RGB")
        out[(s.patient_key, s.modality)].append(np.asarray(resize(_lesion_crop(im, s)), dtype=np.uint8))
    return out


def _which(slot: np.ndarray, frames: list) -> int:
    hits = [i for i, f in enumerate(frames) if np.array_equal(f, slot)]
    if not hits:
        raise AssertionError("a slot matches no frame of its patient")
    return hits[0]


def resample_check(workers: int = 2, epochs: int = 3) -> bool:
    """Through a DataLoader with persistent workers: frames differ between epochs, a patient with at most 4 frames
    in a modality uses every one each epoch, a patient with more gets 4 distinct ones."""
    import torchvision.transforms as T
    from torch.utils.data import DataLoader
    spec = get_spec("cadsel")
    n = defaultdict(lambda: defaultdict(int))
    for s in spec.manifest():
        n[s.patient_key][s.modality] += 1
    keys = sorted(n)
    pick = ([k for k in keys if n[k]["EUS"] and n[k]["WLE"] > 4 and n[k]["EUS"] > 4][:8]
            + [k for k in keys if n[k]["EUS"] and n[k]["WLE"] <= 4 and n[k]["EUS"] <= 4][:8]
            + [k for k in keys if not n[k]["EUS"]][:4])
    samples = [s for s in spec.manifest() if s.patient_key in set(pick)]
    table = _frame_table(samples)
    torch.manual_seed(SEED)
    ds = JointPatientDataset(samples, "binary", img_size=224, max_frames=4, train=True, seed=SEED, lesion_crop=True,
                             modalities=MODS, resample_frames=True)
    ds.transform = T.Resize((224, 224))     # so every slot can be traced back to its frame
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers, persistent_workers=workers > 0,
                        collate_fn=joint_collate)
    draws = []                              # epoch -> {(patient, modality): [frame index per slot]}
    for _ in range(epochs):
        got, pos = {}, 0
        for images, masks, _ in loader:
            for b in range(images["WLE"].shape[0]):
                key = ds.patient_keys[pos]
                for m in MODS:
                    real = int(masks[m][b].sum())
                    if real == 0:
                        continue
                    frames = table[(key, m)]
                    got[(key, m)] = [_which(images[m][b, t].permute(1, 2, 0).numpy(), frames) for t in range(real)]
                pos += 1
        draws.append(got)
    ok, differ, total_many = True, 0, 0
    for (key, m), first in draws[0].items():
        size = n[key][m]
        for e, d in enumerate(draws):
            idx = d[(key, m)]
            if size <= 4 and set(idx) != set(range(size)):
                print(f"  {key} {m}: {size} frames but epoch {e} used {sorted(set(idx))}")
                ok = False
            if size > 4 and len(set(idx)) != 4:
                print(f"  {key} {m}: {size} frames but epoch {e} drew repeats {idx}")
                ok = False
        if size > 4:
            total_many += 1
            differ += any(sorted(d[(key, m)]) != sorted(first) for d in draws[1:])
    all_differ = sum(any(d[k] != draws[0][k] for d in draws[1:]) for k in draws[0])
    print(f"resample ({workers} persistent workers, {epochs} epochs, {len(pick)} patients): "
          f"{'OK' if ok else 'FAILED'} coverage/distinctness; frame SETS differ across epochs for {differ}/{total_many} "
          f"patient-modalities with > 4 frames; draws (incl. order and repeats) differ for {all_differ}/{len(draws[0])}")
    # a 4-of-5 draw repeats its set with p 1/5 per epoch, so require most, not all, sets to change
    return ok and differ >= 0.75 * total_many and all_differ >= 0.75 * len(draws[0])


def eval_inputs_check() -> bool:
    """Evaluation datasets (select / test) are identical with the new flags on and off."""
    spec = get_spec("cadsel")
    samples, _ = pick_patients(spec.manifest())
    kw = dict(img_size=224, max_frames=4, seed=SEED, lesion_crop=True, modalities=MODS)
    off = JointPatientDataset(samples, "binary", train=False, **kw)
    on = JointPatientDataset(samples, "binary", train=False, resample_frames=True, geo_aug=True, **kw)
    same = same_items(draw(off, 3), draw(on, 4))   # different torch seeds: an RNG draw would show
    print(f"select/test inputs with the flags on vs off: {'IDENTICAL' if same else 'DIFFER'}")
    return same


# ---------------------------------------------------------------------------
# --pair-views head
# ---------------------------------------------------------------------------
def _pair_batch():
    """4 patients, 4 slots: 4+4 frames, 2+3, WLE only, 4+2; padding zero as in 34."""
    g = torch.Generator().manual_seed(0)
    dims = {"WLE": 12, "EUS": 10}
    real = {"WLE": [[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]],
            "EUS": [[1, 1, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0], [1, 1, 0, 0]]}
    batch = {}
    for m in MODS:
        mask = torch.tensor(real[m], dtype=torch.float32)
        batch[m] = torch.randn(4, 4, dims[m], generator=g) * mask.unsqueeze(-1)
        batch[f"{m}_mask"] = mask
    return dims, batch, torch.tensor([0, 1, 1, 0])


def _hand_loop(head, batch, avail, labels, weight):
    """Every valid pair one at a time: (loss, probabilities)."""
    losses, probs = [], []
    for b in range(len(labels)):
        ids = {}
        for m in MODS:
            ids[m] = [t for t in range(batch[m].shape[1]) if batch[f"{m}_mask"][b, t] > 0.5 and avail[b, MODS.index(m)] > 0.5]
            ids[m] = ids[m] or [None]     # absent or dropped: one null slot
        pair_ce, pair_p = [], []
        for i in ids["WLE"]:
            for j in ids["EUS"]:
                a = head.encoders["WLE"](batch["WLE"][b, i]) if i is not None else torch.zeros(head.classifier[0].in_features)
                e = head.encoders["EUS"](batch["EUS"][b, j]) if j is not None else torch.zeros(head.classifier[0].in_features)
                logit = head.classifier(head.fuse(a[None], e[None], avail[b][None]))
                pair_ce.append(F.cross_entropy(logit, labels[b:b + 1]))
                pair_p.append(torch.softmax(logit, 1)[0])
        losses.append(torch.stack(pair_ce).mean())
        probs.append(torch.stack(pair_p).mean(0))
    w = weight[labels]
    return (w * torch.stack(losses)).sum() / w.sum(), torch.stack(probs)


def pair_head_check() -> bool:
    from cadsel.fusion import FusionHead, pair_views_loss, patient_mean_loss
    dims, batch, labels = _pair_batch()
    weight = torch.tensor([1.0, 2.5])
    torch.manual_seed(0)
    pooled = FusionHead(dims, 2, hidden=16, dropout=0.0, modality_dropout=0.3)
    torch.manual_seed(0)
    head = FusionHead(dims, 2, hidden=16, dropout=0.0, modality_dropout=0.3, pair_views=True)
    same_init = (pooled.state_dict().keys() == head.state_dict().keys()
                 and all(torch.equal(pooled.state_dict()[k], head.state_dict()[k]) for k in head.state_dict()))
    worst, ok = 0.0, True
    with torch.no_grad():
        # evaluation: log mean softmax over the valid pairs, no modality dropout
        head.eval()
        out = head(batch)
        present = torch.stack([(batch[f"{m}_mask"].sum(1) > 0.5).float() for m in MODS], 1)
        _, p_hand = _hand_loop(head, batch, present, labels, weight)
        worst = max(worst, float((out.exp() - p_hand).abs().max()))
        ok &= bool(torch.allclose(out.exp().sum(1), torch.ones(4)))
        # training: modality dropout drawn once per patient; check several draws, incl. dropped streams
        head.train()
        dropped = 0
        for s in range(20):
            torch.manual_seed(s)
            o = head(batch)
            torch.manual_seed(s)
            avail = head._drop_streams({m: present[:, i] for i, m in enumerate(MODS)})
            ok &= bool(torch.equal(o.avail, torch.stack([avail[m] for m in MODS], 1)))
            dropped += int(((o.avail < 0.5) & (present > 0.5)).any())
            l_hand, _ = _hand_loop(head, batch, o.avail, labels, weight)
            worst = max(worst, abs(float(pair_views_loss(o, labels, weight)) - float(l_hand)))
            n_pairs = o.valid.flatten(1).sum(1).tolist()
    print(f"pair head vs a hand loop over pairs (4+4, 2+3, WLE only, 4+2; eval + 20 training draws, {dropped} with a "
          f"stream dropped): max |diff| {worst:.2e}; pairs per patient in the last draw {n_pairs}; "
          f"init + keys same as the pooled head: {same_init}")
    ok &= worst < 1e-5 and same_init and dropped > 0
    # each patient's total weight is w_y / sum(w), whatever its number of pairs (autograd on the per-pair losses)
    valid = torch.zeros(4, 4, 4, dtype=torch.bool)
    valid[0] = True                           # 16 pairs
    valid[1, :2, :3] = True                   # 6
    valid[2, :, 0] = True                     # 4 (WLE only)
    valid[3, 0, 0] = True                     # 1
    ce = torch.rand(4, 4, 4, requires_grad=True)
    patient_mean_loss(ce, valid, labels, weight).backward()
    per_patient = ce.grad.flatten(1).sum(1)
    expected = weight[labels] / weight[labels].sum()
    w_ok = torch.allclose(per_patient, expected) and float(ce.grad[~valid].abs().max()) == 0.0
    print(f"per-patient loss weight (16, 6, 4, 1 pairs): {[round(float(x), 4) for x in per_patient]} vs w_y/sum(w) "
          f"{[round(float(x), 4) for x in expected]}: {'OK' if w_ok else 'FAILED'}")
    # patient 1 (2+3) with each WLE frame entered twice: 6 -> 12 pairs, every pair twice, so the mean over its
    # pairs, the probabilities and the batch loss are unchanged
    dup = {k: v.clone() for k, v in batch.items()}
    dup["WLE"][1], dup["WLE_mask"][1] = batch["WLE"][1][[0, 1, 0, 1]], 1.0
    with torch.no_grad():
        head.eval()
        pa, pb = head(batch)[1], head(dup)[1]
        head.train()
        head.modality_dropout = 0.0
        la, lb = (pair_views_loss(head(x), labels, weight) for x in (batch, dup))
        head.modality_dropout = 0.3
    dup_ok = torch.allclose(pa, pb, atol=1e-6) and abs(float(la) - float(lb)) < 1e-6
    print(f"patient 1's WLE frames entered twice (6 -> 12 pairs): probabilities and loss unchanged: {dup_ok} "
          f"(|dloss| {abs(float(la) - float(lb)):.1e})")
    return bool(ok and w_ok and dup_ok)


def model_pair_check(device) -> bool:
    """The full GutCore + USFM model with pair views on the reference patients: PairLogits in training (finite
    weighted loss under autocast), probabilities that sum to 1 in evaluation."""
    from cadsel.fusion import PairLogits, pair_views_loss
    ref = torch.load(CACHE / "flags_off_reference.pt", weights_only=False)
    outs = model_outputs(ref["train_items"], device, pair_views=True)
    tr, ev = outs["train_out"], outs["eval_logits"]
    _, _, labels = joint_collate(ref["train_items"])
    loss = pair_views_loss(tr, labels.to(device), torch.tensor([1.0, 2.5], device=device))
    ok = isinstance(tr, PairLogits) and bool(torch.isfinite(loss)) and torch.allclose(
        ev.float().exp().sum(1), torch.ones(len(labels), device=device), atol=1e-5)
    print(f"full model, pair views: train {tuple(tr.logits.shape)} pairs, valid per patient "
          f"{tr.valid.flatten(1).sum(1).tolist()}, loss {float(loss):.4f}; eval probabilities sum to 1: {ok}")
    return ok


# ---------------------------------------------------------------------------
# 34: warm-start names and guards (dry runs: --max-folds 0, scratch output folder)
# ---------------------------------------------------------------------------
COMMON = ["--dataset", "cadsel", "--task", "binary", "--freeze", "partial", "--fusion", "gated", "--lesion-crop",
          "--epochs", "100", "--early-stop-patience", "20", "--inner-val-fraction", "0.2",
          "--backbone", "gutcore_vitl14", "--eus-backbone", "usfm_vitb16", "--warm-start"]
ARMS = {"base": [], "rsf": ["--resample-frames"], "rsf_geo": ["--resample-frames", "--geo-aug"],
        "rsf_p16": ["--resample-frames", "--pair-views"]}
PLAIN = {"WLE": "joint_gutcore_vitl14__binary__freeze-partial__fusion-gated__loss-weighted_ce__moddrop0.3__mf4__ep100"
                "__es20__lesioncrop__nested0.2__mod-WLE__s42",
         "EUS": "joint_usfm_vitb16__binary__freeze-partial__fusion-gated__loss-weighted_ce__moddrop0.3__mf4__ep100"
                "__es20__lesioncrop__nested0.2__mod-EUS__s42"}


def _run34(args: list, out_dir: Path):
    import subprocess
    return subprocess.run([sys.executable, "-m", "experiments.src.34_joint_fusion_train", *args,
                           "--output-dir", str(out_dir), "--num-workers", "0"],
                          capture_output=True, text=True, cwd=PROJECT_ROOT)


def warm_start_check(scratch: Path) -> bool:
    import json
    import shutil
    src = scratch / "single_runs"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copy(PROJECT_ROOT / "experiments/results/cluster_runs" / f"{PLAIN['WLE']}.json", src)
    shutil.copy(PROJECT_ROOT / "experiments/results/joint_fusion_runs" / f"{PLAIN['EUS']}.json", src)
    ok = True
    for arm, flags in ARMS.items():
        out = scratch / f"out_{arm}"
        r = _run34([*COMMON, *flags, "--seed", "42", "--max-folds", "0", "--warm-start-dir", str(src)], out)
        written = list(out.glob("*.json"))
        if r.returncode != 0 or len(written) != 1:
            print(f"  {arm}: exit {r.returncode} {r.stderr.strip().splitlines()[-1:]}")
            ok = False
            continue
        run = json.loads(written[0].read_text())
        good = run["warm_start_from"] == PLAIN
        ok &= good
        tags = run["run_name"].split("__nested0.2")[1]
        print(f"  {arm:8s} name ...__nested0.2{tags} ({len(run['run_name'])} chars); warm start from the plain "
              f"GutCore WLE + USFM EUS runs: {good}")
    guards = {"pair views, concat fusion": ["--pair-views", "--fusion", "concat"],
              "pair views, balanced softmax": ["--pair-views", "--loss", "balanced_softmax"],
              "pair views, aux loss": ["--pair-views", "--aux-weight", "1"],
              "pair views, mean pooling": ["--pair-views", "--pool", "mean"],
              "pair views, FiLM": ["--pair-views", "--film"]}
    for name, extra in guards.items():
        args = [a for a in COMMON if a != "--warm-start"] + extra
        r = _run34([*args, "--seed", "42", "--max-folds", "0"], scratch / "out_guard")
        msg = (r.stderr.strip().splitlines() or [""])[-1]
        refused = r.returncode != 0 and "--pair-views" in msg
        ok &= refused
        print(f"  refused {name}: {refused} ({msg[:110]})")
    r = _run34(["--dataset", "cadsel", "--task", "binary", "--modalities", "WLE", "--pair-views",
                "--inner-val-fraction", "0.2", "--max-folds", "0"], scratch / "out_guard")
    refused = r.returncode != 0 and "--pair-views" in (r.stderr.strip().splitlines() or [""])[-1]
    ok &= refused
    print(f"  refused pair views on one modality: {refused}")
    return ok


# ---------------------------------------------------------------------------
# Contact sheet
# ---------------------------------------------------------------------------
def contact_sheet(n_patients: int = 6, n_aug: int = 6) -> Path:
    """Per patient: the evaluation crop, then training draws with --resample-frames --geo-aug, for WLE and EUS.
    Saved under logs/ (git-ignored); patient images are never committed."""
    from PIL import Image
    spec = get_spec("cadsel")
    n = defaultdict(lambda: defaultdict(int))
    for s in spec.manifest():
        n[s.patient_key][s.modality] += 1
    keys = sorted(k for k in n if n[k]["EUS"])
    rng = np.random.default_rng(0)
    chosen = set(rng.choice(keys, n_patients, replace=False).tolist())
    samples = [s for s in spec.manifest() if s.patient_key in chosen]
    kw = dict(img_size=224, max_frames=4, seed=SEED, lesion_crop=True, modalities=MODS)
    ev = JointPatientDataset(samples, "binary", train=False, **kw)
    tr = JointPatientDataset(samples, "binary", train=True, resample_frames=True, geo_aug=True, **kw)
    torch.manual_seed(0)
    tile, gap = 112, 4
    rows = []
    for i in range(len(ev)):
        e_imgs = ev[i][0]
        draws = [tr[i][0] for _ in range((n_aug + 3) // 4)]
        for m in MODS:
            row = [e_imgs[m][0]] + [d[m][t] for d in draws for t in range(4)][:n_aug]
            rows.append(row)
    W = (1 + n_aug) * (tile + gap) + 3 * gap
    H = len(rows) * (tile + gap) + gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            x = gap + c * (tile + gap) + (3 * gap if c else 0)   # a wider gap after the evaluation crop
            im = Image.fromarray(img.permute(1, 2, 0).numpy()).resize((tile, tile))
            sheet.paste(im, (x, gap + r * (tile + gap)))
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / "contact_sheet.jpg"
    sheet.save(path, quality=90)
    print(f"contact sheet: {path} ({n_patients} patients; rows alternate WLE / EUS; column 1 = evaluation crop, "
          f"then {n_aug} training draws with --resample-frames --geo-aug)")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["reference", "flags-off", "all"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--scratch", type=Path, default=CACHE / "checks_scratch")
    a = p.parse_args()
    device = torch.device(a.device)
    if a.step == "reference":
        reference(device)
        return
    results = {"flags off identical": flags_off(device)}
    if a.step == "all":
        results["resample (persistent workers)"] = resample_check(workers=2)
        results["resample (no workers)"] = resample_check(workers=0, epochs=2)
        results["select/test identical"] = eval_inputs_check()
        results["pair head = hand loop, weights"] = pair_head_check()
        results["full model with pair views"] = model_pair_check(device)
        results["34 warm-start names + guards"] = warm_start_check(a.scratch)
        contact_sheet()
    print("\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in results.items()))
    if not all(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
