"""Experiment 59 -- endoscopy-pretrained WLE towers, frozen-feature screen (2026-11-28).

Does a WLE tower pretrained on GI endoscopy beat the general-purpose DINOv3
ViT-S/16, the way the ultrasound-pretrained USFM beat DINOv3 on EUS? 54's
screen, with only the WLE features swapped. EUS features are 54's USFM
features, reused unchanged; WLE frames go through 54's lesion crop and views,
resized to the tower's input size and normalised as its model card says.

Towers (weights are third-party and non-commercial; they are read from the
path in the environment variable and never copied into this repo):

  * ``gutcore``: GutCore ViT-L/14 (Samsung Medical Center; 5.6M unlabelled GI
    endoscopy images; PolyForm Noncommercial 1.0.0), 336 px, its own channel
    statistics, CLS token (1024-d). Hugging Face ``SMC-GutX/GutCore`` at
    revision v0.1.0, file ``GutCore-ViT-L.pth`` (SHA-256 checked). Built with
    the authors' code: ``CADSEL_GUTCORE_SRC`` points at the ``src`` folder of
    a clone of github.com/SMC-GutX/GutCore (not vendored here, for licence
    reasons). Weights: ``CADSEL_GUTCORE_WEIGHTS``.
  * ``gastronet``: GastroNet-5M DINOv2 ViT-B/14 (Jong et al., Gastroenterology
    2025, doi:10.1053/j.gastro.2025.07.030; CC BY-NC 4.0; authors' portal),
    336 px, ImageNet normalisation, CLS token (768-d). ``dinov2.pth``, whose
    ``teacher`` holds ``backbone.``-prefixed keys: ``CADSEL_GASTRONET_WEIGHTS``.
  * ``dinov2_l``: control, general-purpose DINOv2 ViT-L/14 (LVD-142M natural
    images; timm ``vit_large_patch14_dinov2.lvd142m``, Apache-2.0) at the same
    336 px, ImageNet normalisation, CLS token (1024-d). Same size, patch and
    resolution as GutCore, so ``--baseline dinov2_l`` separates endoscopy
    pretraining from model size and input resolution.

Heads (55's ``train_head``, 54's nested protocol and seeds): ``wle_only`` and
``gated``; late fusion is the new WLE head averaged with 54's EUS head. Each
is compared with the same head on 54's DINOv3 features (3-seed ensembles,
paired patient bootstrap, Holm per task x population x metric); with
``--baseline TOWER``, against that tower's heads instead. Results in
``experiments/results/59_endoscopy_towers/<tower>/`` (``versus.csv``, or
``versus__<baseline>.csv``). ``--step finetuned`` compares the frozen heads
with the paper's fine-tuned DINOv3 models on the same patients (41's OOF,
3-seed ensembles): ``wle_only`` vs the WLE model, ``gated`` and ``late_avg``
vs the mixed DINOv3-WLE + USFM-EUS two-tower (``versus_finetuned.csv``).

    CADSEL_GUTCORE_SRC=.../GutCore/src CADSEL_GUTCORE_WEIGHTS=.../GutCore-ViT-L.pth \\
        python -m experiments.src.59_endoscopy_tower_screen --tower gutcore
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadsel.config import PROJECT_ROOT
from cadsel.data import patient_level_folds, patient_level_split
from cadsel.external_datasets import get_spec

e54 = importlib.import_module("experiments.src.54_fusion_operator_screen")
e55 = importlib.import_module("experiments.src.55_leads_screen")
exp44, exp49 = e54.exp44, e54.exp49

RESULTS = PROJECT_ROOT / "experiments" / "results" / "59_endoscopy_towers"
N_AUG = 4
CONDITIONS = {"wle_only": (["WLE"], "gated"), "gated": (["WLE", "EUS"], "gated")}
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_gastronet(path: Path) -> torch.nn.Module:
    import timm
    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=336)
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("teacher", state)
    clean = {k.replace("backbone.", ""): v for k, v in state.items() if not k.startswith(("dino_head", "ibot_head"))}
    msg = model.load_state_dict(clean, strict=False)
    print(f"GastroNet load: {len(msg.missing_keys)} missing, {len(msg.unexpected_keys)} unexpected", flush=True)
    if msg.missing_keys:
        raise SystemExit(f"missing keys in the GastroNet checkpoint: {msg.missing_keys[:8]}")
    return model


def build_gutcore(path: Path) -> torch.nn.Module:
    src = os.environ.get("CADSEL_GUTCORE_SRC")
    if not src or not (Path(src) / "gutcore").is_dir():
        raise SystemExit("set CADSEL_GUTCORE_SRC to the src/ folder of a GutCore clone")
    sys.path.insert(0, src)
    from gutcore.config import ENCODER_CONFIG, ENCODER_FILENAME
    from gutcore.weights import load_encoder, verify_model_file
    assert TOWERS["gutcore"]["norm"] == (ENCODER_CONFIG.mean, ENCODER_CONFIG.std)
    verify_model_file(path, ENCODER_FILENAME)   # the published SHA-256
    model = load_encoder(path, device="cpu")    # strict: keys must match the architecture exactly
    print("GutCore load: strict, checksum OK", flush=True)
    return model


def build_dinov2_l(_path) -> torch.nn.Module:
    import timm
    return timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=336)


def build_hkv_dinov2_l(path: Path) -> torch.nn.Module:
    """DINOv2-L after 83's continued DINO pretraining on HyperKvasir (teacher backbone, fp16, 37x37
    position grid), resampled to 336 px the way timm resamples the released DINOv2-L for ``dinov2_l``."""
    import timm
    from timm.layers import resample_abs_pos_embed
    model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=336)
    state = {k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
    grid = model.patch_embed.grid_size
    state["pos_embed"] = resample_abs_pos_embed(state["pos_embed"], grid, num_prefix_tokens=1)
    model.load_state_dict(state, strict=True)
    print("HyperKvasir DINOv2-L load: strict", flush=True)
    return model


def build_endovlm(path: Path) -> torch.nn.Module:
    """EndoVLM ViT-B/16 vision tower (Scatteredrain/EndoVLM, MICCAI 2026, arXiv 2608.04472; DINOv3 licence): a
    DINOv3 ViT-B/16 with 4 storage tokens, trained on 348K endoscopy exams with reports. The checkpoint's
    ``encoder.`` keys (qkv bias with DINOv3's k-bias mask) go through timm's DINOv3 conversion into timm's DINOv3
    ViT-B (``_qkvb``); the frame descriptor is timm's pooled output, the mean of the patch tokens after the final
    norm. Round-6 literature lead 5 (Claude, 2026-12-09)."""
    import timm
    from timm.models.eva import checkpoint_filter_fn
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    enc = {k[len("encoder."):]: v.float() for k, v in state.items() if k.startswith("encoder.")}
    arch = "vit_base_patch16_dinov3_qkvb" if any(k.endswith("qkv.bias") for k in enc) else "vit_base_patch16_dinov3"
    model = timm.create_model(arch, pretrained=False, num_classes=0, img_size=224)
    msg = model.load_state_dict(checkpoint_filter_fn(enc, model), strict=False)
    print(f"EndoVLM load ({arch}): {len(enc)} encoder tensors, {len(msg.missing_keys)} missing, "
          f"{len(msg.unexpected_keys)} unexpected", flush=True)
    if msg.missing_keys or msg.unexpected_keys:
        raise SystemExit(f"EndoVLM checkpoint mismatch: missing {msg.missing_keys[:8]}, "
                         f"unexpected {msg.unexpected_keys[:8]}")
    return model


def build_fedfound(path: Path) -> torch.nn.Module:
    """FedFound centralised MAE ViT-B/16 (machine-intelligence-lab-wvu/FedFound ``ub_central.pth``, npj Digit Med
    2026, arXiv 2505.24108; CC BY-NC 4.0; HyperKvasir + Kvasir-Capsule). MAE encoder keys load into timm's
    ViT-B/16 at 256 px; the frame descriptor is the mean of the patch tokens after the final norm (MAE's linear-probe
    readout). Round-6 literature lead 5 (Claude, 2026-12-09)."""
    import timm

    class Inert:  # stands in for the pickled training args / pandas tables: built from nothing, runs no code
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            pass

    def inert(*args, **kwargs):
        return Inert()

    # The checkpoint also pickles MAE's argparse args (with a pandas DataFrame) and optimizer state. torch's
    # weights_only loader stays on; each non-tensor global it names is mapped to an inert stand-in.
    others = torch.serialization.get_unsafe_globals_in_checkpoint(str(path))
    stubs = [(Inert if n.rsplit(".", 1)[1][0].isupper() or n.endswith(("ndarray", "dtype", "slice")) else inert, n)
             for n in others]
    with torch.serialization.safe_globals(stubs):
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    state = {k.removeprefix("module."): v.float() for k, v in state.items()
             if not k.removeprefix("module.").startswith(("decoder", "mask_token"))}
    # 257 positions in the checkpoint = CLS + 16x16 patches: FedFound was trained at 256 px
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, global_pool="avg",
                              fc_norm=False, img_size=256)
    msg = model.load_state_dict(state, strict=False)
    print(f"FedFound load: {len(state)} tensors, {len(msg.missing_keys)} missing, {len(msg.unexpected_keys)} "
          f"unexpected", flush=True)
    if msg.missing_keys:
        raise SystemExit(f"FedFound checkpoint mismatch: missing {msg.missing_keys[:8]}")
    return model


def build_parolari(path: Path) -> torch.nn.Module:
    """Parolari et al. REAL-Colon frame encoder (lparolari/ntssl, MICCAI 2026, arXiv 2605.12320): the ResNet-50
    single-frame encoder of the noise-aware temporal contrastive model trained on 27 REAL-Colon videos. Only the
    frame backbone is kept (keys ending in ``backbone.*``; the tracklet transformer needs clips); the frame
    descriptor is the 2048-D global-average-pooled feature. Its own normalisation (mean 0.45, std 0.225 on every
    channel) is set in the TOWERS entry. Round-6 literature lead 5 (Claude, 2026-12-09)."""
    import torchvision
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    backbone = {k.rsplit("backbone.", 1)[1]: v.float() for k, v in state.items() if "backbone." in k}
    model = torchvision.models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    msg = model.load_state_dict(backbone, strict=False)
    print(f"Parolari load: {len(backbone)} backbone tensors, {len(msg.missing_keys)} missing, "
          f"{len(msg.unexpected_keys)} unexpected", flush=True)
    if msg.missing_keys or msg.unexpected_keys:
        raise SystemExit(f"Parolari checkpoint mismatch: missing {msg.missing_keys[:8]}, "
                         f"unexpected {msg.unexpected_keys[:8]}")
    return model


class JepaPool(torch.nn.Module):
    """A JEPA encoder as a frame tower: the mean of its last layer's patch tokens (JEPA encoders have no CLS token;
    I-JEPA's own linear probes average-pool). A V-JEPA 2 video encoder sees each frame as a still two-frame clip
    (its tubelet is 2 frames)."""

    def __init__(self, model: torch.nn.Module, video: bool):
        super().__init__()
        self.model, self.video = model, video

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.video:
            out = self.model(pixel_values_videos=x.unsqueeze(1).expand(-1, 2, -1, -1, -1), skip_predictor=True)
        else:
            out = self.model(pixel_values=x)
        return out.last_hidden_state.mean(1)


def build_jepa(repo: str, video: bool):
    """Natural-image JEPA encoders from the Hugging Face Hub (JEPA exploration, Claude, 2026-12-08):
    I-JEPA ViT-H/14 on ImageNet-1k (CC BY-NC 4.0) and V-JEPA 2 ViT-L/16 on 1M+ hours of video (MIT)."""
    def build(_path) -> torch.nn.Module:
        if video:
            from transformers import VJEPA2Model
            model = VJEPA2Model.from_pretrained(repo)
        else:
            from transformers import IJepaModel
            model = IJepaModel.from_pretrained(repo)
        return JepaPool(model, video)
    return build


TOWERS = {
    "gutcore": {"name": "gutcore_vitl14", "img": 336, "env": "CADSEL_GUTCORE_WEIGHTS", "build": build_gutcore,
                "norm": ((0.570873, 0.328645, 0.251895), (0.273905, 0.198141, 0.171382))},
    "gastronet": {"name": "gastronet_dinov2_vitb14", "img": 336, "env": "CADSEL_GASTRONET_WEIGHTS",
                  "build": build_gastronet, "norm": IMAGENET},
    "dinov2_l": {"name": "dinov2_vitl14", "img": 336, "env": None, "build": build_dinov2_l, "norm": IMAGENET},
    # round-6 lead 4 (Claude, 2026-12-03): DINOv2-L + continued DINO pretraining on HyperKvasir (83)
    "hkv_dinov2_l": {"name": "hkv_dinov2_vitl14", "img": 336, "env": "CADSEL_HKV_WEIGHTS",
                     "build": build_hkv_dinov2_l, "norm": IMAGENET},
    # round 7 (Claude, 2026-12-04): hkv continued on HyperKvasir + REAL-Colon frames (83 --init)
    "hkvrc_dinov2_l": {"name": "hkvrc_dinov2_vitl14", "img": 336, "env": "CADSEL_HKVRC_WEIGHTS",
                       "build": build_hkv_dinov2_l, "norm": IMAGENET},
}
# GutCore at 34's 224 px (RoPE, so any multiple of the patch size works): can the
# two-tower model, whose USFM EUS tower is fixed at 224, fine-tune it at 224?
TOWERS["gutcore_224"] = {**TOWERS["gutcore"], "name": "gutcore_vitl14_224", "img": 224}
# JEPA exploration (Claude, 2026-12-08): natural-image JEPA encoders at their training resolutions, ImageNet
# normalisation (their processors' statistics). Compare with --baseline gutcore_224 and --baseline dinov2_l.
TOWERS["ijepa_h"] = {"name": "ijepa_vith14", "img": 224, "env": None, "norm": IMAGENET,
                     "build": build_jepa("facebook/ijepa_vith14_1k", video=False)}
TOWERS["vjepa2_l"] = {"name": "vjepa2_vitl16", "img": 256, "env": None, "norm": IMAGENET,
                      "build": build_jepa("facebook/vjepa2-vitl-fpc64-256", video=True)}

# Round-6 literature lead 5 (Claude, 2026-12-09): public endoscopy encoders. Weights from
# logs/lit-leads-2026-12-09/fetch.sh into external_data/weights/; set the env variables to the files.
TOWERS["endovlm_b"] = {"name": "endovlm_vitb16", "img": 224, "env": "CADSEL_ENDOVLM_WEIGHTS", "norm": IMAGENET,
                       "build": build_endovlm}
TOWERS["fedfound_mae"] = {"name": "fedfound_mae_vitb16", "img": 256, "env": "CADSEL_FEDFOUND_WEIGHTS",
                          "norm": IMAGENET, "build": build_fedfound}
TOWERS["parolari_r50"] = {"name": "parolari_realcolon_r50", "img": 232, "env": "CADSEL_PAROLARI_WEIGHTS",
                           "norm": ((0.45, 0.45, 0.45), (0.225, 0.225, 0.225)), "build": build_parolari}


def cache_path(tower: str) -> Path:
    return e54.CACHE_DIR / f"features__{TOWERS[tower]['name']}__{e54.TOWERS['EUS']}__lesioncrop__v{N_AUG}.npz"


@torch.no_grad()
def extract(tower: str, device: torch.device, batch: int) -> None:
    t = TOWERS[tower]
    cache = cache_path(tower)
    if cache.exists():
        print(f"cache exists: {cache}")
        return
    weights = os.environ.get(t["env"]) if t["env"] else "-"
    if not weights:
        raise SystemExit(f"set {t['env']} to the {tower} weights file")
    base = np.load(e54.cache_path(N_AUG))
    samples = get_spec("cadsel").manifest()
    # frames in the cache's order, matched by (patient, file name). Sorting by path does not reproduce it on every
    # machine: the dataset's folders are Center-*/WLE-Set/... on the laptop and Full/NET-WL/... on the cluster.
    by_key = {(s.patient_key, str(s.image).replace(chr(92), "/").rsplit("/", 1)[-1]): s
              for s in samples if s.modality == "WLE"}
    keys = list(zip(base["WLE_patient"].tolist(), base["WLE_image"].tolist()))
    assert len(set(keys)) == len(keys) == len(by_key) and set(keys) == set(by_key), "frames differ from 54's cache"
    frames = [by_key[k] for k in keys]
    model = t["build"](Path(weights)).to(device).eval()
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in t["norm"])
    loader = DataLoader(e54.FrameViews(frames, N_AUG, img_size=t["img"]), batch_size=batch, num_workers=4)
    feats, t0 = [], time.time()
    for x in loader:
        B, V = x.shape[:2]
        flat = (x.reshape(B * V, *x.shape[2:]).to(device).float() / 255 - mean) / std
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model(flat)
        feats.append(f.float().reshape(B, V, -1).cpu().numpy().astype(np.float16))
    out = {k: base[k] for k in base.files if not k.startswith("WLE_")}
    out.update(WLE_feats=np.concatenate(feats), WLE_patient=base["WLE_patient"], WLE_image=base["WLE_image"])
    assert np.isfinite(out["WLE_feats"]).all()
    print(f"  WLE: {len(frames)} frames -> {out['WLE_feats'].shape} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(cache, **out)
    print(f"wrote {cache}")


def train(tower: str, tasks, seeds, device) -> None:
    out_dir = RESULTS / tower
    spec = get_spec("cadsel")
    samples = spec.manifest()
    feats = e54.Features(cache_path(tower), device)
    subtype = {s.patient_key: s.subtype for s in samples}
    (out_dir / "oof").mkdir(parents=True, exist_ok=True)
    for task in tasks:
        classes = spec.classes(task)
        labels = {k: classes.index(spec.label_of(st, task)) for k, st in subtype.items()}
        for seed in seeds:
            folds = patient_level_folds(samples, n_folds=e54.N_FOLDS, seed=seed, strata_key=spec.strata_key)
            splits = []
            for k, (outer_train, test) in enumerate(folds):
                fit, sel = patient_level_split(outer_train, val_fraction=e54.INNER, seed=seed + 1000 + k,
                                               strata_key=spec.strata_key)
                splits.append([sorted({s.patient_key for s in part}) for part in (fit, sel, test)])
            for cond, (mods, fusion) in CONDITIONS.items():
                path = out_dir / "oof" / f"{cond}__{task}__s{seed}.npz"
                if path.exists():
                    continue
                has = lambda p: any(p in feats.frames[m] for m in mods)   # noqa: E731
                t0, rows, info = time.time(), [], []
                for k, (fit, sel, test) in enumerate(splits):
                    fit, sel, test = ([p for p in part if has(p)] for part in (fit, sel, test))
                    probs, _, best = e55.train_head(feats, mods, fusion, "wce", False, fit, sel, test, labels,
                                                    len(classes), seed, k)
                    rows += [(p, k, labels[p], pr) for p, pr in zip(test, probs)]
                    info.append({"fold": k, **best})
                keys = np.array([r[0] for r in rows])
                np.savez(path, patient_key=keys, fold=np.array([r[1] for r in rows]),
                         y=np.array([r[2] for r in rows]), probs=np.stack([r[3] for r in rows]),
                         paired=np.array([all(p in feats.frames[m] for m in ("WLE", "EUS")) for p in keys]))
                path.with_suffix(".json").write_text(json.dumps(info))
                y, pr = np.array([r[2] for r in rows]), np.stack([r[3] for r in rows])
                print(f"[{tower} {task} s{seed}] {cond:9s} bal={e54.bal_acc(y, pr.argmax(1), len(classes)):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)


def load(directory: Path, cond: str, task: str, seed: int) -> dict:
    d = np.load(directory / "oof" / f"{cond}__{task}__s{seed}.npz")
    order = np.argsort(d["patient_key"])
    return {k: d[k][order] for k in ("patient_key", "y", "probs", "paired")}


def ens(directory: Path, cond: str, task: str) -> dict:
    if cond == "late_avg":
        runs = [e54.late_avg(load(directory, "wle_only", task, s), load(e54.OUT_DIR, "eus_only", task, s))
                for s in e54.SEEDS]
    else:
        runs = [load(directory, cond, task, s) for s in e54.SEEDS]
    assert all(np.array_equal(r["patient_key"], runs[0]["patient_key"]) for r in runs)
    return {**runs[0], "probs": np.mean([r["probs"] for r in runs], axis=0)}


def report(tower: str, baseline: str | None = None) -> None:
    out_dir = RESULTS / tower
    base_dir, base = (RESULTS / baseline, baseline) if baseline else (e54.OUT_DIR, "dinov3")
    meta = exp49.load_metadata()
    rows = []
    for task in ("binary", "subtype"):
        n = 2 if task == "binary" else 5
        for pop in ("all", "eus", "rectum"):
            for metric in (("bal", "auroc") if n == 2 else ("bal",)):
                panel = []
                for cond in ("wle_only", "gated", "late_avg"):
                    a, b = ens(out_dir, cond, task), ens(base_dir, cond, task)
                    assert np.array_equal(a["patient_key"], b["patient_key"])
                    m = exp49.population_mask(pop, a["patient_key"], a["paired"], meta)
                    y = a["y"][m]
                    idx = exp44.boot_indices(y, np.random.default_rng(0))
                    if metric == "bal":
                        ba, bb = exp49.boot_bal(y, a["probs"][m].argmax(1), idx, n), exp49.boot_bal(y, b["probs"][m].argmax(1), idx, n)
                    else:
                        ba, bb = exp49.boot_auroc(y, a["probs"][m][:, 0], idx), exp49.boot_auroc(y, b["probs"][m][:, 0], idx)
                    sa, sb = (exp49.score_row(y, r["probs"][m], idx, n)[metric] for r in (a, b))
                    d, lo, hi, p = exp49.delta(ba, bb)
                    panel.append({"task": task, "population": pop, "metric": metric, "condition": cond,
                                  "n": int(m.sum()), base: sb, tower: sa, "delta": d, "lo": lo,
                                  "hi": hi, "p": p})
                for r, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                    r["p_holm"] = ph
                rows += panel
    with (out_dir / (f"versus__{baseline}.csv" if baseline else "versus.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['task']:7s} {r['population']:7s} {r['metric']:5s} {r['condition']:9s} {base} {r[base]:.3f} "
              f"-> {tower} {r[tower]:.3f}  d={r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] holm={r['p_holm']:.3f}")


FINETUNED = {"wle_only": "wle_model", "gated": "mixed_usfm_vitb16", "late_avg": "mixed_usfm_vitb16"}


def finetuned(tower: str) -> None:
    import re
    e51 = importlib.import_module("experiments.src.51_phase1_comparisons")
    exp42 = e51.exp42
    out_dir = RESULTS / tower
    meta = exp49.load_metadata()
    has_eus = {s.patient_key for s in get_spec("cadsel").manifest() if s.modality == "EUS"}
    runs: dict = {}
    for path in sorted(exp42.OOF_DIR.glob("joint_dinov3_vits16__*.npz")):
        m = exp42.RUN_RE.match(path.stem)
        if m is None:
            continue
        for cond in set(FINETUNED.values()):
            if re.search(e51.CONDITIONS[cond], m["config"]):
                d = np.load(path)
                order = np.argsort(d["patient_key"])
                runs.setdefault((cond, m["task"]), {})[int(m["seed"])] = {k: d[k][order] for k in d.files}
    rows = []
    for task in ("binary", "subtype"):
        n = 2 if task == "binary" else 5
        for pop in ("all", "eus", "rectum"):
            for metric in (("bal", "auroc") if n == 2 else ("bal",)):
                panel = []
                for cond, ref in FINETUNED.items():
                    a, b = ens(out_dir, cond, task), e51.pick(runs[(ref, task)], "ens")
                    assert np.array_equal(a["patient_key"], b["patient_key"]) and np.array_equal(a["y"], b["y"])
                    eus = np.array([k in has_eus for k in a["patient_key"]])
                    m = exp49.population_mask(pop, a["patient_key"], eus, meta)
                    y, pa, pb = a["y"][m], a["probs"][m], b["probs_fused"][m]
                    idx = exp44.boot_indices(y, np.random.default_rng(0))
                    if metric == "bal":
                        ba, bb = exp49.boot_bal(y, pa.argmax(1), idx, n), exp49.boot_bal(y, pb.argmax(1), idx, n)
                    else:
                        ba, bb = exp49.boot_auroc(y, pa[:, 0], idx), exp49.boot_auroc(y, pb[:, 0], idx)
                    sa, sb = (exp49.score_row(y, q, idx, n)[metric] for q in (pa, pb))
                    d, lo, hi, p = exp49.delta(ba, bb)
                    panel.append({"task": task, "population": pop, "metric": metric, "frozen": f"{tower}_{cond}",
                                  "finetuned": f"dinov3_{ref}", "n": int(m.sum()), "finetuned_score": sb,
                                  "frozen_score": sa, "delta": d, "lo": lo, "hi": hi, "p": p})
                for r, ph in zip(panel, exp44.holm([r["p"] for r in panel])):
                    r["p_holm"] = ph
                rows += panel
    with (out_dir / "versus_finetuned.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['task']:7s} {r['population']:7s} {r['metric']:5s} {r['finetuned']:24s} {r['finetuned_score']:.3f} -> "
              f"{r['frozen']:18s} {r['frozen_score']:.3f}  d={r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
              f"holm={r['p_holm']:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tower", choices=list(TOWERS), required=True)
    p.add_argument("--step", choices=["extract", "train", "report", "finetuned", "all"], default="all")
    p.add_argument("--batch", type=int, default=4, help="frames per extraction batch (x5 views)")
    p.add_argument("--baseline", choices=list(TOWERS), help="report against this tower's heads, not 54's DINOv3")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.step in ("extract", "all"):
        extract(a.tower, device, a.batch)
    if a.step in ("train", "all"):
        train(a.tower, ("binary", "subtype"), e54.SEEDS, device)
    if a.step in ("report", "all"):
        report(a.tower, a.baseline)
    if a.step == "finetuned":
        finetuned(a.tower)


if __name__ == "__main__":
    main()
