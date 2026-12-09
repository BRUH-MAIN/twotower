"""Frozen EUS tower screen with GutCore WLE.

For each available ultrasound checkpoint, compare the EUS-only head, gated
fusion and fixed equal-weight late fusion with their USFM counterparts.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from cadsel.portable_lock import LOCK_EX, flock
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from cadsel.external_datasets import get_spec

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e60 = screen.e54, screen.e60
OUT = screen.PROJECT_ROOT / "experiments/results/67_ultrasound_towers"
CACHE = screen.PROJECT_ROOT / "external_data/lead-us-weights"
IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)


def state_dict(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    for key in ("state_dict", "model"):
        if key in state:
            state = state[key]
            break
    return {k.removeprefix("module."): v for k, v in state.items()}


def mae_encoder(path, *, pool="token", arch="vit_base_patch16_224"):
    """ViT-B/16 encoder used by the original UltraFedFM and URFM MAE releases
    (``arch="vit_large_patch16_224"`` for URFM's ViT-L release)."""
    from functools import partial

    import timm

    model = timm.create_model(arch, num_classes=0, pretrained=False,
                              global_pool=pool, norm_layer=partial(nn.LayerNorm, eps=1e-6))
    expected = model.state_dict().keys()
    checkpoint = state_dict(path)
    if pool == "avg" and "fc_norm.weight" not in checkpoint and "norm.weight" in checkpoint:
        # Use the pretraining norm on the pooled patch tokens, as for USF-MAE.
        for parameter in ("weight", "bias"):
            checkpoint[f"fc_norm.{parameter}"] = checkpoint.pop(f"norm.{parameter}")
    # The pretraining checkpoint includes the MAE-only mask token and decoder.
    unknown = [k for k in checkpoint if k not in expected and k != "mask_token"
               and not k.startswith(("decoder_", "head."))]
    if unknown:
        raise ValueError(f"Unexpected MAE checkpoint entries: {unknown[:8]}")
    model.load_state_dict({k: checkpoint[k] for k in expected if k in checkpoint}, strict=True)
    return model


class _UltrasamHistory:
    # We retain only encoder tensors. These stand in for scalar training-log
    # accessors that the published MMEngine archive also serializes.
    def min(self):
        return None

    max = mean = current = min


def _ultrasam_history_method(owner, name):
    if owner is not _UltrasamHistory or name not in ("min", "max", "mean", "current"):
        raise ValueError("Unexpected attribute in the UltraSam checkpoint")
    return getattr(owner, name)


def _load_ultrasam_weights(path):
    scalar = (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")
    reconstruct = (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct")
    safe_globals = [np.ndarray, np.dtype, scalar, reconstruct, type(np.dtype(np.float64)),
                    type(np.dtype(np.float32)), type(np.dtype(np.int64)),
                    (_UltrasamHistory, "mmengine.logging.history_buffer.HistoryBuffer"),
                    (_ultrasam_history_method, "builtins.getattr")]
    with torch.serialization.safe_globals(safe_globals):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]


def ultrasam_encoder(path, image_size):
    from transformers import SamVisionConfig, SamVisionModel

    config = SamVisionConfig(image_size=image_size)
    model = SamVisionModel(config)
    expected = model.vision_encoder.state_dict()
    vision = {k.removeprefix("backbone."): v for k, v in _load_ultrasam_weights(path).items() if k.startswith("backbone.")}
    renamed = {}
    for key, item in vision.items():
        new = key
        if new.startswith("layers."):
            new = new.replace(".ln1.", ".layer_norm1.").replace(".ln2.", ".layer_norm2.")
            new = new.replace(".ffn.layers.0.0.", ".mlp.lin1.").replace(".ffn.layers.1.", ".mlp.lin2.")
        new = new.replace("channel_reduction.0.", "neck.conv1.").replace("channel_reduction.1.", "neck.layer_norm1.")
        new = new.replace("channel_reduction.2.", "neck.conv2.").replace("channel_reduction.3.", "neck.layer_norm2.")
        if new in expected and item.shape != expected[new].shape:
            if new == "pos_embed":
                item = nn.functional.interpolate(item.permute(0, 3, 1, 2), size=expected[new].shape[1:3],
                                                 mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
            elif new.endswith(("rel_pos_h", "rel_pos_w")):
                item = nn.functional.interpolate(item.T[None], size=expected[new].shape[0],
                                                 mode="linear", align_corners=False)[0].T
        renamed[new] = item
    model.vision_encoder.load_state_dict(renamed, strict=True)

    class Encoder(nn.Module):
        def __init__(self, vision_model):
            super().__init__()
            self.vision_model = vision_model

        def forward(self, pixels):
            maps = self.vision_model(pixel_values=pixels).last_hidden_state
            return maps.mean(dim=(2, 3))

    return Encoder(model)


def openus_encoder(path, source):
    sys.path.insert(0, str(source))
    from vmamba_models.dino_vmamba import Backbone_DINOv2_VSSM_2

    numpy_scalar = (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")
    with torch.serialization.safe_globals([argparse.Namespace, np.dtype, numpy_scalar,
                                           type(np.dtype(np.float64)), type(np.dtype(np.float32))]):
        teacher = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["teacher"]
    state = {k.removeprefix("backbone."): v for key, v in teacher.items()
             if (k := key.removeprefix("module.")).startswith("backbone.")}
    model = Backbone_DINOv2_VSSM_2()
    expected = set(model.state_dict())
    unused = {"masked_embed", "ema_loss_map"}
    if state.keys() - expected - unused or expected - state.keys():
        extra, missing = sorted(state.keys() - expected - unused), sorted(expected - state.keys())
        raise ValueError(f"OpenUS checkpoint mismatch: missing={missing[:8]}, extra={extra[:8]}")
    model.load_state_dict({k: state[k] for k in expected}, strict=True)

    class Encoder(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, pixels):
            tokens = self.backbone(pixels)
            return tokens[:, 0] + tokens[:, 1:].mean(1)

    return Encoder(model)


def sonobase_encoder():
    """SonoBase's image encoder (TriBranch Hiera-B + 2 ConvNeXt, SAM2 FPN neck; arXiv 2609.19230, CC BY-NC 4.0) as
    a frozen EUS tower: the 256-d top FPN level ("vision_features", 64x64 at 1024 px), averaged over space
    (round-6 literature lead 5, Claude 2026-12-09). Built by 99 from the released checkpoint."""
    sam = importlib.import_module("experiments.src.99_sonobase_masks").build_model()

    class Encoder(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, pixels):
            # one 1024-px image at a time: 5 at once peaks at 7.9 GiB on the laptop's 8 GB GPU
            return torch.cat([self.model.image_encoder(x)["vision_features"].float().mean(dim=(2, 3))
                              for x in pixels.split(1)])

    return Encoder(sam.cpu())


class _FromImagenet(nn.Module):
    """Undo extract()'s ImageNet normalisation, so an encoder gets frames in [0, 1] (Claude, 2026-12-09)."""

    def __init__(self):
        super().__init__()
        mean, std = e60.e59.IMAGENET
        self.register_buffer("mean", torch.tensor(mean)[None, :, None, None])
        self.register_buffer("std", torch.tensor(std)[None, :, None, None])

    def unit(self, pixels):
        return (pixels.float() * self.std + self.mean).clamp(0, 1)


def echocare_encoder(path):
    """EchoCare (CAIR-HKISI/EchoCare; MONAI SwinTransformer-v2, feature 128, patch 2, window 8, depths 2-2-18-2,
    self-supervised on ultrasound) as a frozen EUS tower: RGB 256 px in [0, 1] with no mean/std (its training
    transform), the deepest stage (2048 x 8 x 8, layer-normalised by MONAI's ``proj_out``) averaged over space.
    The released ``model.safetensors`` is a torch state dict; loaded strict after dropping ``mask_token``, as in
    the authors' README (round-6 literature lead 5, Claude 2026-12-09)."""
    from monai.networks.nets.swin_unetr import SwinTransformer
    encoder = SwinTransformer(in_chans=3, embed_dim=128, window_size=[8, 8], patch_size=[2, 2], depths=[2, 2, 18, 2],
                              num_heads=[4, 8, 16, 32], mlp_ratio=4.0, qkv_bias=True, use_checkpoint=False,
                              spatial_dims=2, use_v2=True)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state.pop("mask_token", None)
    encoder.load_state_dict(state, strict=True)
    print(f"EchoCare loaded: {len(state)} tensors, strict", flush=True)

    class Encoder(_FromImagenet):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, pixels):
            return self.model(self.unit(pixels), normalize=True)[-1].float().mean(dim=(2, 3))

    return Encoder(encoder)


def tusa_encoder(path):
    """TUSA (Grutman et al., arXiv 2602.01444; talg2324/tusa, GPL-3.0 weights, original ``unet.pt`` via the
    zeahub/ultrapips-tusa mirror) as a frozen EUS tower: MONAI SwinUNETR-v2 (feature 36, depths 2-3-4-5) on
    grayscale 128 px normalised to [-1, 1] (TUSA's own transform); the frame descriptor is TUSA's 256-d latent
    (deepest swinViT stage -> Linear-BN-ReLU-Linear). Only the encoder and latent head are built; the decoder keys
    are checked and dropped (round-6 literature lead 5, Claude 2026-12-09)."""
    from monai.networks.nets.swin_unetr import SwinUNETR
    unet = SwinUNETR(in_channels=1, out_channels=5, spatial_dims=2, depths=(2, 3, 4, 5), num_heads=(3, 6, 12, 24),
                     feature_size=36, use_v2=True)
    latent = nn.Sequential(nn.Linear(9216, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 256))
    state = torch.load(path, map_location="cpu", weights_only=True)
    enc = {k.removeprefix("swinViT."): v for k, v in state.items() if k.startswith("swinViT.")}
    lat = {k.removeprefix("latent."): v for k, v in state.items() if k.startswith("latent.")}
    unet.swinViT.load_state_dict(enc, strict=True)
    latent.load_state_dict(lat, strict=True)
    rest = sorted({k.split(".")[0] for k in state if not k.startswith(("swinViT.", "latent."))})
    print(f"TUSA loaded: swinViT {len(enc)} + latent {len(lat)} tensors strict; unused decoder groups {rest}", flush=True)

    class Encoder(_FromImagenet):
        def __init__(self, vit, head):
            super().__init__()
            self.vit, self.head = vit, head

        def forward(self, pixels):
            rgb = self.unit(pixels)
            gray = (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3] - 0.5) / 0.5
            deepest = self.vit(gray, True)[-1]
            return self.head(deepest.float().flatten(1))

    return Encoder(unet.swinViT, latent)


def cache_path(name):
    return CACHE / f"{name}__gutcore_wle__lesioncrop__v4.npz"


@torch.no_grad()
def extract(name, weights, device, workers, source, smoke):
    path = cache_path(name)
    if path.exists() and not smoke:
        return
    if name == "ultrasam":
        # Resize position embeddings for the benchmark's compute budget.
        img_size, batch = 512, 2
        tower = ultrasam_encoder(weights, img_size)
    elif name == "sonobase":
        img_size, batch = 1024, 1           # SonoBase's native input size; ImageNet normalisation (SAM2Transforms)
        tower = sonobase_encoder()
    elif name == "echocare":
        img_size, batch = 256, 2            # EchoCare's pretraining size
        tower = echocare_encoder(weights)
    elif name == "tusa":
        img_size, batch = 128, 12           # TUSA's input size
        tower = tusa_encoder(weights)
    elif name == "openus":
        img_size, batch = 224, 2
        tower = openus_encoder(weights, source)
    else:
        img_size, batch = 224, 12
        # URFM's downstream classification recipe averages patch tokens.
        tower = mae_encoder(weights, pool="avg" if name in ("urfm", "urfm_l") else "token",
                            arch="vit_large_patch16_224" if name == "urfm_l" else "vit_base_patch16_224")
    tower.to(device).eval()
    samples = get_spec("cadsel").manifest()
    frames = sorted((s for s in samples if s.modality == "EUS"), key=lambda s: s.image)
    loader = DataLoader(e54.FrameViews(frames, 4, img_size), batch_size=batch, num_workers=workers)
    mean_rgb, std_rgb = (IMAGENET_MEAN, IMAGENET_STD)
    if name != "ultrasam":
        mean_rgb, std_rgb = (tuple(255 * x for x in v) for v in e60.e59.IMAGENET)
    mean = torch.tensor(mean_rgb, device=device)[None, :, None, None]
    std = torch.tensor(std_rgb, device=device)[None, :, None, None]
    features = []
    for views in loader:
        b, v = views.shape[:2]
        pixels = (views.flatten(0, 1).to(device).float() - mean) / std
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            pred = tower(pixels)
        row = pred.float().reshape(b, v, -1).cpu().numpy().astype(np.float16)
        if not np.isfinite(row).all():
            raise ValueError(f"Invalid frame descriptor from {name}")
        if smoke:
            print(f"{name}: smoke passed, {row.shape[-1]} dimensions per EUS frame", flush=True)
            return
        features.append(row)
        if len(features) % 50 == 0:
            print(f"{name}: {min(len(frames), len(features) * batch)}/{len(frames)} EUS frames", flush=True)
    with np.load(e60.FEATURES["gutcore"](), allow_pickle=False) as reference:
        wle = {k: reference[k] for k in reference.files if k.startswith("WLE_")}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, EUS_feats=np.concatenate(features), EUS_patient=[s.patient_key for s in frames], **wle)
    tmp.replace(path)
    print(f"{name}: extracted {len(frames)} EUS frames", flush=True)


def run(name, seed, device, *, feature_path=None, out=None):
    features = e54.Features(feature_path if feature_path is not None else cache_path(name), device)
    out = OUT / name if out is None else out
    for task in screen.e49.TASKS:
        expected = [out / "oof" / f"{arm}__{task}__s{seed}.npz"
                    for arm in ("eus_only", "gated", "late_avg")]
        if all(path.is_file() for path in expected):
            print(f"{name} {task} seed={seed} already complete", flush=True)
            continue
        classes = screen.patient_classes(task)
        wle = screen.frozen_oof("wle_only", task, seed)
        rows = {c: [] for c in ("eus_only", "gated", "late_avg")}
        for fold, fit, select, test, labels, paired in screen.splits(task, seed):
            idx = wle["fold"] == fold
            screen.verify_reference({k: v[idx] for k, v in wle.items()}, test, [labels[k] for k in test],
                                    [fold] * len(test), [k in paired for k in test])
            if set(features.frames["EUS"]) != paired:
                raise ValueError("The EUS cache does not cover the expected patients")
            test_eus = [k for k in test if k in paired]
            eus, _, _ = e60.train(features, "eus_only", [k for k in fit if k in paired],
                                  [k for k in select if k in paired], test_eus, labels, len(classes), seed, fold)
            gated, _, _ = e60.train(features, "gated", fit, select, test, labels, len(classes), seed, fold)
            late = wle["probs"][idx].copy()
            p = np.array([k in paired for k in test])
            late[p] = (late[p] + eus) / 2
            for c, keys, pred in (("eus_only", test_eus, eus), ("gated", test, gated), ("late_avg", test, late)):
                rows[c].extend((k, fold, labels[k], k in paired, prob) for k, prob in zip(keys, pred))
            print(f"{name} {task} seed={seed} fold={fold} complete", flush=True)
        for condition, data in rows.items():
            screen.save_oof(out, condition, task, seed, data)


def report(names, out=None):
    """``out``: a separate report folder (default: the main fusion / eus_only tables). With
    both URFM sizes named, the panel adds URFM-L vs URFM-B (Claude, 2026-11-29)."""
    out = OUT if out is None else out
    for task in screen.e49.TASKS:
        def new_oof(encoder, condition, seed):
            return screen.read_oof(OUT / encoder / "oof" / f"{condition}__{task}__s{seed}.npz")

        for scope, arms, pops in (("fusion", ("gated", "late_avg"), screen.e49.POPULATIONS),
                                  ("eus_only", ("eus_only",), ("eus", "rectum"))):
            sources = {f"usfm_{c}": (lambda s, c=c: screen.frozen_oof(c, task, s)) for c in arms}
            sources.update({f"{name}_{c}": (lambda s, name=name, c=c: new_oof(name, c, s))
                            for name in names for c in arms})
            comparisons = [(f"{name}_{c}", f"usfm_{c}") for name in names for c in arms]
            if scope == "fusion":
                sources["wle_only"] = lambda s: screen.frozen_oof("wle_only", task, s)
                comparisons.extend((f"{name}_{c}", "wle_only") for name in names for c in arms)
            if {"urfm", "urfm_l"} <= set(names):
                comparisons.extend((f"urfm_l_{c}", f"urfm_{c}") for c in arms)
            screen.compare(out / scope / task, task, sources, comparisons, populations=pops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "train", "report"))
    parser.add_argument("--models", nargs="+", choices=("ultrasam", "openus", "ultrafedfm", "urfm", "urfm_l", "sonobase",
                                                       "echocare", "tusa"),
                        required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--source", type=Path, default=CACHE / "OpenUS-src")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, choices=e54.SEEDS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report-dir", type=Path, default=None,
                        help="report: write the tables here instead of the main fusion / eus_only folders")
    args = parser.parse_args()
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.step == "report":
        with (CACHE / "report.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            report(args.models, args.report_dir)
        return
    if len(args.models) != 1:
        parser.error("extract and train accept one encoder at a time")
    name = args.models[0]
    device = torch.device(args.device)
    if args.step == "extract":
        if args.weights is None:
            parser.error("extract needs --weights")
        with (CACHE / f"{name}-extract.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            extract(name, args.weights, device, args.workers, args.source, args.smoke)
    else:
        for seed in e54.SEEDS if args.seed is None else (args.seed,):
            with (CACHE / f"{name}-s{seed}.lock").open("a") as lock:
                flock(lock, LOCK_EX)
                run(name, seed, device)


if __name__ == "__main__":
    main()
