"""Joint end-to-end two-tower WLE+EUS model: two independently trainable
backbones (one per modality) feeding ``cadsel.fusion.FusionHead`` directly, so
the fusion loss backpropagates all the way into both backbones -- unlike
``cadsel.fusion.extract_features`` / ``cadsel.classifier_fusion_features``,
which both freeze the per-modality feature extractor beforehand and only ever
train the small head on top of a static, pre-computed feature cache.

The tower backbone is selectable (``TOWERS``). The torchvision CNN builders
mirror ``experiments/finetune_classifier.py::build_cnn_backbone``'s branches
and ``'partial'`` freeze definitions, and the DINOv3 tower mirrors its
``Dinov3Classifier`` (duplicated rather than imported: ``cadsel/`` doesn't
otherwise depend on ``experiments/``) -- keep them in sync by hand if those
change. Each tower outputs one pooled descriptor per frame, never class
logits: ``FusionHead`` supplies its own classifier on top of the fused
patient descriptor.

The ultrasound towers (``US_TOWERS``) are timm ViTs loaded from the authors'
released checkpoints, which must be downloaded into ``CADSEL_US_WEIGHTS``.
``tusa_swin`` (TUSA's MONAI Swin encoder, experiment 116) loads its checkpoint
from ``CADSEL_TUSA_WEIGHTS`` or ``CADSEL_US_WEIGHTS`` (see ``_build_tusa_tower``).
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .classification_data import make_classification_normalizer
from .config import MODALITY_NAMES, MODALITY_STATS, PROJECT_ROOT
from .fusion import FusionHead

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# backbone -> (pooled feature dim, input normalisation). "modality" keeps the
# two-tower's original per-modality MODALITY_STATS for the torchvision CNNs;
# the HF towers use their own pretraining convention (DINOv3/DeiT: ImageNet
# stats -- cadsel/config.py documents how CADSEL-stat inputs degrade DINOv3;
# MobileViT: raw [0, 1], its image processor does no mean/std normalisation).
TOWERS = {
    "efficientnet_b0": (1280, "modality"),
    "resnet50": (2048, "modality"),
    "convnext_tiny": (768, "modality"),
    "mobilenet_v3_large": (960, "modality"),
    "mobilevit_s": (640, "unit"),
    "deit_s": (384, "imagenet"),
    "dinov3_vits16": (384, "imagenet"),
    "dinov3_vitb16": (768, "imagenet"),
    "dinov3_vitl16": (1024, "imagenet"),
    # ultrasound-pretrained; all three were pretrained on grayscale-as-RGB
    # images with ImageNet normalisation, at 224 px
    "usfmae_vitb16": (768, "imagenet"),
    "usfm_vitb16": (768, "imagenet"),
    "tinyusfm": (192, "imagenet"),
    # TUSA's Swin encoder + 256-d latent head (experiment 116): fed 34's ImageNet-normalised 224 px frames like
    # every tower, it converts them to its own 128 px grayscale input inside (see _TusaTower)
    "tusa_swin": (256, "imagenet"),
    # GI-endoscopy-pretrained (see _build_gutcore_tower), its own channel stats
    "gutcore_vitl14": (1024, "gutcore"),
    # DINOv2 ViT-L/14, ImageNet normalisation (see _build_dinov2_tower): the released weights and
    # after 83's continued DINO pretraining on open endoscopy data (round 7, Claude 2026-12-04)
    "dinov2_vitl14": (1024, "imagenet"),
    "hkv_dinov2_vitl14": (1024, "imagenet"),
    "hkvrc_dinov2_vitl14": (1024, "imagenet"),
}
# DINOv2 tower -> environment variable naming 83's ``teacher_backbone.pt`` (None: timm's released weights)
DINOV2_TOWERS = {
    "dinov2_vitl14": None,
    "hkv_dinov2_vitl14": "CADSEL_HKV_WEIGHTS",       # HyperKvasir
    "hkvrc_dinov2_vitl14": "CADSEL_HKVRC_WEIGHTS",   # HyperKvasir + REAL-Colon, continued from hkv
}
GUTCORE_STATS = ((0.570873, 0.328645, 0.251895), (0.273905, 0.198141, 0.171382))
HF_MODEL_NAMES = {
    "mobilevit_s": "apple/mobilevit-small",
    "deit_s": "facebook/deit-small-patch16-224",
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}


# backbone -> (checkpoint file in CADSEL_US_WEIGHTS, where it comes from)
US_TOWERS = {
    "usfmae_vitb16": ("usfmae_100ep.pth",
                      "USF-MAE, Megahed et al., BSPC 2026 (MIT); github.com/Yusufii9/USF-MAE, 100-epoch checkpoint"),
    "usfm_vitb16": ("usfm_latest.pth",
                    "USFM, Jiao et al., Med Image Anal 2024 (CC BY-NC 4.0); github.com/openmedlab/USFM, USFM_latest.pth"),
    "tinyusfm": ("tinyusfm.pth",
                 "TinyUSFM, IEEE JBHI 2026 (Apache-2.0); github.com/MacDunno/TinyUSFM"),
}
US_WEIGHTS_DIR = Path(os.environ.get("CADSEL_US_WEIGHTS", PROJECT_ROOT / "weights" / "ultrasound"))
# tusa_swin: TUSA's original PyTorch checkpoint, CADSEL_TUSA_WEIGHTS or this file in CADSEL_US_WEIGHTS (never committed)
TUSA_FILE = "tusa_unet.pt"
TUSA_SHA256 = "079096570a0795e8f22b148f65c5bfd588411f5e3576a5895e7249fd80f2ef95"
TUSA_SOURCE = ("TUSA, Grutman et al., arXiv 2602.01444 (GPL-3.0 weights); github.com/talg2324/tusa, unet.pt, "
               "mirrored at huggingface.co/zeahub/ultrapips-tusa")
TUSA_SIZE = 128


def _freeze_all_but(model: nn.Module, trainable_modules: list[nn.Module]) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for m in trainable_modules:
        for p in m.parameters():
            p.requires_grad = True


def _build_cnn_tower(backbone: str) -> tuple[nn.Module, list[nn.Module]]:
    """ImageNet-pretrained torchvision CNN, backbone-only (pooled descriptor
    out), plus the modules ``'partial'`` leaves trainable."""
    if backbone == "efficientnet_b0":
        model = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        model.classifier = nn.Identity()
        partial = [model.features[-2], model.features[-1]]
    elif backbone == "resnet50":
        model = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
        model.fc = nn.Identity()
        partial = [model.layer4]
    elif backbone == "convnext_tiny":
        model = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        model.classifier[-1] = nn.Identity()   # keeps the LayerNorm2d + Flatten
        partial = [model.features[-1], model.classifier]
    elif backbone == "mobilenet_v3_large":
        model = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.DEFAULT)
        model.classifier = nn.Identity()
        partial = [model.features[-2], model.features[-1]]
    else:
        raise ValueError(f"unknown CNN tower {backbone!r}")
    return model, partial


class _HFTower(nn.Module):
    """Hugging Face vision backbone -> one pooled descriptor per frame: the
    CLS token (``last_hidden_state[:, 0]``, already final-normed) for the
    ViTs, ``pooler_output`` for MobileViT. ``flip_bgr`` reverses the channel
    order, matching ``MobileViTImageProcessor``'s ``do_flip_channel_order``."""

    def __init__(self, model: nn.Module, pool: str, flip_bgr: bool = False) -> None:
        super().__init__()
        self.model = model
        self.pool = pool
        self.flip_bgr = flip_bgr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.flip_bgr:
            x = x.flip(1)
        out = self.model(pixel_values=x)
        return out.pooler_output if self.pool == "pooler" else out.last_hidden_state[:, 0]


def dinov3_blocks(model: nn.Module) -> nn.ModuleList:
    """DINOv3ViTModel's transformer blocks: transformers 5.x nests them as
    ``model.model.layer``, 4.x keeps them at ``model.layer``."""
    return model.model.layer if hasattr(model, "model") else model.layer


def _build_hf_tower(backbone: str, unfreeze_last_n: int) -> tuple[nn.Module, list[nn.Module]]:
    from transformers import AutoModel, MobileViTModel, ViTModel

    from .models import _load_hf_token

    name, token = HF_MODEL_NAMES[backbone], _load_hf_token()
    if backbone == "mobilevit_s":
        model = MobileViTModel.from_pretrained(name, token=token)
        return _HFTower(model, "pooler", flip_bgr=True), [model.encoder.layer[-1], model.conv_1x1_exp]
    if backbone == "deit_s":
        model = ViTModel.from_pretrained(name, token=token, add_pooling_layer=False)
        # transformers 5.x moved ViT's blocks from ``encoder.layer`` to ``layers``
        blocks = model.layers if hasattr(model, "layers") else model.encoder.layer
        return _HFTower(model, "cls"), [*blocks[-unfreeze_last_n:], model.layernorm]
    if backbone.startswith("dinov3_"):
        model = AutoModel.from_pretrained(name, token=token)
        return _HFTower(model, "cls"), [*dinov3_blocks(model)[-unfreeze_last_n:], model.norm]
    raise ValueError(f"unknown HF tower {backbone!r}")


def _us_state_dict(path: Path) -> dict:
    """Encoder weights from an ultrasound checkpoint, with wrapper prefixes
    and the MAE decoder / classifier head stripped. ``weights_only`` loading,
    so an untrusted pickle cannot run code."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict", "teacher", "student"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    out = {}
    for k, v in state.items():
        for prefix in ("module.model.", "module.", "model.", "backbone.", "encoder."):
            if k.startswith(prefix):
                k = k[len(prefix):]
                break
        if k.startswith(("decoder", "mask_token", "head.", "head_dist.")):
            continue
        out[k] = v
    return out


def _build_us_tower(backbone: str, unfreeze_last_n: int) -> tuple[nn.Module, list[nn.Module]]:
    """An ultrasound-pretrained ViT that returns the mean of its patch tokens
    after a final LayerNorm, the pooling all three were fine-tuned with."""
    from timm.models.beit import Beit
    from timm.models.vision_transformer import VisionTransformer

    if backbone == "usfm_vitb16":       # BEiT-style: relative position bias, layer scale
        model = Beit(img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                     qkv_bias=True, use_abs_pos_emb=False, use_rel_pos_bias=True,
                     use_shared_rel_pos_bias=False, init_values=0.1, global_pool="avg", num_classes=0)
    else:
        dim = TOWERS[backbone][0]
        model = VisionTransformer(img_size=224, patch_size=16, embed_dim=dim, depth=12, num_heads=12,
                                  qkv_bias=True, global_pool="avg", fc_norm=True, num_classes=0)
    path = US_WEIGHTS_DIR / US_TOWERS[backbone][0]
    if not path.exists():
        raise SystemExit(f"{path} missing: download it ({US_TOWERS[backbone][1]}) or set CADSEL_US_WEIGHTS")
    state = _us_state_dict(path)
    shared = state.pop("rel_pos_bias.relative_position_bias_table", None)
    state.pop("rel_pos_bias.relative_position_index", None)
    if shared is not None:
        # BEiT pretraining shares one relative-position table across blocks; the
        # USFM fine-tuning config gives each block its own, copied from it
        for i in range(len(model.blocks)):
            state[f"blocks.{i}.attn.relative_position_bias_table"] = shared.clone()
    if "fc_norm.weight" not in state and "norm.weight" in state:
        # pretrained with a final norm on the CLS path: reuse it for the pooled tokens
        state["fc_norm.weight"], state["fc_norm.bias"] = state.pop("norm.weight"), state.pop("norm.bias")
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.endswith("relative_position_index")]
    if missing:
        raise SystemExit(f"{path.name} does not fit {backbone}: {len(missing)} missing, e.g. {missing[:4]}")
    return model, [*model.blocks[-unfreeze_last_n:], model.fc_norm]


class _TusaTower(nn.Module):
    """TUSA's encoder as a tower (experiment 116, Claude 2026-12-18). 34 feeds 224 px frames normalised with
    ImageNet statistics; TUSA was trained on 128 px grayscale in [-1, 1]. So the tower undoes the normalisation,
    resizes to 128 px with antialiasing, converts to grayscale (ITU-R 601 weights, as 67's frozen screen did) and
    scales to [-1, 1]; the descriptor is TUSA's 256-d latent (deepest Swin stage -> Linear-BN-ReLU-Linear). The
    latent head's BatchNorm stays in eval mode in training, so its running statistics stay as pretrained (its
    weights may train)."""

    def __init__(self, vit: nn.Module, head: nn.Sequential) -> None:
        super().__init__()
        self.vit, self.head = vit, head
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("luma", torch.tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True) -> "_TusaTower":
        super().train(mode)
        self.head[1].eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = (x.float() * self.std + self.mean).clamp(0, 1)
        rgb = F.interpolate(rgb, size=(TUSA_SIZE, TUSA_SIZE), mode="bilinear", align_corners=False, antialias=True)
        gray = ((rgb * self.luma).sum(dim=1, keepdim=True) - 0.5) / 0.5
        deepest = self.vit(gray, True)[-1]
        return self.head(deepest.float().flatten(1))


def _build_tusa_tower() -> tuple[nn.Module, list[nn.Module]]:
    """TUSA (``TUSA_SOURCE``): MONAI's SwinUNETR-v2 encoder (feature 36, depths 2-3-4-5, patch 2, window 7) and
    its latent head, built as experiment 67's ``tusa_encoder`` did; the decoder is not built. Checkpoint from
    ``CADSEL_TUSA_WEIGHTS``, else ``TUSA_FILE`` in ``CADSEL_US_WEIGHTS``; SHA-256 checked, strict loads.
    ``'partial'`` trains the last stage (``layers4``, its v2 conv block ``layers4c``) and the latent head."""
    from monai.networks.nets.swin_unetr import MERGING_MODE, SwinTransformer

    path = Path(os.environ.get("CADSEL_TUSA_WEIGHTS") or US_WEIGHTS_DIR / TUSA_FILE)
    if not path.is_file():
        raise SystemExit(f"tusa_swin: {path} missing: download {TUSA_SOURCE}, then set CADSEL_TUSA_WEIGHTS "
                         f"or save it as {TUSA_FILE} in CADSEL_US_WEIGHTS")
    digest = _sha256(str(path.resolve()))
    if digest != TUSA_SHA256:
        raise SystemExit(f"tusa_swin: {path} has sha256 {digest}, expected TUSA's unet.pt {TUSA_SHA256}")
    vit = SwinTransformer(in_chans=1, embed_dim=36, window_size=(7, 7), patch_size=(2, 2), depths=(2, 3, 4, 5),
                          num_heads=(3, 6, 12, 24), mlp_ratio=4.0, qkv_bias=True, drop_rate=0.0, attn_drop_rate=0.0,
                          drop_path_rate=0.0, norm_layer=nn.LayerNorm, patch_norm=False, use_checkpoint=False,
                          spatial_dims=2, downsample=MERGING_MODE["merging"], use_v2=True)
    head = nn.Sequential(nn.Linear(36 * 16 * (TUSA_SIZE // 32) ** 2, 256), nn.BatchNorm1d(256), nn.ReLU(),
                         nn.Linear(256, 256))
    state = torch.load(path, map_location="cpu", weights_only=True)
    vit.load_state_dict({k.removeprefix("swinViT."): v for k, v in state.items() if k.startswith("swinViT.")},
                        strict=True)
    head.load_state_dict({k.removeprefix("latent."): v for k, v in state.items() if k.startswith("latent.")},
                         strict=True)
    return _TusaTower(vit, head), [vit.layers4, vit.layers4c, head]


def _build_gutcore_tower(unfreeze_last_n: int) -> tuple[nn.Module, list[nn.Module]]:
    """GutCore ViT-L/14 (Kim et al., medRxiv 2026, doi:10.64898/2026.07.01.26356993;
    PolyForm Noncommercial 1.0.0): a DINOv3-style ViT pretrained on 5.6M GI
    endoscopy images; returns the CLS token after the final norm. Built with
    the authors' code, not vendored here: ``CADSEL_GUTCORE_SRC`` is the ``src``
    folder of a github.com/SMC-GutX/GutCore clone, ``CADSEL_GUTCORE_WEIGHTS``
    is ``GutCore-ViT-L.pth`` (Hugging Face SMC-GutX/GutCore, revision v0.1.0;
    SHA-256 checked, strict load). Pretrained at 336 px; its RoPE takes 34's
    224 px as is (experiment 59: frozen features at 224 match 336). Stochastic
    depth off, like the other towers."""
    import dataclasses
    import sys

    src, weights = os.environ.get("CADSEL_GUTCORE_SRC"), os.environ.get("CADSEL_GUTCORE_WEIGHTS")
    if not src or not weights:
        raise SystemExit("gutcore_vitl14 needs CADSEL_GUTCORE_SRC (GutCore clone's src/) and "
                         "CADSEL_GUTCORE_WEIGHTS (GutCore-ViT-L.pth)")
    if src not in sys.path:
        sys.path.insert(0, src)
    from gutcore.config import ENCODER_CONFIG, ENCODER_FILENAME
    from gutcore.encoder import build_encoder
    from gutcore.weights import load_model_state_dict, verify_model_file

    assert (ENCODER_CONFIG.mean, ENCODER_CONFIG.std) == GUTCORE_STATS
    model = build_encoder(dataclasses.replace(ENCODER_CONFIG, drop_path_rate=0.0))
    path = verify_model_file(Path(weights), ENCODER_FILENAME)
    model.load_state_dict(load_model_state_dict(path, model.state_dict().keys()), strict=True)
    return model, [*model.blocks[-unfreeze_last_n:], model.norm]


@functools.lru_cache(maxsize=None)
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _build_dinov2_tower(backbone: str, unfreeze_last_n: int) -> tuple[nn.Module, list[nn.Module]]:
    """DINOv2 ViT-L/14 (timm ``vit_large_patch14_dinov2.lvd142m``, Apache-2.0) at 34's 224 px
    (16x16 patches): returns the CLS token after the final norm, the feature experiment 59 screened.
    ``dinov2_vitl14`` loads timm's released weights; the ``hkv``/``hkvrc`` towers load 83's teacher
    backbone (fp16, 37x37 position grid; strict load) from the file their ``DINOV2_TOWERS`` variable
    names. The position embedding is resampled to 16x16 the way timm resamples the released weights.
    Stochastic depth off, like the other towers."""
    import timm
    from timm.layers import resample_abs_pos_embed

    env = DINOV2_TOWERS[backbone]
    model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=env is None, num_classes=0,
                              img_size=224, drop_path_rate=0.0)
    if env is not None:
        path = os.environ.get(env)
        if not path or not Path(path).is_file():
            raise SystemExit(f"{backbone} needs {env}: 83's teacher_backbone.pt")
        state = {k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
        state["pos_embed"] = resample_abs_pos_embed(state["pos_embed"], model.patch_embed.grid_size,
                                                    num_prefix_tokens=1)
        model.load_state_dict(state, strict=True)
        print(f"{backbone}: {Path(path).name} sha256 {_sha256(str(Path(path).resolve()))[:16]}, strict load",
              flush=True)
    return model, [*model.blocks[-unfreeze_last_n:], model.norm]


class _LoRAProjection(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16) -> None:
        super().__init__()
        self.base = base
        self.in_features = base.in_features  # GutCore's attention also reads this.
        self.scale = alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Call the base projection so GutCore's masked key bias stays in effect.
        return self.base(inputs) + self.scale * self.up(self.down(inputs))


# rank-8 LoRA on every block's qkv and output projection (34 --freeze lora)
LORA_TOWERS = ("gutcore_vitl14", "usfm_vitb16")


def build_tower(backbone: str = "efficientnet_b0", freeze: str = "partial",
                unfreeze_last_n: int = 4) -> nn.Module:
    """One modality's tower. ``'partial'`` leaves only the last stage (CNNs)
    or the last ``unfreeze_last_n`` transformer blocks + final norm (ViTs)
    trainable."""
    if backbone not in TOWERS:
        raise ValueError(f"unknown tower backbone {backbone!r}; expected one of {sorted(TOWERS)}")
    if freeze == "lora" and backbone not in LORA_TOWERS:
        raise ValueError(f"LoRA is defined only for {', '.join(LORA_TOWERS)}")
    if backbone in HF_MODEL_NAMES:
        model, partial = _build_hf_tower(backbone, unfreeze_last_n)
    elif backbone in US_TOWERS:
        model, partial = _build_us_tower(backbone, unfreeze_last_n)
    elif backbone == "gutcore_vitl14":
        model, partial = _build_gutcore_tower(unfreeze_last_n)
    elif backbone == "tusa_swin":
        model, partial = _build_tusa_tower()
    elif backbone in DINOV2_TOWERS:
        model, partial = _build_dinov2_tower(backbone, unfreeze_last_n)
    else:
        model, partial = _build_cnn_tower(backbone)

    if freeze == "none":
        pass
    elif freeze == "partial":
        _freeze_all_but(model, partial)
    elif freeze == "lora":
        model.requires_grad_(False)
        for block in model.blocks:
            if getattr(block.attn, "q_bias", None) is not None:
                # timm's BEiT attention (USFM) otherwise calls F.linear on qkv.weight with its
                # separate q/v bias, bypassing the module and so the adapter; the separate-bias
                # path calls qkv(x) and then adds the same bias (Claude, 2026-11-29)
                block.attn.qkv_bias_separate = True
            block.attn.qkv = _LoRAProjection(block.attn.qkv)
            block.attn.proj = _LoRAProjection(block.attn.proj)
    else:
        raise ValueError(f"unknown freeze mode {freeze!r}")
    return model


def tower_normalizers(backbone: str = "efficientnet_b0", modalities=None, modality_stats=None) -> dict:
    """``{modality: uint8 -> normalised float}`` for ``backbone``'s input
    convention (see ``TOWERS``). ``modalities`` / ``modality_stats`` default
    to CAD-SEL's (``MODALITY_NAMES`` / ``MODALITY_STATS``); other datasets
    pass their own per-modality stats for the "modality"-normalised CNNs."""
    modalities = list(MODALITY_NAMES if modalities is None else modalities)
    norm = TOWERS[backbone][1]
    if norm == "modality":
        table = MODALITY_STATS if modality_stats is None else modality_stats
        return {m: make_classification_normalizer(*table[m]) for m in modalities}
    if norm == "imagenet":
        stats = (IMAGENET_MEAN, IMAGENET_STD)
    elif norm == "gutcore":
        stats = GUTCORE_STATS
    else:
        stats = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    return {m: make_classification_normalizer(*stats) for m in modalities}


def model_normalizers(tower_backbones: dict, modality_stats=None, *, imagenet_for_modality=False) -> dict:
    """``tower_normalizers`` per modality when the towers differ:
    ``tower_backbones`` maps each modality to its tower backbone."""
    if imagenet_for_modality:
        modality_stats = {m: (IMAGENET_MEAN, IMAGENET_STD) for m in tower_backbones}
    return {m: tower_normalizers(b, [m], modality_stats)[m] for m, b in tower_backbones.items()}


class JointTwoTowerModel(nn.Module):
    """Two independent towers (one per modality) + an unmodified
    ``cadsel.fusion.FusionHead``. Both towers use ``backbone`` unless
    ``tower_backbones`` ({modality: backbone}) overrides one, e.g. an
    ultrasound-pretrained EUS tower beside a DINOv3 WLE tower. ``backbone``
    defaults to EfficientNet-B0, the original (and only) architecture of every
    checkpoint saved before the tower was made selectable.
    """

    def __init__(self, n_classes: int, backbone: str = "efficientnet_b0", freeze: str = "partial",
                 fusion: str = "gated", modality_dropout: float = 0.3,
                 dropout: float = 0.3, unfreeze_last_n: int = 4, modalities=None,
                 aux_heads: bool = False, aux_detach: bool = False,
                 tower_backbones: dict | None = None, align_dim: int = 0,
                 film: bool = False, hierarchical: bool = False, pool: str = "attention",
                 pair_views: bool = False) -> None:
        super().__init__()
        # pool: "attention" (default) or "mean" over each stream's frames (cadsel.fusion.AttentionPool)
        # pair_views (experiment 114): every WLE x EUS frame pair fused and classified (cadsel.fusion.FusionHead)
        if pair_views and hierarchical:
            raise ValueError("pair_views averages softmax probabilities over pairs; it takes no hierarchical head")
        # hierarchical (CAD-SEL subtype only): the head emits 7 logits, NET-vs-other (2), NET grade
        # (2: G1, G2) and other subtype (3); see ``hierarchical_log_probs``
        if hierarchical and n_classes != 5:
            raise ValueError("hierarchical needs the 5 CAD-SEL subtypes (NET_G1, NET_G2, 3 others)")
        self.hierarchical = hierarchical
        self.backbone_name = backbone
        self.freeze = freeze
        # one tower per modality; a single modality gives the single-backbone model
        self.modalities = list(MODALITY_NAMES if modalities is None else modalities)
        unknown = set(tower_backbones or {}) - set(self.modalities)
        if unknown:
            raise ValueError(f"tower_backbones names modalities {sorted(unknown)} not in {self.modalities}")
        self.tower_backbones = {m: (tower_backbones or {}).get(m, backbone) for m in self.modalities}
        self.feat_dims = {m: TOWERS[b][0] for m, b in self.tower_backbones.items()}
        self.backbones = nn.ModuleDict({
            m: build_tower(b, freeze, unfreeze_last_n) for m, b in self.tower_backbones.items()
        })
        self.head = FusionHead(
            self.feat_dims, 7 if hierarchical else n_classes,
            modality_dropout=modality_dropout, fusion=fusion, dropout=dropout,
            modalities=self.modalities, aux_heads=aux_heads, aux_detach=aux_detach, align_dim=align_dim,
            film=film, pool=pool, pair_views=pair_views,
        )

    def checkpoint_state(self) -> dict:
        if self.freeze == "lora":
            # The base comes from the same pretrained weight file (GutCore's is SHA-256-verified).
            return {name: param.detach() for name, param in self.named_parameters()
                    if param.requires_grad}
        return self.state_dict()

    def load_checkpoint_state(self, state: dict) -> None:
        if self.freeze != "lora":
            self.load_state_dict(state)
            return
        expected = {name for name, param in self.named_parameters() if param.requires_grad}
        if state.keys() != expected:
            missing, unexpected = sorted(expected - state.keys()), sorted(state.keys() - expected)
            raise ValueError(f"Incomplete LoRA checkpoint: missing={missing}, unexpected={unexpected}")
        self.load_state_dict(state, strict=False)

    def tower_parameters(self, modality: str):
        """Everything only ``modality`` passes through: backbone, attention pool, encoder."""
        yield from self.backbones[modality].parameters()
        yield from self.head.pools[modality].parameters()
        yield from self.head.encoders[modality].parameters()

    def forward(self, images: dict[str, torch.Tensor], masks: dict[str, torch.Tensor],
                return_aux: bool = False, return_embed: bool = False):
        """``images[modality]``: (B, T, C, H, W) float, already normalised.
        ``masks[modality]``: (B, T), 1 for a real frame, 0 for padding.

        Only real frames go through the backbone; padded/absent-modality slots
        get a zero descriptor, the same convention ``cadsel.fusion.make_batch``
        uses for a genuinely absent modality. Previously every slot went
        through, so in training the EUS tower's BatchNorm batch statistics
        (and running stats) were computed partly over the constant images of
        the 220 WLE-only patients. Eval output is unchanged by this: BatchNorm
        uses running stats per sample there, and padded features were already
        masked to zero.
        """
        batch: dict[str, torch.Tensor] = {}
        for modality in self.modalities:
            imgs, mask = images[modality], masks[modality]
            B, T, C, H, W = imgs.shape
            real = mask.reshape(B * T) > 0.5
            feats = imgs.new_zeros(B * T, self.feat_dims[modality])
            if real.any():
                out = self.backbones[modality](imgs.reshape(B * T, C, H, W)[real])
                feats[real] = out.to(feats.dtype)
            batch[modality] = feats.reshape(B, T, -1) * mask.unsqueeze(-1)
            batch[f"{modality}_mask"] = mask
        out = self.head(batch, return_aux=return_aux, return_embed=return_embed)
        if self.hierarchical and not self.training:
            # eval: 5 subtype log-probabilities, so softmax / argmax downstream need no change
            return hierarchical_log_probs(out)
        return out


def hierarchical_log_probs(logits: torch.Tensor) -> torch.Tensor:
    """7 hierarchical logits -> 5 subtype log-probabilities:
    log p(NET) + log p(grade | NET) for G1/G2, log p(other) + log p(subtype | other) for the rest
    (the same factorisation as experiment 64's frozen-feature screen)."""
    binary, net, other = (part.float().log_softmax(dim=1) for part in logits.split((2, 2, 3), dim=1))
    return torch.cat((binary[:, :1] + net, binary[:, 1:] + other), dim=1)


def hierarchical_balanced_softmax_loss(logits: torch.Tensor, y: torch.Tensor,
                                       counts: torch.Tensor) -> torch.Tensor:
    """Balanced-softmax CE at each level of the hierarchy (experiment 64's loss): NET vs other on
    every patient, grade on NET patients, subtype on the others. ``counts``: fit-set class counts (5)."""
    binary, net, other = logits.float().split((2, 2, 3), dim=1)
    is_net = y < 2
    log_c = counts.clamp_min(1).log()
    binary_log_c = torch.stack((counts[:2].sum(), counts[2:].sum())).clamp_min(1).log()
    loss = F.cross_entropy(binary + binary_log_c, (~is_net).long())
    if is_net.any():
        loss = loss + F.cross_entropy(net[is_net] + log_c[:2], y[is_net])
    if (~is_net).any():
        loss = loss + F.cross_entropy(other[~is_net] + log_c[2:], y[~is_net] - 2)
    return loss
