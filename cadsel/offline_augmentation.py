"""Fit-only, disk-backed augmentation for the CAD-SEL two-tower experiment."""

from __future__ import annotations

import hashlib
import json
import math
import random
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageEnhance

from .config import resolve_roots
from .data import Sample, patient_level_split, read_yolo_label, split_group
from .joint_fusion_data import _lesion_crop

RECIPE = 1
WLE_GEOMETRY_RECIPE = 2
FACTORS = (3, 4)
SEEDS = (42, 123, 7)
N_FOLDS = 5
INNER_FRACTION = 0.2


def fit_select_split(outer_train, test, *, seed, fold, fraction, strata_key):
    fit, select = patient_level_split(
        outer_train, val_fraction=fraction, seed=seed + 1000 + fold, strata_key=strata_key,
    )
    fit_keys, select_keys, test_keys = ({split_group(s) for s in part} for part in (fit, select, test))
    if fit_keys & select_keys or fit_keys & test_keys or select_keys & test_keys:
        raise ValueError("fit/select/test patient sets overlap")
    return fit, select


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def index_sources(samples, *, audit_duplicates: bool = False):
    """Identify the exact release, independent of its absolute mount path."""
    images_root, labels_root = resolve_roots()
    ids, source_hashes, owners = {}, {}, {}
    for sample in samples:
        identity = (split_group(sample), sample.patient_key, sample.modality,
                    Path(sample.image).relative_to(images_root).as_posix(),
                    Path(sample.label).relative_to(labels_root).as_posix())
        source_id = _digest(_json_bytes(identity))
        if sample.image in ids:
            raise ValueError(f"repeated source path in CAD-SEL manifest: {sample.image}")
        ids[sample.image] = source_id
        image_bytes = Path(sample.image).read_bytes()
        source_hashes[source_id] = (_digest(image_bytes), _digest(Path(sample.label).read_bytes()))
        if audit_duplicates:
            # Compare decoded RGB, so re-encoding or different file metadata
            # cannot conceal an exact copy assigned to a different patient.
            with Image.open(BytesIO(image_bytes)) as source:
                image = source.convert("RGB")
            pixel_id = _digest(_json_bytes(image.size) + image.tobytes())
            previous = owners.setdefault(pixel_id, sample)
            if split_group(previous) != split_group(sample):
                raise ValueError(f"identical RGB frames assigned to different patients: "
                                 f"{previous.image} and {sample.image}")
    return ids, _digest(_json_bytes(source_hashes))


def split_ids(ids, fit, select, test) -> dict[str, list[str]]:
    return {name: sorted(ids[s.image] for s in samples)
            for name, samples in (("fit", fit), ("select", select), ("test", test))}


# Fixed, independent per-image transforms. Spatial coordinates are preserved,
# and EUS levels are adjusted without color jitter. No parameters are fit.
_WLE_ADJUSTMENTS = ((1.12, 0.96, 1.08), (0.88, 1.06, 0.92), (1.04, 1.12, 1.02))
_EUS_ADJUSTMENTS = ((1.12, 1.00, 1.00), (0.88, 1.06, 1.00), (1.03, 1.12, 1.00))


def _variant_path(root: Path, source_id: str, version: int) -> Path:
    return root / "frames" / source_id[:2] / f"{source_id}-{version}.png"


def _annotation_bounds(sample: Sample) -> tuple[float, float, float, float] | None:
    """Union of the visible parts of the original YOLO boxes, in unit coordinates."""
    boxes = []
    for _, cx, cy, w, h in read_yolo_label(sample.label):
        left, top = max(0, cx - w / 2), max(0, cy - h / 2)
        right, bottom = min(1, cx + w / 2), min(1, cy + h / 2)
        if left < right and top < bottom:
            boxes.append((left, top, right, bottom))
    if not boxes:
        return None
    left, top, right, bottom = zip(*boxes)
    return min(left), min(top), max(right), max(bottom)


def _wle_geometry(image: Image.Image, bounds: tuple[float, float, float, float] | None,
                  source_id: str, version: int) -> Image.Image:
    """Apply a quarter-turn, a left-right flip on odd copies, and a bounded shift."""
    rng = random.Random(int(source_id, 16) + version)
    for _ in range(1 + (int(source_id, 16) + version - 1) % 3):
        image = image.transpose(Image.Transpose.ROTATE_90)
        if bounds is not None:
            x1, y1, x2, y2 = bounds
            bounds = y1, 1 - x2, y2, 1 - x1
    if version % 2 == 1:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if bounds is not None:
            x1, y1, x2, y2 = bounds
            bounds = 1 - x2, y1, 1 - x1, y2

    if bounds is None:
        return image

    width, height = image.size
    x1, y1, x2, y2 = bounds
    x_limit, y_limit = max(1, int(0.05 * width)), max(1, int(0.05 * height))
    dx = rng.choice((-1, 1)) * rng.randint(1, x_limit)
    dy = rng.choice((-1, 1)) * rng.randint(1, y_limit)
    # Quantize inward so the shifted region still contains every annotated box.
    dx = min(math.floor((1 - x2) * width), max(math.ceil(-x1 * width), dx))
    dy = min(math.floor((1 - y2) * height), max(math.ceil(-y1 * height), dy))
    return image.transform(image.size, Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy),
                           fillcolor=(0, 0, 0))


def write_variants(root: Path, sample: Sample, source_id: str, *,
                   factor: int, img_size: int, lesion_crop: bool, recipe: int = RECIPE,
                   archive: ZipFile | None = None) -> list[str]:
    with Image.open(sample.image) as source:
        image = source.convert("RGB")
    if lesion_crop:
        image = _lesion_crop(image, sample)
    image = image.resize((img_size, img_size), Image.Resampling.BILINEAR)
    adjustments = _EUS_ADJUSTMENTS if sample.modality == "EUS" else _WLE_ADJUSTMENTS
    geometry = recipe == WLE_GEOMETRY_RECIPE and sample.modality == "WLE"
    bounds = _annotation_bounds(sample) if geometry else None
    hashes = []
    for version, (brightness, contrast, saturation) in enumerate(adjustments[:factor - 1], 1):
        variant = ImageEnhance.Brightness(image).enhance(brightness)
        variant = ImageEnhance.Contrast(variant).enhance(contrast)
        if sample.modality == "WLE":
            variant = ImageEnhance.Color(variant).enhance(saturation)
        if geometry:
            variant = _wle_geometry(variant, bounds, source_id, version)
        path = _variant_path(root, source_id, version)
        buffer = BytesIO()
        variant.save(buffer, "PNG")
        data = buffer.getvalue()
        if archive is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        else:
            archive.writestr(path.relative_to(root).as_posix(), data)
        hashes.append(_digest(data))
    return hashes


class OfflineAugmentation:
    def __init__(self, root: Path, samples, *, seed: int, img_size: int, lesion_crop: bool):
        self.root = root
        raw = (root / "manifest.json").read_bytes()
        self.manifest = json.loads(raw)
        self.recipe = self.manifest["recipe"]
        self.factor = self.manifest["factor"]
        if (self.recipe not in (RECIPE, WLE_GEOMETRY_RECIPE) or self.factor not in FACTORS
                or (self.recipe == WLE_GEOMETRY_RECIPE and lesion_crop)
                or self.manifest["img_size"] != img_size or self.manifest["lesion_crop"] != lesion_crop):
            raise ValueError("offline cache recipe, image size or lesion-crop setting does not match this run")
        self.splits = self.manifest["splits"].get(str(seed))
        if self.splits is None or len(self.splits) != N_FOLDS:
            raise ValueError(f"offline cache is missing splits for seed {seed}")
        self.ids, dataset_hash = index_sources(samples)
        if self.manifest["dataset_sha256"] != dataset_hash:
            raise ValueError("offline cache was built from a different CAD-SEL manifest or source files")
        self.cache_id = _digest(raw)
        storage = self.manifest.get("storage", "files")
        if storage not in ("files", "zip"):
            raise ValueError(f"unsupported offline cache storage: {storage}")
        self.packed = storage == "zip"
        self._verified: dict[str, tuple[Path | bytes, ...]] = {}

    def for_fold(self, fold, fit, select, test, modalities) -> dict[str, tuple[Path | bytes, ...]]:
        # The current split is authoritative. Never use the cache to assign
        # patients or follow file paths supplied by its manifest.
        if self.splits[fold] != split_ids(self.ids, fit, select, test):
            raise ValueError(f"offline cache split does not match current fit/select/test assignment for fold {fold}")
        variants = {}
        with (ZipFile(self.root / "frames.zip") if self.packed else nullcontext()) as archive:
            for sample in fit:
                if sample.modality not in modalities:
                    continue
                source_id = self.ids[sample.image]
                if source_id not in self._verified:
                    hashes = self.manifest["variants"].get(source_id, [])
                    if len(hashes) != self.factor - 1:
                        raise ValueError(f"offline cache has missing variants for {sample.image}")
                    frames = []
                    for i, expected in enumerate(hashes, 1):
                        path = _variant_path(self.root, source_id, i)
                        data = (path.read_bytes() if archive is None
                                else archive.read(path.relative_to(self.root).as_posix()))
                        if _digest(data) != expected:
                            raise ValueError(f"offline cache image failed its integrity check: {path}")
                        frames.append(path if archive is None else data)
                    self._verified[source_id] = tuple(frames)
                variants[sample.image] = self._verified[source_id]
        return variants
