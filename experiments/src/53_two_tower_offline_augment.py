"""Build a private offline augmentation cache for the CAD-SEL two-tower trainer.

Set CADSEL_DATA_ROOT to the original release, then run from the repo root:

    python -m experiments.src.53_two_tower_offline_augment --factor 3 --lesion-crop

Use --factor 4 for three copies per original or --dry-run to audit the split
and source images before writing. The default output is under external_data/.
Use --wle-geometry on whole frames to add rotations, flips and bounded shifts
to the WLE intensity and color adjustments. EUS uses intensity adjustments.
Pass the reported cache path to experiment 34 with --offline-augmentation,
--inner-val-fraction 0.2 and the same --img-size and --lesion-crop settings.

Each seed/fold manifest contains the original fit, select and test assignments.
Variants are stored once per source frame across folds. The trainer checks
the fold's assignments against the original release and only loads variants
from its fit patients. These files are model inputs for classification.
"""

from __future__ import annotations

import argparse
import tempfile
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

from cadsel.config import PROJECT_ROOT, resolve_roots
from cadsel.data import patient_level_folds, split_group
from cadsel.external_datasets import get_spec
from cadsel.offline_augmentation import (
    FACTORS,
    INNER_FRACTION,
    N_FOLDS,
    RECIPE,
    SEEDS,
    WLE_GEOMETRY_RECIPE,
    _json_bytes,
    fit_select_split,
    index_sources,
    split_ids,
    write_variants,
)


def _build_cache(args) -> None:
    images, labels = resolve_roots()
    recipe = WLE_GEOMETRY_RECIPE if args.wle_geometry else RECIPE
    output = (args.output or PROJECT_ROOT / "external_data" / (
        f"cadsel-offline-v{recipe}-{args.factor}x-{args.img_size}-"
        f"{'lesion' if args.lesion_crop else 'full'}"
    )).resolve()
    if output.is_relative_to(images.parent.resolve()) or output.is_relative_to(labels.parent.resolve()):
        raise ValueError("choose a cache path outside the original CAD-SEL data directory")
    if not args.dry_run and output.exists():
        raise FileExistsError(f"cache output already exists: {output}")

    spec = get_spec("cadsel")
    originals = spec.manifest()
    ids, dataset_hash = index_sources(originals, audit_duplicates=True)
    print(f"Audited {len(originals)} original frames for exact cross-patient RGB duplicates.", flush=True)
    fit_sources = {}
    splits = {}
    for seed in dict.fromkeys(args.seeds):
        splits[str(seed)] = []
        folds = patient_level_folds(originals, n_folds=N_FOLDS, seed=seed, strata_key=spec.strata_key)
        for fold, (outer_train, test) in enumerate(folds):
            fit, select = fit_select_split(
                outer_train, test, seed=seed, fold=fold, fraction=INNER_FRACTION, strata_key=spec.strata_key,
            )
            splits[str(seed)].append(split_ids(ids, fit, select, test))
            fit_sources.update((ids[s.image], s) for s in fit)
            n_fit, n_select, n_test = (len({split_group(s) for s in part}) for part in (fit, select, test))
            print(f"Seed {seed:3d}, fold {fold}: patients fit/select/test {n_fit}/{n_select}/{n_test}; "
                  f"fit frames {len(fit)} -> {len(fit) * args.factor}", flush=True)
    n_variants = len(fit_sources) * (args.factor - 1)
    if args.dry_run:
        print(f"Dry run: {n_variants} unique variant files would be written to {output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        staging = Path(tmp) / "cache"
        staging.mkdir()
        variants = {}
        with (ZipFile(staging / "frames.zip", "w") if args.packed else nullcontext()) as archive:
            for i, (source_id, sample) in enumerate(sorted(fit_sources.items()), 1):
                variants[source_id] = write_variants(
                    staging, sample, source_id, factor=args.factor, img_size=args.img_size,
                    lesion_crop=args.lesion_crop, recipe=recipe, archive=archive,
                )
                if i % 500 == 0:
                    print(f"Augmented {i}/{len(fit_sources)} source frames", flush=True)
        manifest = {
            "recipe": recipe,
            "factor": args.factor,
            "img_size": args.img_size,
            "lesion_crop": args.lesion_crop,
            "dataset_sha256": dataset_hash,
            "splits": splits,
            "variants": variants,
        }
        if args.packed:
            manifest["storage"] = "zip"
        (staging / "manifest.json").write_bytes(_json_bytes(manifest))
        staging.rename(output)
    print(f"Wrote {n_variants} variant frames and manifest to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--factor", choices=FACTORS, type=int, default=3,
                        help="total fit examples per original, including the original (default: 3)")
    parser.add_argument("--img-size", type=int, default=224, help="square model input size (default: 224)")
    parser.add_argument("--lesion-crop", action="store_true", help="use experiment 34's annotated lesion crop")
    parser.add_argument("--wle-geometry", action="store_true",
                        help="add WLE quarter-turns, left-right flips and bounded shifts to whole frames")
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS,
                        help="CV seeds to prepare (default: 42 123 7)")
    parser.add_argument("--output", type=Path, help="new cache directory (default: under external_data/)")
    parser.add_argument("--packed", action="store_true", help="store the PNG variants in one ZIP file")
    parser.add_argument("--dry-run", action="store_true", help="audit originals and list planned counts")
    args = parser.parse_args()
    if args.img_size <= 0:
        parser.error("--img-size must be positive")
    if args.wle_geometry and args.lesion_crop:
        parser.error("--wle-geometry requires whole frames")
    try:
        _build_cache(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Offline augmentation stopped: {exc}\n")


if __name__ == "__main__":
    main()
