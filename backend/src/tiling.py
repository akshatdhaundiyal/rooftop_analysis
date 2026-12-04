import json
import os
import warnings

import cv2
import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from models.dataset import load_binary_mask, pair_by_stem

MANIFEST_NAME = "patches.json"


def _split_tiles(stems, val_fraction, rng):
    """Assign whole source tiles to train or validation."""
    stems = sorted(stems)
    rng.shuffle(stems)
    val_count = round(len(stems) * val_fraction)
    if val_fraction > 0 and len(stems) > 1:
        val_count = max(1, val_count)
    val_count = min(val_count, len(stems) - 1) if len(stems) > 1 else 0
    return {stem: ("val" if index < val_count else "train") for index, stem in enumerate(stems)}


def _window_origins(width, height, patch_size, stride):
    columns = (width - patch_size) // stride + 1 if width >= patch_size else 0
    rows = (height - patch_size) // stride + 1 if height >= patch_size else 0
    origins = [(col * stride, row * stride) for row in range(rows) for col in range(columns)]
    dropped = {
        "columns": width - ((columns - 1) * stride + patch_size) if columns else width,
        "rows": height - ((rows - 1) * stride + patch_size) if rows else height,
    }
    return origins, dropped


def _read_mask_window(src, x, y, patch_size):
    window = Window(x, y, patch_size, patch_size)
    return load_binary_mask(src.read(1, window=window))


def _read_image_window(src, x, y, patch_size):
    window = Window(x, y, patch_size, patch_size)
    bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
    data = src.read(bands, window=window)
    return np.moveaxis(data, 0, 2)


def _select_empty_patches(roof_count, empty_candidates, max_empty_fraction, rng):
    """Keep roof-free patches so they make up at most `max_empty_fraction` of the kept set."""
    if max_empty_fraction >= 1.0:
        return list(empty_candidates)
    allowed = int(max_empty_fraction / (1.0 - max_empty_fraction) * roof_count)
    if allowed >= len(empty_candidates):
        return list(empty_candidates)
    chosen = rng.choice(len(empty_candidates), size=allowed, replace=False)
    return [empty_candidates[index] for index in sorted(chosen)]


def tile_dataset(image_dir, mask_dir, output_dir, patch_size=512, stride=None,
                 val_fraction=0.2, max_empty_fraction=0.1, seed=0):
    """
    Cut large image/mask tiles into fixed-size PNG patches under output_dir/{train,val}/{images,masks}
    and write output_dir/patches.json describing where each patch came from.
    Whole source tiles go to either train or val, never both.
    """
    stride = stride or patch_size
    rng = np.random.default_rng(seed)
    pairs = {os.path.splitext(img)[0]: (img, msk) for img, msk in pair_by_stem(image_dir, mask_dir)}
    split_of = _split_tiles(list(pairs), val_fraction, rng)

    for split in ('train', 'val'):
        existing = os.path.join(output_dir, split)
        if any(files for _, _, files in os.walk(existing)):
            raise ValueError(f"{existing} already holds patches; choose an empty output folder or delete it first")

    candidates = {"train": [], "val": []}
    dropped = {}
    for stem, (image_name, mask_name) in sorted(pairs.items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(os.path.join(mask_dir, mask_name)) as mask_src:
                origins, dropped[stem] = _window_origins(mask_src.width, mask_src.height, patch_size, stride)
                for x, y in origins:
                    has_roof = bool(_read_mask_window(mask_src, x, y, patch_size).any())
                    candidates[split_of[stem]].append((stem, x, y, has_roof))
        if dropped[stem]["columns"] or dropped[stem]["rows"]:
            print(f"{stem}: dropped {dropped[stem]['columns']} pixel columns and "
                  f"{dropped[stem]['rows']} rows at the ragged edge")

    kept = {}
    for split, items in candidates.items():
        roofed = [item for item in items if item[3]]
        empty = [item for item in items if not item[3]]
        kept[split] = sorted(roofed + _select_empty_patches(len(roofed), empty, max_empty_fraction, rng))

    if val_fraction > 0 and not kept['val']:
        print('Warning: no validation patches were written (too few source tiles, or every validation patch was roof-free); '
              'training with --data_dir will need a validation set')

    manifest = []
    open_sources = {}
    try:
        for split, items in kept.items():
            for sub in ("images", "masks"):
                os.makedirs(os.path.join(output_dir, split, sub), exist_ok=True)
            for stem, x, y, _ in items:
                image_name, mask_name = pairs[stem]
                if stem not in open_sources:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", NotGeoreferencedWarning)
                        open_sources[stem] = (
                            rasterio.open(os.path.join(image_dir, image_name)),
                            rasterio.open(os.path.join(mask_dir, mask_name)),
                        )
                image_src, mask_src = open_sources[stem]
                name = f"{stem}_x{x}_y{y}.png"
                image = _read_image_window(image_src, x, y, patch_size)
                mask = _read_mask_window(mask_src, x, y, patch_size).astype(np.uint8) * 255
                cv2.imwrite(os.path.join(output_dir, split, "images", name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(output_dir, split, "masks", name), mask)

                georeferenced = image_src.crs is not None
                origin = image_src.transform @ (x, y) if georeferenced else (None, None)
                manifest.append({
                    "file": f"{split}/images/{name}",
                    "split": split,
                    "source_tile": stem,
                    "x": x,
                    "y": y,
                    "patch_size": patch_size,
                    "epsg": image_src.crs.to_epsg() if georeferenced else None,
                    "pixel_size": abs(image_src.transform.a) if georeferenced else None,
                    "origin_x": origin[0],
                    "origin_y": origin[1],
                })
    finally:
        for image_src, mask_src in open_sources.values():
            image_src.close()
            mask_src.close()

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, MANIFEST_NAME), "w") as handle:
        json.dump({"patches": manifest}, handle, indent=2)

    counts = {split: len(items) for split, items in kept.items()}
    print(f"Wrote {counts['train']} train and {counts['val']} val patches to {output_dir}")
    return {"counts": counts, "dropped": dropped}
