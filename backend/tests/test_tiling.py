import json
import os

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import tiling

ORIGIN_X, ORIGIN_Y, PIXEL = 1568000.0, 5177000.0, 0.075


def _write_tif(path, array, georeferenced=True, origin=(ORIGIN_X, ORIGIN_Y)):
    count = 1 if array.ndim == 2 else array.shape[2]
    data = array[np.newaxis] if array.ndim == 2 else np.moveaxis(array, 2, 0)
    kwargs = {}
    if georeferenced:
        kwargs = {"crs": "EPSG:2193", "transform": from_origin(origin[0], origin[1], PIXEL, PIXEL)}
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
        count=count, dtype="uint8", **kwargs,
    ) as dst:
        dst.write(data)


def _tile(root, stem, size=64, roof=True, georeferenced=True, origin=(ORIGIN_X, ORIGIN_Y)):
    (root / "images").mkdir(exist_ok=True)
    (root / "masks").mkdir(exist_ok=True)
    rng = np.random.default_rng(abs(hash(stem)) % 1000)
    image = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    if roof:
        mask[: size // 2, : size // 2] = 1
    _write_tif(root / "images" / f"{stem}.tif", image, georeferenced, origin)
    _write_tif(root / "masks" / f"{stem}.tif", mask, georeferenced, origin)


def _run(root, out, **kwargs):
    options = {"patch_size": 32, "val_fraction": 0.0, "max_empty_fraction": 1.0, "seed": 0}
    options.update(kwargs)
    return tiling.tile_dataset(str(root / "images"), str(root / "masks"), str(out), **options)


def _patch_files(out, split, kind):
    folder = out / split / kind
    return sorted(os.listdir(folder)) if folder.exists() else []


def test_exact_multiple_yields_four_patches(tmp_path):
    _tile(tmp_path, "t1")
    _run(tmp_path, tmp_path / "out")
    assert len(_patch_files(tmp_path / "out", "train", "images")) == 4
    assert len(_patch_files(tmp_path / "out", "train", "masks")) == 4


def test_ragged_edge_is_dropped_and_reported(tmp_path):
    _tile(tmp_path, "t1", size=70)
    summary = _run(tmp_path, tmp_path / "out")
    assert len(_patch_files(tmp_path / "out", "train", "images")) == 4
    assert summary["dropped"]["t1"] == {"columns": 6, "rows": 6}


def test_split_is_by_source_tile(tmp_path):
    for stem in ["a", "b", "c", "d"]:
        _tile(tmp_path, stem)
    out = tmp_path / "out"
    _run(tmp_path, out, val_fraction=0.25)
    val_stems = {name.split("_x")[0] for name in _patch_files(out, "val", "images")}
    train_stems = {name.split("_x")[0] for name in _patch_files(out, "train", "images")}
    assert len(val_stems) == 1
    assert len(train_stems) == 3
    assert not val_stems & train_stems


def test_same_seed_gives_same_split(tmp_path):
    for stem in ["a", "b", "c", "d"]:
        _tile(tmp_path, stem)
    _run(tmp_path, tmp_path / "one", val_fraction=0.25, seed=3)
    _run(tmp_path, tmp_path / "two", val_fraction=0.25, seed=3)
    assert _patch_files(tmp_path / "one", "val", "images") == _patch_files(tmp_path / "two", "val", "images")


def test_roof_free_cap_of_zero_drops_empty_patches(tmp_path):
    _tile(tmp_path, "t1")
    out = tmp_path / "out"
    _run(tmp_path, out, max_empty_fraction=0.0)
    names = _patch_files(out, "train", "images")
    assert names == ["t1_x0_y0.png"]
    mask = cv2.imread(str(out / "train" / "masks" / names[0]), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) == {255}


def test_manifest_reproduces_source_coordinates(tmp_path):
    _tile(tmp_path, "t1")
    out = tmp_path / "out"
    _run(tmp_path, out)
    manifest = json.loads((out / "patches.json").read_text())
    entry = next(p for p in manifest["patches"] if p["file"].endswith("t1_x32_y32.png"))
    assert entry["source_tile"] == "t1"
    assert (entry["x"], entry["y"]) == (32, 32)
    assert entry["epsg"] == 2193
    assert entry["pixel_size"] == pytest.approx(PIXEL)
    assert entry["origin_x"] == pytest.approx(ORIGIN_X + 32 * PIXEL)
    assert entry["origin_y"] == pytest.approx(ORIGIN_Y - 32 * PIXEL)


def test_plain_png_pair_tiles_with_null_epsg(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "p.png"), np.full((64, 64, 3), 50, np.uint8))
    mask = np.zeros((64, 64), np.uint8)
    mask[:32, :32] = 255
    cv2.imwrite(str(tmp_path / "masks" / "p.png"), mask)
    out = tmp_path / "out"
    _run(tmp_path, out)
    manifest = json.loads((out / "patches.json").read_text())
    assert len(manifest["patches"]) == 4
    assert all(p["epsg"] is None for p in manifest["patches"])


def test_image_without_mask_stops_with_file_named(tmp_path):
    _tile(tmp_path, "t1")
    _write_tif(tmp_path / "images" / "lonely.tif", np.zeros((64, 64, 3), np.uint8))
    with pytest.raises(ValueError, match="lonely.tif"):
        _run(tmp_path, tmp_path / "out")


def test_tiling_into_a_non_empty_output_folder_is_refused(tmp_path):
    for stem in ["a", "b", "c", "d"]:
        _tile(tmp_path, stem)
    out = tmp_path / "out"
    _run(tmp_path, out, val_fraction=0.25, seed=1)
    with pytest.raises(ValueError, match="already holds patches"):
        _run(tmp_path, out, val_fraction=0.25, seed=2)
