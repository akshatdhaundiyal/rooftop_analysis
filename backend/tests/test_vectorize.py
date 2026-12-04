import json

import cv2
import numpy as np
import pytest
import rasterio.warp

from vectorize import (
    ANCHOR_LAT,
    ANCHOR_LON,
    DEG_PER_PX,
    AnchorGeoref,
    ManifestGeoref,
    build_geojson,
    extract_roofs_from_probabilities,
    load_manifest_georef,
    simplify_contour,
)


def _square_map(size=100, x0=20, y0=20, x1=80, y1=70, value=0.8):
    probabilities = np.zeros((size, size), np.float32)
    probabilities[y0:y1, x0:x1] = value
    return probabilities


def test_noisy_rectangle_simplifies_to_four_vertices():
    probabilities = _square_map()
    probabilities[20, 40:43] = 0.0  # notch in the top edge
    probabilities[70, 50:52] = 0.8  # bump on the bottom edge
    roofs = extract_roofs_from_probabilities(probabilities, threshold=0.5)
    assert len(roofs) == 1
    assert len(roofs[0]["points"]) == 4


def test_zero_tolerance_keeps_traced_vertices():
    probabilities = _square_map()
    probabilities[20, 40:43] = 0.0
    contours, _ = cv2.findContours((probabilities > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    traced = contours[0].reshape(-1, 2)
    assert np.array_equal(simplify_contour(traced, 0.0), traced)
    roofs = extract_roofs_from_probabilities(probabilities, simplify_fraction=0.0)
    assert len(roofs[0]["points"]) == len(traced)


def test_speck_is_dropped_by_default_and_kept_with_zero_minimum():
    probabilities = np.zeros((60, 60), np.float32)
    probabilities[10:12, 10:15] = 0.9  # ten pixels
    assert extract_roofs_from_probabilities(probabilities) == []
    assert len(extract_roofs_from_probabilities(probabilities, min_area=0)) == 1


def test_confidence_is_mean_probability_inside_polygon():
    roofs = extract_roofs_from_probabilities(_square_map(value=0.8))
    assert roofs[0]["confidence"] == pytest.approx(0.8, abs=1e-6)


def test_threshold_above_maximum_gives_valid_empty_collection():
    roofs = extract_roofs_from_probabilities(_square_map(value=0.8), threshold=0.95)
    assert roofs == []
    collection = build_geojson(roofs, "x.png", 100, 100, AnchorGeoref(), "unet")
    assert collection["type"] == "FeatureCollection"
    assert collection["features"] == []
    assert collection["rooftop_meta"]["image_name"] == "x.png"


def test_rings_are_closed_and_pixel_ring_is_open():
    roofs = extract_roofs_from_probabilities(_square_map())
    collection = build_geojson(roofs, "x.png", 100, 100, AnchorGeoref(), "unet")
    feature = collection["features"][0]
    ring = feature["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]
    assert len(feature["properties"]["pixel_ring"]) == len(ring) - 1


def test_anchor_mapping_without_manifest():
    roof = {"points": np.array([[100, 50], [110, 50], [110, 60]]), "confidence": 0.5, "area_px": 50.0}
    collection = build_geojson([roof], "x.png", 200, 200, AnchorGeoref(), "unet")
    lon, lat = collection["features"][0]["geometry"]["coordinates"][0][0]
    assert lon == pytest.approx(ANCHOR_LON + 100 * DEG_PER_PX)
    assert lat == pytest.approx(ANCHOR_LAT - 50 * DEG_PER_PX)
    meta = collection["rooftop_meta"]
    assert meta["georeferenced"] is False
    assert meta["gsd_m_per_px"] is None


def _manifest(tmp_path, entry):
    (tmp_path / "train" / "images").mkdir(parents=True)
    image = tmp_path / "train" / "images" / "tile_x0_y0.png"
    cv2.imwrite(str(image), np.zeros((32, 32, 3), np.uint8))
    (tmp_path / "patches.json").write_text(json.dumps({"patches": [entry]}))
    return str(image)


def test_manifest_georeference_matches_rasterio_and_reports_gsd(tmp_path):
    entry = {
        "file": "train/images/tile_x0_y0.png", "split": "train", "source_tile": "tile",
        "x": 0, "y": 0, "patch_size": 32, "epsg": 2193, "pixel_size": 0.075,
        "origin_x": 1568310.0, "origin_y": 5177895.0,
    }
    image = _manifest(tmp_path, entry)
    georef = load_manifest_georef(image)
    assert isinstance(georef, ManifestGeoref)

    roof = {"points": np.array([[0, 0], [10, 0], [10, 10]]), "confidence": 0.5, "area_px": 50.0}
    collection = build_geojson([roof], "tile_x0_y0.png", 32, 32, georef, "unet")
    ring = collection["features"][0]["geometry"]["coordinates"][0]
    eastings = [1568310.0, 1568310.0 + 10 * 0.075, 1568310.0 + 10 * 0.075]
    northings = [5177895.0, 5177895.0, 5177895.0 - 10 * 0.075]
    expected_lons, expected_lats = rasterio.warp.transform("EPSG:2193", "EPSG:4326", eastings, northings)
    for (lon, lat), expected_lon, expected_lat in zip(ring, expected_lons, expected_lats):
        assert lon == pytest.approx(expected_lon, abs=1e-7)
        assert lat == pytest.approx(expected_lat, abs=1e-7)
    lon, lat = ring[0]
    assert 172 < lon < 173 and -44 < lat < -43  # longitude and latitude are not swapped
    meta = collection["rooftop_meta"]
    assert meta["gsd_m_per_px"] == pytest.approx(0.075)
    assert meta["georeferenced"] is True


def test_image_without_manifest_entry_has_no_georeference(tmp_path):
    entry = {"file": "other.png", "epsg": None}
    image = _manifest(tmp_path, entry)
    assert load_manifest_georef(image) is None


def test_meta_carries_image_name_and_size():
    collection = build_geojson([], "photo.png", 640, 480, AnchorGeoref(), "yolo")
    meta = collection["rooftop_meta"]
    assert (meta["image_name"], meta["image_width"], meta["image_height"], meta["model_type"]) == ("photo.png", 640, 480, "yolo")
