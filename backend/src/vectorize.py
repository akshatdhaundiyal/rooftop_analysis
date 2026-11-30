import json
import os

import cv2
import numpy as np
import rasterio.warp

from tiling import MANIFEST_NAME

ANCHOR_LAT = 39.7392
ANCHOR_LON = -104.9903
DEG_PER_PX = 0.000002
DEFAULT_SIMPLIFY_FRACTION = 0.01
DEFAULT_MIN_AREA = 50.0


class AnchorGeoref:
    """Places pixels on a flat grid of degrees around a chosen anchor; not a real georeference."""
    georeferenced = False
    gsd_m_per_px = None

    def __init__(self, lat=ANCHOR_LAT, lon=ANCHOR_LON, deg_per_px=DEG_PER_PX):
        self.lat = lat
        self.lon = lon
        self.deg_per_px = deg_per_px

    def to_lonlat(self, points):
        return [[self.lon + float(x) * self.deg_per_px, self.lat - float(y) * self.deg_per_px] for x, y in points]


class ManifestGeoref:
    """Georeference for a patch cut by the tile command: a north-up grid in a projected CRS."""
    georeferenced = True

    def __init__(self, epsg, pixel_size, origin_x, origin_y):
        self.epsg = epsg
        self.gsd_m_per_px = pixel_size
        self.origin_x = origin_x
        self.origin_y = origin_y

    def to_lonlat(self, points):
        eastings = [self.origin_x + float(x) * self.gsd_m_per_px for x, _ in points]
        northings = [self.origin_y - float(y) * self.gsd_m_per_px for _, y in points]
        lons, lats = rasterio.warp.transform(f"EPSG:{self.epsg}", "EPSG:4326", eastings, northings)
        return [[lon, lat] for lon, lat in zip(lons, lats)]


def load_manifest_georef(image_path):
    """
    Look for the patches.json written by the tile command in the image's folder or up to
    three folders above it. Returns a ManifestGeoref when the image has a georeferenced entry.
    """
    name = os.path.basename(image_path)
    folder = os.path.dirname(os.path.abspath(image_path))
    for _ in range(4):
        manifest_path = os.path.join(folder, MANIFEST_NAME)
        if os.path.isfile(manifest_path):
            with open(manifest_path) as handle:
                patches = json.load(handle)["patches"]
            for entry in patches:
                if os.path.basename(entry["file"]) == name and entry.get("epsg") is not None:
                    return ManifestGeoref(entry["epsg"], entry["pixel_size"], entry["origin_x"], entry["origin_y"])
            return None
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return None


def simplify_contour(points, fraction):
    """Ramer-Douglas-Peucker simplification with a tolerance of `fraction` of the contour perimeter."""
    if fraction <= 0:
        return points
    contour = points.reshape(-1, 1, 2).astype(np.int32)
    epsilon = fraction * cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)


def _roof(points, confidence):
    area = float(cv2.contourArea(points.reshape(-1, 1, 2).astype(np.int32)))
    return {"points": points.astype(np.int32), "confidence": float(confidence), "area_px": area}


def extract_roofs_from_probabilities(probabilities, threshold=0.5, simplify_fraction=DEFAULT_SIMPLIFY_FRACTION,
                                     min_area=DEFAULT_MIN_AREA):
    """
    Trace roofs in a per-pixel probability map. Each roof's confidence is the mean
    probability inside its simplified outline. Roofs smaller than min_area pixels are dropped.
    """
    binary = (probabilities > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    roofs = []
    for contour in contours:
        points = simplify_contour(contour.reshape(-1, 2), simplify_fraction)
        if len(points) < 3:
            continue
        roof = _roof(points, 0.0)
        if roof["area_px"] < min_area:
            continue
        x, y, w, h = cv2.boundingRect(roof["points"])
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [roof["points"] - np.array([x, y], np.int32)], 1)
        roof["confidence"] = float(probabilities[y:y + h, x:x + w][inside == 1].mean())
        roofs.append(roof)
    return roofs


def extract_roofs_from_polygons(polygons, scores, simplify_fraction=DEFAULT_SIMPLIFY_FRACTION,
                                min_area=DEFAULT_MIN_AREA):
    """Simplify instance polygons that already carry a model score each, dropping small ones."""
    roofs = []
    for polygon, score in zip(polygons, scores):
        points = simplify_contour(np.asarray(polygon).reshape(-1, 2), simplify_fraction)
        if len(points) < 3:
            continue
        roof = _roof(points, score)
        if roof["area_px"] >= min_area:
            roofs.append(roof)
    return roofs


def build_geojson(roofs, image_name, width, height, georef, model_type):
    """Build the FeatureCollection shared with the dashboard: geometry in WGS84, outlines in pixels."""
    features = []
    for index, roof in enumerate(roofs):
        ring = georef.to_lonlat(roof["points"])
        ring.append(ring[0])
        features.append({
            "type": "Feature",
            "properties": {
                "id": index + 1,
                "label": "rooftop",
                "confidence": roof["confidence"],
                "area_px": roof["area_px"],
                "pixel_ring": [[int(x), int(y)] for x, y in roof["points"]],
            },
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })

    return {
        "type": "FeatureCollection",
        "features": features,
        "rooftop_meta": {
            "image_name": image_name,
            "image_width": int(width),
            "image_height": int(height),
            "gsd_m_per_px": georef.gsd_m_per_px,
            "georeferenced": georef.georeferenced,
            "model_type": model_type,
        },
    }


def save_geojson(collection, save_path):
    with open(save_path, 'w') as handle:
        json.dump(collection, handle, indent=2)
    print(f"Exported GIS boundaries to: {save_path}")
