import os
import cv2
import numpy as np
import torch

from models.unet import UNet
from models.yolov8_detector import YOLORooftopDetector
from models.dataset import get_val_transforms
from vectorize import (
    ANCHOR_LAT,
    ANCHOR_LON,
    DEFAULT_MIN_AREA,
    DEFAULT_SIMPLIFY_FRACTION,
    DEG_PER_PX,
    AnchorGeoref,
    build_geojson,
    extract_roofs_from_polygons,
    extract_roofs_from_probabilities,
    load_manifest_georef,
    save_geojson,
)


def load_image(image_path):
    """Read an image in BGR order, raising a ValueError that names the path when it cannot be decoded."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return image


def _resolve_georef(image_path, anchor_lat, anchor_lon, deg_per_px):
    """Use the tile manifest beside the image when it has an entry; otherwise the anchor and scale."""
    return load_manifest_georef(image_path) or AnchorGeoref(anchor_lat, anchor_lon, deg_per_px)


def _draw_roofs(image, roofs, color=(200, 180, 20), fill_color=(180, 150, 0)):
    """Outline each roof and tint its inside."""
    outlines = [roof["points"].reshape(-1, 1, 2) for roof in roofs]
    overlay = image.copy()
    cv2.drawContours(overlay, outlines, -1, color, 2)
    tint = np.zeros_like(image)
    cv2.drawContours(tint, outlines, -1, fill_color, -1)
    return cv2.addWeighted(overlay, 0.7, tint, 0.3, 0)


def run_unet_inference(model_path, image_path, output_dir, threshold=0.5, img_size=256,
                       simplify_fraction=DEFAULT_SIMPLIFY_FRACTION, min_area=DEFAULT_MIN_AREA,
                       anchor_lat=ANCHOR_LAT, anchor_lon=ANCHOR_LON, deg_per_px=DEG_PER_PX):
    """
    Runs a trained PyTorch U-Net model on the target image, draws overlay, and exports roofs as GeoJSON.
    """
    print(f"Running U-Net inference on: {image_path}")
    original_img = load_image(image_path)
    h, w, _ = original_img.shape
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Load U-Net Model (map to CPU if it was trained on GPU)
    model = UNet(n_channels=3, n_classes=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 2. Preprocess with the validation transforms and predict
    transform = get_val_transforms(img_size)
    augmented = transform(image=cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    img_tensor = augmented['image'].unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(img_tensor)).squeeze().cpu().numpy()

    # 3. Back to original resolution, then trace and simplify roofs
    probabilities = cv2.resize(probabilities, (w, h))
    roofs = extract_roofs_from_probabilities(probabilities, threshold, simplify_fraction, min_area)
    binary_mask = (probabilities > threshold).astype(np.uint8) * 255

    # 4. Save results
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, 'output_mask.png'), binary_mask)
    cv2.imwrite(os.path.join(output_dir, 'output_overlay.png'), _draw_roofs(original_img, roofs))

    georef = _resolve_georef(image_path, anchor_lat, anchor_lon, deg_per_px)
    collection = build_geojson(roofs, os.path.basename(image_path), w, h, georef, 'unet')
    save_geojson(collection, os.path.join(output_dir, 'output_boundaries.geojson'))

    print(f"U-Net Inference finished successfully! Output saved in: {output_dir}")
    print(f"Detected {len(roofs)} buildings in the aerial view.")


def run_yolo_inference(model_path, image_path, output_dir, conf=0.25,
                       simplify_fraction=DEFAULT_SIMPLIFY_FRACTION, min_area=DEFAULT_MIN_AREA,
                       anchor_lat=ANCHOR_LAT, anchor_lon=ANCHOR_LON, deg_per_px=DEG_PER_PX):
    """
    Runs YOLOv8 segmentation on the target image, draws boxes and outlines, and exports roofs as GeoJSON.
    """
    print(f"Running YOLOv8 inference on: {image_path}")
    original_img = load_image(image_path)
    h, w, _ = original_img.shape

    detector = YOLORooftopDetector(model_path=model_path)
    boxes, masks, scores = detector.detect_and_segment(image_path, conf_threshold=conf)
    roofs = extract_roofs_from_polygons(masks, scores, simplify_fraction, min_area)

    overlay_img = _draw_roofs(original_img, roofs, color=(240, 60, 60), fill_color=(200, 40, 40))
    for box in boxes:
        x1, y1, x2, y2, confidence, _ = box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(overlay_img, (x1, y1), (x2, y2), (240, 60, 60), 2)
        cv2.putText(overlay_img, f"rooftop: {confidence:.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 60, 60), 1)

    binary_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(binary_mask, [roof["points"].reshape(-1, 1, 2) for roof in roofs], -1, 255, -1)

    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, 'output_overlay.png'), overlay_img)
    cv2.imwrite(os.path.join(output_dir, 'output_mask.png'), binary_mask)

    georef = _resolve_georef(image_path, anchor_lat, anchor_lon, deg_per_px)
    collection = build_geojson(roofs, os.path.basename(image_path), w, h, georef, 'yolo')
    save_geojson(collection, os.path.join(output_dir, 'output_boundaries.geojson'))

    print(f"YOLOv8 Inference finished successfully! Output saved in: {output_dir}")
    print(f"Detected {len(roofs)} buildings in the aerial view.")
