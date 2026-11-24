import os
import shutil

import cv2
import numpy as np

from models.dataset import load_binary_mask, pair_by_stem
from models.yolov8_detector import YOLORooftopDetector


def mask_to_yolo_lines(mask, min_area=20):
    """
    Trace each roof in a binary mask and return YOLO segmentation label lines:
    '0 x1 y1 x2 y2 ...' with coordinates normalised by image width and height.
    Roofs with a contour area below min_area pixels are dropped.
    """
    height, width = mask.shape[:2]
    binary = load_binary_mask(mask).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lines = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if len(points) < 3 or cv2.contourArea(contour) < min_area:
            continue
        coords = []
        for x, y in points:
            coords.append(f"{min(max(x / width, 0.0), 1.0):.6f}")
            coords.append(f"{min(max(y / height, 0.0), 1.0):.6f}")
        lines.append("0 " + " ".join(coords))
    return lines


def build_yolo_dataset(splits, output_dir, min_area=20):
    """
    Build a YOLO instance-segmentation dataset from image/mask folders.
    `splits` maps 'train' and 'val' to (image_dir, mask_dir). Writes
    images/{train,val}, labels/{train,val} and dataset.yaml under output_dir
    and returns the path to dataset.yaml.
    """
    for split, (image_dir, mask_dir) in splits.items():
        out_images = os.path.join(output_dir, 'images', split)
        out_labels = os.path.join(output_dir, 'labels', split)
        os.makedirs(out_images, exist_ok=True)
        os.makedirs(out_labels, exist_ok=True)

        for image_name, mask_name in pair_by_stem(image_dir, mask_dir):
            mask = cv2.imread(os.path.join(mask_dir, mask_name), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Cannot decode mask: {os.path.join(mask_dir, mask_name)}")
            shutil.copy(os.path.join(image_dir, image_name), os.path.join(out_images, image_name))

            stem = os.path.splitext(image_name)[0]
            with open(os.path.join(out_labels, f"{stem}.txt"), 'w') as handle:
                handle.write("\n".join(mask_to_yolo_lines(mask[:, :, 0] if mask.ndim == 3 else mask, min_area)))

    yaml_path = os.path.join(output_dir, 'dataset.yaml')
    YOLORooftopDetector.generate_yolo_dataset_yaml(output_dir, class_names=['rooftop'], save_path=yaml_path)
    return yaml_path
