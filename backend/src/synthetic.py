import os

import cv2
import numpy as np


def _random_roof_points(rng, size):
    """Return the corner points of one random rotated rectangle or convex polygon."""
    centre = rng.uniform(0.15 * size, 0.85 * size, 2)
    half_w = rng.uniform(0.06 * size, 0.18 * size)
    half_h = rng.uniform(0.06 * size, 0.18 * size)

    if rng.random() < 0.5:
        angle = rng.uniform(0, 180)
        box = cv2.boxPoints(((centre[0], centre[1]), (2 * half_w, 2 * half_h), angle))
        return box.astype(np.int32)

    count = int(rng.integers(5, 9))
    angles = np.sort(rng.uniform(0, 2 * np.pi, count))
    radii = rng.uniform(0.6, 1.0, count)
    points = np.stack(
        [centre[0] + np.cos(angles) * radii * half_w, centre[1] + np.sin(angles) * radii * half_h],
        axis=1,
    )
    return cv2.convexHull(points.astype(np.int32)).reshape(-1, 2)


def generate_scene(size=256, seed=None):
    """
    Generate one synthetic aerial scene and its roof mask.
    Returns (image, mask): image is uint8 HxWx3, mask is uint8 HxW holding 0 or 255.
    The same seed always gives the same scene.
    """
    rng = np.random.default_rng(seed)

    background = rng.integers(0, 100, 3)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:, :] = background
    mask = np.zeros((size, size), dtype=np.uint8)

    for _ in range(int(rng.integers(1, 6))):
        points = _random_roof_points(rng, size)
        colour = tuple(int(c) for c in rng.integers(150, 256, 3))
        cv2.fillPoly(image, [points], colour)
        cv2.fillPoly(mask, [points], 255)

    # Photometric variation applies to the image only, never to the mask.
    shifted = image.astype(np.float32) * rng.uniform(0.85, 1.15, 3) + rng.uniform(-10, 10, 3)
    kernel = int(rng.choice([1, 3, 5]))
    blurred = cv2.GaussianBlur(shifted, (kernel, kernel), 0)
    noisy = blurred + rng.normal(0, rng.uniform(2, 10), blurred.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), mask


def write_synthetic_dataset(image_dir, mask_dir, count, size=256, seed=0):
    """Write `count` scenes as PNG image/mask pairs sharing filename stems."""
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    for index in range(count):
        image, mask = generate_scene(size=size, seed=seed + index)
        cv2.imwrite(os.path.join(image_dir, f"scene_{index:03d}.png"), image)
        cv2.imwrite(os.path.join(mask_dir, f"scene_{index:03d}.png"), mask)
