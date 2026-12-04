import cv2
import numpy as np

from synthetic import generate_scene


def test_same_seed_is_identical_and_other_seed_differs():
    image_a, mask_a = generate_scene(size=128, seed=7)
    image_b, mask_b = generate_scene(size=128, seed=7)
    _, mask_c = generate_scene(size=128, seed=8)
    assert np.array_equal(image_a, image_b)
    assert np.array_equal(mask_a, mask_b)
    assert not np.array_equal(mask_a, mask_c)


def test_mask_is_binary_with_roof_pixels():
    for seed in range(10):
        _, mask = generate_scene(size=128, seed=seed)
        assert set(np.unique(mask)) <= {0, 255}
        assert (mask == 255).any()


def test_roof_count_and_shape_vary_across_scenes():
    counts = set()
    non_rectangular = False
    for seed in range(20):
        _, mask = generate_scene(size=128, seed=seed)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        counts.add(len(contours))
        for contour in contours:
            area = cv2.contourArea(contour)
            rect_area = cv2.minAreaRect(contour)[1][0] * cv2.minAreaRect(contour)[1][1]
            if area > 0 and area < 0.9 * rect_area:
                non_rectangular = True
    assert len(counts) > 1
    assert non_rectangular


def test_roof_pixels_differ_from_background_pixels():
    for seed in range(10):
        image, mask = generate_scene(size=128, seed=seed)
        inside = image[mask == 255].mean()
        outside = image[mask == 0].mean() if (mask == 0).any() else inside
        assert abs(inside - outside) > 20


def test_requested_size_is_respected():
    image, mask = generate_scene(size=128, seed=1)
    assert image.shape == (128, 128, 3)
    assert mask.shape == (128, 128)
