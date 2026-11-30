import os

import cv2
import numpy as np
import pytest
import yaml

import train_yolo
from yolo_labels import build_yolo_dataset, mask_to_yolo_lines


def _fill(mask, x0, y0, x1, y1):
    mask[y0:y1, x0:x1] = 255
    return mask


def _parse(line):
    parts = line.split()
    return int(parts[0]), [float(value) for value in parts[1:]]


def test_one_rectangle_gives_one_polygon_line_in_unit_range():
    mask = _fill(np.zeros((64, 64), np.uint8), 10, 10, 40, 30)
    lines = mask_to_yolo_lines(mask)
    assert len(lines) == 1
    class_id, coords = _parse(lines[0])
    assert class_id == 0
    assert len(coords) >= 6 and len(coords) % 2 == 0
    assert all(0.0 <= value <= 1.0 for value in coords)


def test_two_separate_roofs_give_two_lines():
    mask = np.zeros((64, 64), np.uint8)
    _fill(mask, 2, 2, 20, 20)
    _fill(mask, 40, 40, 60, 60)
    assert len(mask_to_yolo_lines(mask)) == 2


def test_empty_mask_gives_no_lines():
    assert mask_to_yolo_lines(np.zeros((64, 64), np.uint8)) == []


def test_roof_below_minimum_area_is_dropped():
    mask = _fill(np.zeros((64, 64), np.uint8), 5, 5, 8, 8)
    assert mask_to_yolo_lines(mask, min_area=20) == []
    assert len(mask_to_yolo_lines(mask, min_area=1)) == 1


def test_coordinates_normalise_x_by_width_and_y_by_height():
    mask = _fill(np.zeros((50, 100), np.uint8), 20, 10, 80, 40)
    _, coords = _parse(mask_to_yolo_lines(mask)[0])
    xs, ys = coords[0::2], coords[1::2]
    assert min(xs) == pytest.approx(20 / 100)
    assert max(xs) == pytest.approx(79 / 100)
    assert min(ys) == pytest.approx(10 / 50)
    assert max(ys) == pytest.approx(39 / 50)


def _write_split(root, names):
    image_dir, mask_dir = root / "images", root / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for name in names:
        cv2.imwrite(str(image_dir / f"{name}.png"), np.full((64, 64, 3), 80, np.uint8))
        cv2.imwrite(str(mask_dir / f"{name}.png"), _fill(np.zeros((64, 64), np.uint8), 8, 8, 40, 40))
    return str(image_dir), str(mask_dir)


def test_built_dataset_has_yolo_layout_and_yaml(tmp_path):
    splits = {
        "train": _write_split(tmp_path / "raw_train", ["a", "b"]),
        "val": _write_split(tmp_path / "raw_val", ["c"]),
    }
    out = tmp_path / "dataset"
    yaml_path = build_yolo_dataset(splits, str(out))

    for split, expected in [("train", 2), ("val", 1)]:
        images = sorted(os.listdir(out / "images" / split))
        labels = sorted(os.listdir(out / "labels" / split))
        assert len(images) == expected
        assert [os.path.splitext(n)[0] for n in images] == [os.path.splitext(n)[0] for n in labels]

    config = yaml.safe_load(open(yaml_path))
    assert os.path.isdir(os.path.join(config["path"], config["train"]))
    assert os.path.isdir(os.path.join(config["path"], config["val"]))
    assert config["names"] == {0: "rooftop"}


def test_training_failure_propagates(monkeypatch, tmp_path):
    class FailingModel:
        def train(self, **kwargs):
            raise RuntimeError("training exploded")

    class FakeDetector:
        def __init__(self, model_path):
            self.model = FailingModel()

    monkeypatch.setattr(train_yolo, "YOLORooftopDetector", FakeDetector)
    yaml_file = tmp_path / "dataset.yaml"
    yaml_file.write_text("path: .\n")
    with pytest.raises(RuntimeError, match="training exploded"):
        train_yolo.main(dataset_yaml=str(yaml_file), epochs=1)


def test_rebuilding_a_dataset_drops_files_from_the_previous_build(tmp_path):
    out = tmp_path / "dataset"
    first = {
        "train": _write_split(tmp_path / "first_train", ["old_a", "old_b"]),
        "val": _write_split(tmp_path / "first_val", ["old_c"]),
    }
    build_yolo_dataset(first, str(out))
    second = {
        "train": _write_split(tmp_path / "second_train", ["new_a"]),
        "val": _write_split(tmp_path / "second_val", ["new_b"]),
    }
    build_yolo_dataset(second, str(out))
    assert sorted(os.listdir(out / "images" / "train")) == ["new_a.png"]
    assert sorted(os.listdir(out / "labels" / "val")) == ["new_b.txt"]
