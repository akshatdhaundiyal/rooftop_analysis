import cv2
import numpy as np
import pytest

from models.dataset import RooftopDataset, get_train_transforms


def _write_pair(root, stem, mask, image_ext=".png", mask_ext=".png", size=32):
    (root / "images").mkdir(exist_ok=True)
    (root / "masks").mkdir(exist_ok=True)
    image = np.full((size, size, 3), 90, dtype=np.uint8)
    cv2.imwrite(str(root / "images" / f"{stem}{image_ext}"), image)
    cv2.imwrite(str(root / "masks" / f"{stem}{mask_ext}"), mask)


def _loader(root, transform=None):
    return RooftopDataset(str(root / "images"), str(root / "masks"), transform=transform)


def _mask(values, size=32):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[: size // 2, :] = values
    return mask


def test_pairs_by_stem_in_sorted_order(tmp_path):
    for stem in ["b", "a", "c"]:
        _write_pair(tmp_path, stem, _mask(255))
    dataset = _loader(tmp_path)
    assert len(dataset) == 3
    assert [pair[0] for pair in dataset.pairs] == ["a.png", "b.png", "c.png"]


def test_pairs_when_extensions_differ(tmp_path):
    _write_pair(tmp_path, "tile_1", _mask(255), image_ext=".jpg", mask_ext=".png")
    dataset = _loader(tmp_path)
    assert len(dataset) == 1


def test_image_without_mask_is_named(tmp_path):
    _write_pair(tmp_path, "a", _mask(255))
    cv2.imwrite(str(tmp_path / "images" / "lonely.png"), np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(ValueError, match="lonely.png"):
        _loader(tmp_path)


def test_mask_without_image_is_named(tmp_path):
    _write_pair(tmp_path, "a", _mask(255))
    cv2.imwrite(str(tmp_path / "masks" / "orphan.png"), _mask(255))
    with pytest.raises(ValueError, match="orphan.png"):
        _loader(tmp_path)


def test_zero_one_mask_keeps_roof_fraction(tmp_path):
    _write_pair(tmp_path, "a", _mask(1))
    _, mask = _loader(tmp_path)[0]
    assert mask.shape == (1, 32, 32)
    assert mask.mean().item() == pytest.approx(0.5)


def test_zero_255_mask_thresholds_at_128(tmp_path):
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:8, :] = 120
    mask[8:16, :] = 130
    mask[16:24, :] = 255
    _write_pair(tmp_path, "a", mask)
    _, loaded = _loader(tmp_path)[0]
    rows = loaded[0].sum(dim=1)
    assert rows[:8].sum().item() == 0
    assert (rows[8:24] == 32).all()
    assert rows[24:].sum().item() == 0


def test_all_zero_mask_is_background(tmp_path):
    _write_pair(tmp_path, "a", np.zeros((32, 32), np.uint8))
    _, mask = _loader(tmp_path)[0]
    assert mask.sum().item() == 0


def test_corrupt_image_names_the_file(tmp_path):
    _write_pair(tmp_path, "a", _mask(255))
    (tmp_path / "images" / "a.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="a.png"):
        _loader(tmp_path)[0]


def test_train_transform_returns_binary_mask_of_requested_size(tmp_path):
    _write_pair(tmp_path, "a", _mask(255, size=64), size=64)
    image, mask = _loader(tmp_path, transform=get_train_transforms(48))[0]
    assert tuple(image.shape[-2:]) == (48, 48)
    assert tuple(mask.shape[-2:]) == (48, 48)
    assert set(np.unique(mask.numpy())) <= {0.0, 1.0}


def test_mask_stays_two_dimensional_when_imread_adds_a_channel_axis(tmp_path, monkeypatch):
    # ultralytics replaces cv2.imread and returns grayscale images as HxWx1
    real_imread = cv2.imread

    def channel_axis_imread(path, flags=cv2.IMREAD_COLOR):
        image = real_imread(path, flags)
        return image[:, :, None] if image is not None and image.ndim == 2 else image

    monkeypatch.setattr(cv2, "imread", channel_axis_imread)
    _write_pair(tmp_path, "a", _mask(255))
    _, mask = _loader(tmp_path, transform=get_train_transforms(32))[0]
    assert mask.ndim == 2
