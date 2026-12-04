import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import train_unet
from train_unet import BCEDiceLoss, calculate_iou


def test_loss_is_small_for_correct_and_large_for_wrong_confident_prediction():
    target = torch.zeros(1, 1, 8, 8)
    target[..., :4] = 1.0
    correct = (target * 2 - 1) * 20
    wrong = -correct
    criterion = BCEDiceLoss()
    assert criterion(correct, target).item() < 0.01
    assert criterion(wrong, target).item() > 5.0


def test_iou_identical_disjoint_and_both_empty():
    logits = torch.full((1, 1, 4, 4), -20.0)
    logits[..., :2] = 20.0
    mask = torch.zeros(1, 1, 4, 4)
    mask[..., :2] = 1.0
    other = torch.zeros(1, 1, 4, 4)
    other[..., 2:] = 1.0
    empty_logits = torch.full((1, 1, 4, 4), -20.0)
    empty = torch.zeros(1, 1, 4, 4)
    assert calculate_iou(logits, mask) == 1.0
    assert calculate_iou(logits, other) == 0.0
    assert calculate_iou(empty_logits, empty) == 1.0


def test_one_epoch_synthetic_run_trains_one_epoch_and_writes_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    epochs_run = []
    real_epoch = train_unet.train_one_epoch

    def counting_epoch(*args, **kwargs):
        epochs_run.append(1)
        return real_epoch(*args, **kwargs)

    monkeypatch.setattr(train_unet, "train_one_epoch", counting_epoch)
    train_unet.main(epochs=1, batch_size=2, img_size=64, seed=0)
    assert len(epochs_run) == 1
    assert (tmp_path / "checkpoints" / "unet_synth.pth").exists()


def test_best_checkpoint_is_the_epoch_with_highest_validation_iou(tmp_path, monkeypatch):
    model = nn.Linear(1, 1)
    epoch = {"n": 0}
    val_ious = {1: 0.2, 2: 0.7, 3: 0.4}

    def fake_train_epoch(model, loader, criterion, optimizer, device):
        epoch["n"] += 1
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(float(epoch["n"]))
        return 0.0, 0.0

    def fake_validate(model, loader, criterion, device):
        return 0.0, val_ious[epoch["n"]]

    monkeypatch.setattr(train_unet, "train_one_epoch", fake_train_epoch)
    monkeypatch.setattr(train_unet, "validate", fake_validate)
    checkpoint = tmp_path / "best.pth"
    best = train_unet.fit(model, [], [], epochs=3, lr=1e-3, device="cpu", checkpoint_path=str(checkpoint))
    saved = torch.load(checkpoint)
    assert best == 0.7
    assert all(torch.all(value == 2.0) for value in saved.values())


def test_single_image_folder_cannot_be_split(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.png"), np.zeros((16, 16, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "masks" / "a.png"), np.zeros((16, 16), np.uint8))
    with pytest.raises(ValueError, match="split"):
        train_unet.split_dataset(str(tmp_path / "images"), str(tmp_path / "masks"), 16, 0.2, 0)


def test_split_dataset_holds_out_validation_without_overlap(tmp_path):
    for name in "abcde":
        (tmp_path / "images").mkdir(exist_ok=True)
        (tmp_path / "masks").mkdir(exist_ok=True)
        cv2.imwrite(str(tmp_path / "images" / f"{name}.png"), np.zeros((16, 16, 3), np.uint8))
        cv2.imwrite(str(tmp_path / "masks" / f"{name}.png"), np.zeros((16, 16), np.uint8))
    train, val = train_unet.split_dataset(str(tmp_path / "images"), str(tmp_path / "masks"), 16, 0.2, 0)
    assert len(val) == 1
    assert len(train) == 4
    assert not set(train.indices) & set(val.indices)


def test_presplit_without_validation_patches_is_refused(tmp_path):
    for split in ("train", "val"):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "masks").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "train" / "images" / "a.png"), np.zeros((16, 16, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "train" / "masks" / "a.png"), np.zeros((16, 16), np.uint8))
    with pytest.raises(ValueError, match="val"):
        train_unet.load_presplit(str(tmp_path), 16)
