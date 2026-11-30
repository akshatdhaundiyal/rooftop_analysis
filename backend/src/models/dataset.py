import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def pair_by_stem(image_dir, mask_dir):
    """
    Pair every image with the mask that shares its filename stem.
    Raises ValueError listing every file that has no partner.
    """
    images = {os.path.splitext(name)[0]: name for name in sorted(os.listdir(image_dir))}
    masks = {os.path.splitext(name)[0]: name for name in sorted(os.listdir(mask_dir))}

    unpaired = [f"image without mask: {images[stem]}" for stem in images if stem not in masks]
    unpaired += [f"mask without image: {masks[stem]}" for stem in masks if stem not in images]
    if unpaired:
        raise ValueError("Unpaired files in dataset:" + "".join(chr(10) + "  " + line for line in unpaired))

    return [(images[stem], masks[stem]) for stem in sorted(images)]


def load_binary_mask(mask):
    """
    Convert a grayscale mask to float32 values of 0 (background) or 1 (rooftop).
    A mask whose maximum is 1 stores roofs as non-zero; otherwise values of 128+ are roofs.
    """
    if mask.max() <= 1:
        return (mask > 0).astype(np.float32)
    return (mask >= 128).astype(np.float32)


def read_gray_mask(mask_path):
    """Read a mask as a 2-D grayscale array, raising a ValueError that names the file if it cannot be decoded."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot decode mask: {mask_path}")
    if mask.ndim == 3:
        # some imread replacements (ultralytics) return grayscale as HxWx1
        mask = mask[:, :, 0]
    return mask


class RooftopDataset(Dataset):
    """
    Custom PyTorch Dataset for loading aerial satellite images and binary rooftop masks.
    Supports Albumentations augmentations for synchronizing geometric edits on both image & mask.
    """
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.pairs = pair_by_stem(image_dir, mask_dir)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, mask_name = self.pairs[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Read image using OpenCV (BGR -> RGB)
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Cannot decode image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read mask as grayscale
        mask = load_binary_mask(read_gray_mask(mask_path))

        # Apply Albumentations transformation (synchronously transforms image and mask)
        if self.transform:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]
        else:
            # Fallback default conversion if no transform is provided
            image = image.astype(np.float32) / 255.0
            image = np.transpose(image, (2, 0, 1)) # HWC -> CHW
            image = torch.tensor(image, dtype=torch.float32)
            mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0) # HW -> 1HW

        return image, mask

def get_train_transforms(img_size=256):
    """
    Standard data augmentations for robust segmentation training.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=(-0.0625, 0.0625), scale=(0.9, 1.1), rotate=(-45, 45), p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def get_val_transforms(img_size=256):
    """
    Validation transforms (No augmentations, only resizing and normalization).
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
