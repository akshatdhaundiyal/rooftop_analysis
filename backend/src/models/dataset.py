import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class RooftopDataset(Dataset):
    """
    Custom PyTorch Dataset for loading aerial satellite images and binary rooftop masks.
    Supports Albumentations augmentations for synchronizing geometric edits on both image & mask.
    """
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))
        
        # Verify masks match images
        self.masks = sorted(os.listdir(mask_dir))
        assert len(self.images) == len(self.masks), f"Mismatch between images ({len(self.images)}) and masks ({len(self.masks)})"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        mask_name = self.masks[idx]
        
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # Read image using OpenCV (BGR -> RGB)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Read mask as grayscale
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # Convert mask to binary format: 0 (background) or 1 (rooftop)
        _, mask = cv2.threshold(mask, 127, 1.0, cv2.THRESH_BINARY)
        mask = mask.astype(np.float32)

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
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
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
