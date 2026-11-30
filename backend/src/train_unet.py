import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np

from models.unet import UNet
from models.dataset import RooftopDataset, get_train_transforms, get_val_transforms
from synthetic import write_synthetic_dataset

SYNTHETIC_SCENES = 20

class BCEDiceLoss(nn.Module):
    """
    Combined BCE and Dice Loss.
    Extremely effective for class-imbalanced semantic segmentation tasks (like rooftops).
    """
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, predict, target):
        bce_loss = self.bce(predict, target)
        
        # Calculate Dice Loss
        predict = torch.sigmoid(predict)
        smooth = 1e-5
        
        predict_flat = predict.view(-1)
        target_flat = target.view(-1)
        
        intersection = (predict_flat * target_flat).sum()
        dice_coef = (2. * intersection + smooth) / (predict_flat.sum() + target_flat.sum() + smooth)
        dice_loss = 1.0 - dice_coef
        
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss

def calculate_iou(predict, target, threshold=0.5):
    """
    Calculates Intersection-over-Union (IoU) metric.
    """
    predict = torch.sigmoid(predict) > threshold
    target = target > 0.5
    
    intersection = (predict & target).sum().item()
    union = (predict | target).sum().item()
    
    if union == 0:
        return 1.0 # Perfect overlap if both are empty
    return intersection / union

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_iou = 0.0
    
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        running_iou += calculate_iou(outputs, masks) * images.size(0)
        
    epoch_loss = running_loss / len(loader.dataset)
    epoch_iou = running_iou / len(loader.dataset)
    return epoch_loss, epoch_iou

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_iou = 0.0
    
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            running_loss += loss.item() * images.size(0)
            running_iou += calculate_iou(outputs, masks) * images.size(0)
            
    val_loss = running_loss / len(loader.dataset)
    val_iou = running_iou / len(loader.dataset)
    return val_loss, val_iou

def split_dataset(image_dir, mask_dir, img_size, val_fraction, seed):
    """
    Hold out a seeded share of one image/mask folder for validation.
    Returns (train_subset, val_subset) over the same files with augmentation on train only.
    """
    train_full = RooftopDataset(image_dir, mask_dir, transform=get_train_transforms(img_size))
    val_full = RooftopDataset(image_dir, mask_dir, transform=get_val_transforms(img_size))
    total = len(train_full)
    if total < 2:
        raise ValueError(f"Cannot split {total} image(s) into train and validation sets; need at least 2")

    val_count = min(total - 1, max(1, round(total * val_fraction)))
    order = np.random.default_rng(seed).permutation(total).tolist()
    return Subset(train_full, order[val_count:]), Subset(val_full, order[:val_count])


def load_presplit(data_dir, img_size):
    """Load the train/ and val/ folders that the tile command writes."""
    train = RooftopDataset(
        os.path.join(data_dir, 'train', 'images'),
        os.path.join(data_dir, 'train', 'masks'),
        transform=get_train_transforms(img_size),
    )
    val = RooftopDataset(
        os.path.join(data_dir, 'val', 'images'),
        os.path.join(data_dir, 'val', 'masks'),
        transform=get_val_transforms(img_size),
    )
    for name, dataset in (('train', train), ('val', val)):
        if len(dataset) == 0:
            raise ValueError(f"No {name} patches in {os.path.join(data_dir, name)}; the tile command needs at least two source tiles to make a validation set")
    return train, val


def fit(model, train_loader, val_loader, epochs, lr, device, checkpoint_path):
    """
    Train for `epochs`, validating after each one, and save the weights from the epoch
    with the best validation IoU. Returns that best IoU.
    """
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_iou = -1.0

    for epoch in range(1, epochs + 1):
        train_loss, train_iou = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_iou = validate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f} "
              f"| Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            os.makedirs(os.path.dirname(checkpoint_path) or '.', exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved new best model checkpoint with validation IoU: {val_iou:.4f}")

    return best_iou


def main(image_dir=None, mask_dir=None, data_dir=None, epochs=10, batch_size=4, lr=1e-4,
         img_size=256, seed=0, val_fraction=0.2):
    """
    Train the U-Net on one of: pre-split patches (data_dir from the tile command),
    a single image/mask folder pair split by val_fraction, or generated synthetic scenes.
    """
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if data_dir:
        train_dataset, val_dataset = load_presplit(data_dir, img_size)
        checkpoint_path = 'checkpoints/unet_rooftops.pth'
        num_workers = 2
    elif image_dir and mask_dir:
        train_dataset, val_dataset = split_dataset(image_dir, mask_dir, img_size, val_fraction, seed)
        checkpoint_path = 'checkpoints/unet_rooftops.pth'
        num_workers = 2
    else:
        print("\n--- Running Demo Training with Synthetic Data ---")
        synthetic_images = 'data/synthetic/unet/images'
        synthetic_masks = 'data/synthetic/unet/masks'
        write_synthetic_dataset(synthetic_images, synthetic_masks, SYNTHETIC_SCENES, size=img_size, seed=seed)
        train_dataset, val_dataset = split_dataset(synthetic_images, synthetic_masks, img_size, val_fraction, seed)
        checkpoint_path = 'checkpoints/unet_synth.pth'
        num_workers = 0

    print(f"Initializing U-Net model on device: {device}")
    print(f"Training on {len(train_dataset)} images, validating on {len(val_dataset)}")
    model = UNet(n_channels=3, n_classes=1).to(device)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Starting U-Net model training for {epochs} epochs...")
    best_iou = fit(model, train_loader, val_loader, epochs, lr, device, checkpoint_path)
    print(f"Best validation IoU {best_iou:.4f} saved at '{checkpoint_path}'")

if __name__ == "__main__":
    main()
