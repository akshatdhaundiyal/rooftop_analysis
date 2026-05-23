import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from models.unet import UNet
from models.dataset import RooftopDataset, get_train_transforms, get_val_transforms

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

def run_synthetic_training():
    """
    Generates synthetic dummy images and masks to demonstrate and verify the U-Net training pipeline.
    """
    print("\n--- Running Demo Training with Synthetic Data ---")
    os.makedirs('data/synthetic/images', exist_ok=True)
    os.makedirs('data/synthetic/masks', exist_ok=True)
    
    # Generate 5 synthetic images and masks
    for i in range(5):
        # Create a dummy dark green background (satellite field)
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        img[:, :] = [30, 80, 40]
        
        # Create a dummy white mask
        mask = np.zeros((256, 256), dtype=np.uint8)
        
        # Draw a couple of rectangular "rooftops"
        # Roof 1
        cv2.rectangle(img, (40, 40), (120, 110), (150, 150, 150), -1) # Draw light gray roof
        cv2.rectangle(mask, (40, 40), (120, 110), 255, -1)
        # Roof 2
        cv2.rectangle(img, (140, 130), (220, 210), (180, 80, 80), -1) # Draw reddish clay roof
        cv2.rectangle(mask, (140, 130), (220, 210), 255, -1)
        
        # Add some random noise
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Save
        cv2.imwrite(f'data/synthetic/images/scene_{i}.png', img)
        cv2.imwrite(f'data/synthetic/masks/scene_{i}.png', mask)
        
    print("Generated 5 synthetic training scenes in 'data/synthetic/'!")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(n_channels=3, n_classes=1).to(device)
    
    train_dataset = RooftopDataset(
        image_dir='data/synthetic/images',
        mask_dir='data/synthetic/masks',
        transform=get_train_transforms(img_size=128) # Smaller size for speedy demo
    )
    
    loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    print(f"Training on device: {device}...")
    for epoch in range(1, 4):
        train_loss, train_iou = train_one_epoch(model, loader, criterion, optimizer, device)
        print(f"Epoch {epoch}/3 | Loss: {train_loss:.4f} | IoU: {train_iou:.4f}")
        
    # Save checkpoint
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/unet_synth.pth')
    print("Saved synthetic U-Net model checkpoint at 'checkpoints/unet_synth.pth'")

def main(image_dir=None, mask_dir=None, epochs=10, batch_size=4, lr=1e-4):
    if not image_dir or not mask_dir:
        run_synthetic_training()
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Initializing U-Net model on device: {device}")
    
    model = UNet(n_channels=3, n_classes=1).to(device)
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_dataset = RooftopDataset(image_dir, mask_dir, transform=get_train_transforms(256))
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    print(f"Loaded {len(train_dataset)} images from {image_dir}")
    print(f"Starting U-Net model training for {epochs} epochs...")
    
    best_iou = 0.0
    
    for epoch in range(1, epochs + 1):
        loss, iou = train_one_epoch(model, loader, criterion, optimizer, device)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {loss:.4f} | Train IoU: {iou:.4f}")
        
        # In a real training pipeline, we would evaluate on a separate validation split.
        # For simplicity, we track best train IoU and save.
        if iou > best_iou:
            best_iou = iou
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), 'checkpoints/unet_rooftops.pth')
            print(f"Saved new best model checkpoint with IoU: {iou:.4f}")

if __name__ == "__main__":
    main()
