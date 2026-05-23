import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then double conv with skip connections"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # Concatenate along the channel dimension
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    """
    Modular PyTorch implementation of standard U-Net.
    Suitable for binary pixel-level semantic segmentation (e.g. Rooftops).
    """
    def __init__(self, n_channels=3, n_classes=1, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        # Input tensor shape: [Batch_Size, 3, Height, Width]
        
        # 1. Contracting Path (Encoder): Extract multi-scale visual features
        x1 = self.inc(x)         # Shape: [Batch_Size, 64, Height, Width] (Initial double conv)
        x2 = self.down1(x1)      # Shape: [Batch_Size, 128, Height/2, Width/2] (Maxpool + double conv)
        x3 = self.down2(x2)      # Shape: [Batch_Size, 256, Height/4, Width/4] (Maxpool + double conv)
        x4 = self.down3(x3)      # Shape: [Batch_Size, 512, Height/8, Width/8] (Maxpool + double conv)
        
        # 2. Bottleneck: Dense spatial semantic representation
        x5 = self.down4(x4)      # Shape: [Batch_Size, 1024, Height/16, Width/16] (Maxpool + bottleneck double conv)
        
        # 3. Expanding Path (Decoder): Upsample and fuse high-resolution spatial features via skip connections
        # up1: Upsamples x5 to [Batch_Size, 512, Height/8, Width/8] and concatenates with x4 (Skip Connection)
        x = self.up1(x5, x4)     # Shape: [Batch_Size, 512, Height/8, Width/8]
        
        # up2: Upsamples x to [Batch_Size, 256, Height/4, Width/4] and concatenates with x3 (Skip Connection)
        x = self.up2(x, x3)      # Shape: [Batch_Size, 256, Height/4, Width/4]
        
        # up3: Upsamples x to [Batch_Size, 128, Height/2, Width/2] and concatenates with x2 (Skip Connection)
        x = self.up3(x, x2)      # Shape: [Batch_Size, 128, Height/2, Width/2]
        
        # up4: Upsamples x to [Batch_Size, 64, Height, Width] and concatenates with x1 (Skip Connection)
        x = self.up4(x, x1)      # Shape: [Batch_Size, 64, Height, Width]
        
        # 4. Final Classification: Map 64-channels to single output binary logit
        logits = self.outc(x)    # Shape: [Batch_Size, 1, Height, Width]
        return logits

if __name__ == "__main__":
    # Test U-Net instantiation and shapes
    model = UNet(n_channels=3, n_classes=1)
    test_tensor = torch.randn(2, 3, 256, 256)
    output = model(test_tensor)
    print(f"Input shape:  {test_tensor.shape}")
    print(f"Output shape: {output.shape} (Expected: [2, 1, 256, 256])")
